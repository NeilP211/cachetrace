"""Provider cache delivery from provider-reported usage (E5), tokenizer-free.

Every quantity is in the provider's own reported tokens. For consecutive recorded calls t and t+1
of an append-only trajectory:

- ``ideal_lo = prompt_t`` (the previous input is a prefix of the next one);
- ``ideal_hi = min(prompt_{t+1}, prompt_t + completion_t)`` (the previous output too);
- ``delivered = cached_{t+1}``.

A transition that spans a hidden call (a model response the scaffold discarded after a
tool-call format error, so that only the error message was appended) uses
``ideal_hi = prompt_{t+1}``: the hidden call sent everything except that message and may have
written it to the cache.

Anomalies are checked first and kept out of every ratio: ``missing`` (a needed field is absent),
``over`` (``delivered > ideal_hi``), ``nonmonotone`` (``prompt_{t+1} < prompt_t``).

Lost tokens ``ideal_lo - delivered`` (when positive) get the first cause that matches:
``below_min``, ``ttl``, ``route_change``, ``rounding``, ``stale_prefix`` (with the smallest k),
``full_miss``, ``partial_other``.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .loaders.mini_v2 import FORMAT_ERROR_PREFIX
from .schema import Trajectory

CAUSES = (
    "below_min",
    "ttl",
    "route_change",
    "rounding",
    "stale_prefix",
    "full_miss",
    "partial_other",
)
ANOMALIES = ("missing", "over", "nonmonotone")
# Causes that are a documented rule when the profile values are documented (H2's 80% share).
DOCUMENTED_RULE_CAUSES = ("below_min", "ttl", "rounding")
STATUSES = ("documented", "inferred-dev", "unknown")
MIN_TOLERANCE = 16
UNRELIABLE_SHARE = 0.05


# ---------------------------------------------------------------- profiles


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Value:
    """One profile value with its provenance."""

    value: float | None
    status: str
    url: str | None = None
    fetched: str | None = None
    note: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass(frozen=True)
class Profile:
    entry: str
    provider: str
    m: Value  # minimum cacheable length (tokens)
    g: Value  # granularity of reported reads (tokens)
    ttl_s: Value  # idle time to live (seconds)

    @property
    def documented(self) -> bool:
        return all(v.status == "documented" for v in (self.m, self.g, self.ttl_s))

    @property
    def tolerance(self) -> int:
        g = int(self.g.value) if self.g.value is not None else 0
        return max(g, MIN_TOLERANCE)

    def label(self) -> str:
        return "documented" if self.documented else "descriptive"


def _value(d: dict, where: str) -> Value:
    if not isinstance(d, dict):
        raise ProfileError(f"{where}: expected an inline table")
    status = d.get("status")
    if status not in STATUSES:
        raise ProfileError(f"{where}: status must be one of {STATUSES}, got {status!r}")
    v = Value(d.get("value"), status, d.get("url"), d.get("fetched"), d.get("note"))
    if status == "documented":
        if v.value is None:
            raise ProfileError(f"{where}: documented value has no value")
        if not v.url or not v.fetched:
            raise ProfileError(f"{where}: documented value lacks a URL or fetch date")
    if status == "unknown" and v.value is not None:
        raise ProfileError(f"{where}: status unknown must not carry a value")
    return v


def load_profiles(path: Path) -> dict[str, Profile]:
    """Read and validate provider_profiles.toml. Raises ProfileError on a bad entry."""
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    out = {}
    for entry, d in (doc.get("entries") or {}).items():
        out[entry] = Profile(
            entry,
            d.get("provider", ""),
            _value(d.get("m"), f"{entry}.m"),
            _value(d.get("g"), f"{entry}.g"),
            _value(d.get("ttl_s"), f"{entry}.ttl_s"),
        )
    return out


def require_inferred(profiles: dict[str, Profile]) -> None:
    for p in profiles.values():
        for name in ("m", "g", "ttl_s"):
            v = getattr(p, name)
            if v.status == "inferred-dev" and v.value is None:
                raise ProfileError(
                    f"{p.entry}.{name} is inferred-dev but has no value: run "
                    "`cachetrace provider --infer-profiles --split dev` first"
                )


def _toml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_scalar(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() else repr(x)
    return _toml_str(str(x))


def dump_profiles(profiles: dict[str, Profile], header: str) -> str:
    lines = [f"# {h}" if h else "#" for h in header.splitlines()]
    for entry in sorted(profiles):
        p = profiles[entry]
        lines += ["", f"[entries.{_toml_str(entry)}]", f"provider = {_toml_str(p.provider)}"]
        for name in ("m", "g", "ttl_s"):
            v = getattr(p, name)
            body = ", ".join(f"{k} = {_toml_scalar(x)}" for k, x in v.to_dict().items())
            lines.append(f"{name} = {{ {body} }}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- transitions


@dataclass(frozen=True)
class Transition:
    traj_id: str
    task_id: str | None
    t: int  # index of the earlier call
    prompt_t: int | None
    completion_t: int | None
    prompt_next: int | None
    delivered: int | None
    gap: float | None
    route_t: str | None
    route_next: str | None
    earlier_prompts: tuple[int | None, ...]  # prompt_{t-1}, prompt_{t-2}, ...
    spans_hidden: bool = False

    @property
    def ideal_lo(self) -> int | None:
        return self.prompt_t

    @property
    def ideal_hi(self) -> int | None:
        if self.prompt_next is None:
            return None
        if self.spans_hidden:
            return self.prompt_next
        if self.prompt_t is None or self.completion_t is None:
            return None
        return min(self.prompt_next, self.prompt_t + self.completion_t)

    @property
    def lost(self) -> int:
        return max(0, self.prompt_t - self.delivered)


def _spans_hidden(traj: Trajectory, i: int) -> bool:
    """True when a tool-call format error message was appended between calls i and i+1."""
    prev, cur = traj.calls[i], traj.calls[i + 1]
    seen = set(prev.input)
    if prev.output is not None:
        seen.add(prev.output)
    for k in cur.input:
        if k in seen:
            continue
        m = traj.msgs[k]
        if m.role == "user" and m.content.startswith(FORMAT_ERROR_PREFIX):
            return True
    return False


def transitions(traj: Trajectory) -> list[Transition]:
    calls = traj.calls
    out = []
    for i in range(len(calls) - 1):
        a, b = calls[i].usage, calls[i + 1].usage
        ta, tb = calls[i].t_end, calls[i + 1].t_end
        earlier = tuple(
            calls[j].usage.prompt if calls[j].usage else None for j in range(i - 1, -1, -1)
        )
        out.append(
            Transition(
                traj.traj_id,
                traj.task_id,
                i,
                a.prompt if a else None,
                a.completion if a else None,
                b.prompt if b else None,
                b.cached if b else None,
                (tb - ta) if ta is not None and tb is not None else None,
                a.route if a else None,
                b.route if b else None,
                earlier,
                _spans_hidden(traj, i),
            )
        )
    return out


def anomaly(tr: Transition) -> str | None:
    """Anomaly class of a transition, or None. Checked before any attribution."""
    if tr.prompt_t is None or tr.prompt_next is None or tr.delivered is None:
        return "missing"
    hi = tr.ideal_hi
    if hi is None:
        return "missing"
    if tr.delivered > hi:
        return "over"
    if tr.prompt_next < tr.prompt_t:
        return "nonmonotone"
    return None


def attribute(tr: Transition, prof: Profile) -> tuple[str | None, int | None]:
    """First-match cause of the lost tokens, and k for ``stale_prefix``.

    Returns (None, None) when nothing was lost. The transition must not be an anomaly.
    """
    lost = tr.ideal_lo - tr.delivered
    if lost <= 0:
        return None, None
    if prof.m.value is not None and tr.prompt_t < prof.m.value:
        return "below_min", None
    if prof.ttl_s.value is not None and tr.gap is not None and tr.gap > prof.ttl_s.value:
        return "ttl", None
    if tr.route_t is not None and tr.route_next is not None and tr.route_t != tr.route_next:
        return "route_change", None
    tol = prof.tolerance
    if lost < tol:
        return "rounding", None
    for k, p in enumerate(tr.earlier_prompts, start=1):
        if p is not None and abs(tr.delivered - p) < tol:
            return "stale_prefix", k
    if tr.delivered == 0:
        return "full_miss", None
    return "partial_other", None


# ---------------------------------------------------------------- inference (dev only)


def infer_values(trajs: list[Trajectory]) -> dict[str, int | None]:
    """g = gcd of nonzero reported reads; m = smallest prompt_t followed by a read.

    Only non-anomalous transitions count for m. Returns None for a value with no evidence.
    """
    g = 0
    m = None
    for t in trajs:
        for c in t.calls:
            if c.usage and c.usage.cached:
                g = math.gcd(g, int(c.usage.cached))
        for tr in transitions(t):
            if anomaly(tr) is None and tr.delivered > 0:
                m = tr.prompt_t if m is None else min(m, tr.prompt_t)
    return {"g": g or None, "m": m}


def apply_inferred(
    prof: Profile, inferred: dict[str, int | None], split: str, date: str
) -> Profile:
    """Fill every inferred-dev field from ``inferred``; documented fields are never touched."""
    vals = {}
    for name in ("m", "g", "ttl_s"):
        v = getattr(prof, name)
        if v.status == "inferred-dev":
            if name not in inferred:
                raise ProfileError(f"{prof.entry}.{name}: no inference rule for this value")
            if inferred[name] is None:
                note = f"no evidence on the {split} split on {date}; rule disabled"
                v = Value(None, "unknown", None, None, note)
            else:
                note = f"inferred on the {split} split on {date}"
                v = Value(inferred[name], "inferred-dev", None, None, note)
        vals[name] = v
    return Profile(prof.entry, prof.provider, vals["m"], vals["g"], vals["ttl_s"])


PROFILES_HEADER = """Provider cache profiles for E5, one table per D1 model entry.
m: minimum cacheable prompt length (tokens); g: granularity of reported reads (tokens);
ttl_s: idle time to live (seconds).
status documented: copied from the provider page at url on the fetched date.
status inferred-dev: written by `cachetrace provider --infer-profiles --split dev`
(g = gcd of nonzero reported reads, m = smallest previous prompt followed by a read); frozen with
the rest of the analysis. status unknown: no value; the rule that needs it is disabled.
Cause claims are made only for entries whose m, g and ttl_s are all documented.
This file is regenerated by --infer-profiles; documented values are carried over unchanged."""
