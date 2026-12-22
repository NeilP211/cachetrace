"""E6: cross-trajectory sharing, capacity, eviction and TTL on fleets of concurrent sessions.

A fleet is one (cell, concurrency, timing, seed, block size): sessions of one cell interleaved in
time (``sim/fleet.py``). A grid cell is one fleet simulated under one setting. The tier rules in
``config/experiments.toml`` choose the grid cells (``expand``), each labeled ``core`` (scored) or
``sensitivity`` (reported, never scored). Row kinds:

- capacity sweep: capacity in multiples of the fleet's working set W, each eviction policy;
- the unbounded row, the ideal every other row of the same fleet is compared with;
- TTL sweep: unbounded capacity, each finite TTL;
- scope: unbounded capacity with ``scope="session"`` (no sharing between trajectories), which
  gives the cross-trajectory share of saved tokens;

each under both ``publish`` settings. The cache rules shared by every row (input-only
reference, nothing recomputed) match the E1 census, so two exact checks hold on every fleet:
the unbounded global row with ``publish="arrive"`` equals each prompt's longest match with any
earlier prompt of the fleet (computed from tokens, not by the simulator), and the unbounded
session row equals the E1 best-scope count. A fleet whose rows lack one of these two settings
simulates it for the check only (``check_settings``). When a fleet holds every trajectory of its
cell, the session row is also compared with ``results/<split>/e1_census.json``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import statistics
import time
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import ledger, reuse
from ..config import CONFIG_DIR, cache_root, dataset_config
from ..render import renderer_for
from ..sim.cache import FastSim
from ..sim.fleet import (
    Session,
    TimingModel,
    build_fleet,
    expected_global_cached,
    expected_session_cached,
    prepare_session,
    recorded_gaps,
)
from ..sim.profile import EngineProfile
from ..store import iter_dataset
from ..tokens import TokenStore
from . import e1_census as e1

DATASETS = ("mini_v2", "exgentic_v2", "lmcache", "open_swe_traces")
TIMING = {
    "mini_v2": "recorded",
    "exgentic_v2": "recorded",
    "lmcache": "recorded",
    "open_swe_traces": "synthetic",
}
GAPS_FROM = "mini_v2"
TIERS = ("core", "sensitivity")
ROW_KINDS = ("capacity", "unbounded", "ttl", "session")
INF = math.inf
# Groups added by the 2026-12-19 lead decision: estimated and printed apart from the 2026-12-18
# grid, whose estimate alone is held to the budget.
ADDED_GROUPS = ("session_core",)
# The cell P4 names: concurrency 16, B = 64, gap scale 1 (recorded timing counts as 1).
P4_CELL = {"concurrency": 16, "block_size": 64}
CSV_LIMIT_BYTES = 1_000_000
CSV_FIELDS = (
    "dataset",
    "scaffold",
    "entry",
    "tier",
    "group",
    "note",
    "concurrency",
    "gap_scale",
    "block_size",
    "capacity_x",
    "policy",
    "ttl_s",
    "scope",
    "publish",
    "seed",
    "prompt_tokens",
    "w_tokens",
    "cached",
    "evicted",
    "overflow_blocks",
    "expired",
    "capacity_blocks",
    "R",
    "R_rel_ideal",
)
PER_SEED = (
    "seed",
    "prompt_tokens",
    "w_tokens",
    "cached",
    "evicted",
    "overflow_blocks",
    "expired",
    "capacity_blocks",
    "R",
    "R_rel_ideal",
)


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "experiments.toml", "rb") as f:
        return tomllib.load(f)["e6"]


@dataclass(frozen=True)
class Setting:
    capacity_x: float
    policy: str
    ttl_s: float | None
    scope: str
    publish: str

    @property
    def is_ideal(self) -> bool:
        return math.isinf(self.capacity_x) and self.ttl_s is None and self.scope == "global"

    def label(self) -> dict:
        return {
            "capacity_x": "inf" if math.isinf(self.capacity_x) else self.capacity_x,
            "policy": self.policy,
            "ttl_s": "none" if self.ttl_s is None else self.ttl_s,
            "scope": self.scope,
            "publish": self.publish,
        }

    def profile(self, block_size: int, w_tokens: float, grid: dict) -> EngineProfile:
        cap = None
        if not math.isinf(self.capacity_x):
            cap = int(round(self.capacity_x * w_tokens / block_size))
        return EngineProfile(
            "e6",
            block_size=block_size,
            capacity_blocks=cap,
            capacity_counts=grid["capacity_counts"],
            policy=self.policy,
            ttl_s=self.ttl_s,
            min_prefill=grid["min_prefill"],
            min_cacheable_tokens=0,
            cache_output=grid["cache_output"],
            publish=self.publish,
            scope=self.scope,
        )


def setting_key(s: Setting) -> str:
    lab = s.label()
    return f"{s.publish}/{s.scope}/x={lab['capacity_x']}/{s.policy}/ttl={lab['ttl_s']}"


@dataclass(frozen=True)
class GridCell:
    """One fleet (concurrency, gap scale, seed, block size) simulated under one setting."""

    tier: str
    group: str
    concurrency: float
    gap_scale: float | None  # None: recorded timing
    seed: int
    block_size: int
    setting: Setting

    @property
    def fleet(self) -> tuple:
        return (self.concurrency, self.gap_scale, self.seed, self.block_size)


def fleet_size(grid: dict, timing: str) -> int:
    """Sessions per fleet at most: fleets with synthetic timing are smaller."""
    return int(grid["max_sessions"] if timing == "recorded" else grid["max_sessions_synthetic"])


def row_note(grid: dict, timing: str, concurrency: float) -> str | None:
    if timing == "synthetic" and concurrency in grid.get("short_steady_state_concurrency", []):
        return "short steady state"
    return None


def exact_rules(grid: dict) -> bool:
    """True when the cache rules are the census rules, so the exact checks apply."""
    return grid["min_prefill"] == 0 and not grid["cache_output"]


def _base_policy(grid: dict) -> str:
    """Policy of the rows at unbounded capacity, where the policy never acts."""
    policies = list(grid["policies"])
    return "lru" if "lru" in policies else policies[0]


def _rule_settings(rule: dict, grid: dict) -> list[Setting]:
    first = _base_policy(grid)
    policies = [p for p in grid["policies"] if p in rule.get("policies", grid["policies"])]
    caps = sorted({float(x) for x in grid["capacity_x"] if math.isfinite(x)})
    ttls = sorted({float(t) for t in grid["ttl_s"] if math.isfinite(t)})
    out = []
    for pub in grid["publish"]:
        for kind in rule["rows"]:
            if kind == "capacity":
                out += [Setting(x, p, None, "global", pub) for x in caps for p in policies]
            elif kind == "unbounded":
                out.append(Setting(INF, first, None, "global", pub))
            elif kind == "ttl":
                out += [Setting(INF, first, t, "global", pub) for t in ttls]
            elif kind == "session":
                out += [Setting(INF, first, None, s, pub) for s in grid["scopes"] if s != "global"]
            else:
                raise ValueError(f"unknown row kind {kind!r}; choose from {ROW_KINDS}")
    return out


def expand(grid: dict, timing: str) -> list[GridCell]:
    """Every grid cell for one timing kind: the tier rules, within the grid's axes.

    Concurrency, block size and gap scale must appear in both the rule and the axis; capacities,
    TTLs, scopes and publish settings come from the axes; ``max_seeds`` (command line) caps the
    seeds of every rule. Recorded timing counts as gap scale 1. A cell given by two rules keeps
    the tier of the first. Every fleet must hold the unbounded row of each publish setting.
    """
    gap_axis = {float(g) for g in grid["gap_scale"]}
    cells: dict[tuple, GridCell] = {}
    for rule in grid["tiers"]:
        if rule["tier"] not in TIERS:
            raise ValueError(f"unknown tier {rule['tier']!r}; choose from {TIERS}")
        rule_gaps = [float(g) for g in rule["gap_scale"]]
        if timing == "recorded":
            gaps = [None] if 1.0 in rule_gaps else []
        else:
            gaps = [g for g in rule_gaps if g in gap_axis]
        seeds = min(int(rule["seeds"]), int(grid.get("max_seeds", rule["seeds"])))
        rule_settings = _rule_settings(rule, grid)
        for conc in [c for c in rule["concurrency"] if c in grid["concurrency"]]:
            for gap in gaps:
                for k in range(seeds):
                    for b in [b for b in rule["block_sizes"] if b in grid["block_sizes"]]:
                        for s in rule_settings:
                            cell = GridCell(
                                rule["tier"], rule["group"], conc, gap, grid["seed_base"] + k, b, s
                            )
                            cells.setdefault((cell.fleet, s), cell)
    if not cells:
        raise ValueError("no grid cell left after the command-line options")
    held = defaultdict(set)
    for fleet, s in cells:
        held[fleet].add(s)
    first = _base_policy(grid)
    for fleet, present in held.items():
        for pub in grid["publish"]:
            if Setting(INF, first, None, "global", pub) not in present:
                raise ValueError(f"fleet {fleet} has no unbounded row for publish={pub}")
    return list(cells.values())


def check_settings(present, grid: dict) -> list[Setting]:
    """Settings a fleet simulates only for the exact checks, because no row of it has them."""
    if not exact_rules(grid):
        return []
    first = _base_policy(grid)
    have = set(present)
    want = [
        Setting(INF, first, None, "global", "arrive"),
        Setting(INF, first, None, "session", "arrive"),
    ]
    return [s for s in want if s not in have]


def timing_model(ds: str, gap_scale: float | None, gaps: np.ndarray | None) -> TimingModel:
    if TIMING[ds] == "recorded":
        return TimingModel("recorded")
    if gaps is None or not len(gaps):
        raise ValueError(f"synthetic timing for {ds} needs the {GAPS_FROM} gaps: run it first")
    return TimingModel("synthetic", float(gap_scale), tuple(float(g) for g in gaps))


# ---------------------------------------------------------------- one cell


@dataclass
class Clock:
    """Seconds and request counts, for throughput and the main-split estimate."""

    sim_s: float = 0.0
    sim_requests: int = 0
    fleet_s: float = 0.0
    fleet_requests: int = 0

    def add(self, other: Clock) -> None:
        self.sim_s += other.sim_s
        self.sim_requests += other.sim_requests
        self.fleet_s += other.fleet_s
        self.fleet_requests += other.fleet_requests


def run_fleet(
    sessions,
    block_size,
    conc,
    timing,
    seed,
    grid,
    grid_settings,
    clock: Clock,
    max_sessions: int,
    detail: dict | None = None,
    check_only: bool = True,
):
    """Simulate one fleet under every setting; return (fleet info, per-setting totals, checks).

    With ``check_only`` the settings in ``check_settings`` are simulated as well, for the checks
    only. Slot tables (per scope) and clairvoyant next-use indexes are built once per fleet,
    before the settings run. ``detail``, when given, receives the build time and the seconds
    per request of that preparation and of every setting.
    """
    start = time.perf_counter()
    f = build_fleet(
        sessions,
        block_size=block_size,
        concurrency=conc,
        timing=timing,
        seed=seed,
        max_sessions=max_sessions,
    )
    sim = FastSim(f.trace)
    build_s = time.perf_counter() - start
    n = max(len(f.trace), 1)
    used = [*grid_settings, *(check_settings(grid_settings, grid) if check_only else [])]
    prepare = {}
    for scope in dict.fromkeys(s.scope for s in used):
        t0 = time.perf_counter()
        sim.slots(scope)
        prepare[f"slots/{scope}"] = (time.perf_counter() - t0) / n
    for scope in dict.fromkeys(s.scope for s in used if s.policy == "clairvoyant"):
        t0 = time.perf_counter()
        sim.references(scope, grid["min_prefill"])
        prepare[f"references/{scope}"] = (time.perf_counter() - t0) / n
    clock.sim_s += sum(prepare.values()) * n
    per_setting = {}
    totals = {}
    for s in used:
        t0 = time.perf_counter()
        out = sim.run(s.profile(block_size, f.w_tokens, grid))
        dt = time.perf_counter() - t0
        clock.sim_s += dt
        clock.sim_requests += len(out)
        per_setting[setting_key(s)] = dt / n
        totals[s] = {
            "cached": sum(o.cached_tokens for o in out),
            "evicted": sum(o.evicted for o in out),
            "overflow_blocks": sum(o.overflow_blocks for o in out),
            "expired": sum(o.expired for o in out),
            "capacity_blocks": s.profile(block_size, f.w_tokens, grid).capacity_blocks,
        }
    checks = {}
    for s, tot in totals.items():
        if not (exact_rules(grid) and math.isinf(s.capacity_x) and s.ttl_s is None):
            continue
        if s.publish != "arrive":
            continue
        if s.scope == "global":
            checks["global"] = (tot["cached"], expected_global_cached(f, block_size))
        else:
            checks["session"] = (tot["cached"], expected_session_cached(f, block_size))
    totals = {s: totals[s] for s in grid_settings}
    clock.fleet_s += time.perf_counter() - start
    clock.fleet_requests += len(f.trace)
    if detail is not None:
        detail.update(
            {
                "build_s": build_s,
                "requests": len(f.trace),
                "prepare": prepare,
                "settings": per_setting,
            }
        )
    info = {
        "concurrency": conc,
        "seed": seed,
        "block_size": block_size,
        "sessions": f.n_sessions,
        "requests": len(f.trace),
        "prompt_tokens": f.prompt_tokens,
        "w_tokens": f.w_tokens,
        "span_s": f.span_s,
        "mean_duration_s": f.mean_duration_s,
        "duplicate_tasks": f.duplicate_tasks,
        "no_timing": f.no_timing,
        "timing_fixes": f.timing_fixes,
    }
    return info, totals, checks


def static_prefix(sessions: list[Session]) -> int:
    """Tokens shared by the first prompt of every session in the cell."""
    firsts = [s.prompts[0] for s in sessions if s.prompts]
    if not firsts:
        return 0
    return min(reuse.lcp(firsts[0], x) for x in firsts)


def run_cell(cell, sessions, ds, grid, opts, gaps, e1_index, clocks: dict) -> dict:
    timing_kind = TIMING[ds]
    grid_cells = expand(grid, timing_kind)
    by_fleet: dict[tuple, list[GridCell]] = defaultdict(list)
    for c in grid_cells:
        by_fleet[c.fleet].append(c)
    models = {g: timing_model(ds, g, gaps) for g in {c.gap_scale for c in grid_cells}}
    first = _base_policy(grid)
    ideal_of = {pub: Setting(INF, first, None, "global", pub) for pub in grid["publish"]}
    fleets = []
    per = defaultdict(lambda: defaultdict(list))
    labels = {}
    checks = {"global": [0, 0], "session": [0, 0], "e1_json": [0, 0]}
    for (conc, gap_scale, seed, b), members in by_fleet.items():
        info, totals, chk = run_fleet(
            sessions,
            b,
            conc,
            models[gap_scale],
            seed,
            grid,
            [m.setting for m in members],
            clocks[b],
            fleet_size(grid, timing_kind),
            check_only=opts["split"] == "dev",
        )
        tier = "core" if any(m.tier == "core" for m in members) else "sensitivity"
        fleets.append({**info, "gap_scale": gap_scale, "tier": tier})
        for m in members:
            labels[(conc, gap_scale, b, m.setting)] = (m.tier, m.group)
        for s, tot in totals.items():
            row = per[(conc, gap_scale, b, s)]
            row["seed"].append(seed)
            row["prompt_tokens"].append(info["prompt_tokens"])
            row["w_tokens"].append(info["w_tokens"])
            for key, value in tot.items():
                row[key].append(value)
        for name, (got, want) in chk.items():
            checks[name][0] += 1
            checks[name][1] += int(got != want)
        if "session" in chk and info["sessions"] == len(sessions):
            ref = e1_index.get((cell.dataset, cell.scaffold, cell.entry))
            if ref is not None and b in ref["U"]:
                want_u = ref["U"][b]
                got_u = info["prompt_tokens"] - chk["session"][0]
                checks["e1_json"][0] += 1
                checks["e1_json"][1] += int(
                    (got_u, info["prompt_tokens"]) != (want_u, ref["prompt_tokens"])
                )
    rows = []
    for (conc, gap_scale, b, s), row in list(per.items()):
        ideal = per[(conc, gap_scale, b, ideal_of[s.publish])]
        r = [c / p if p else 0.0 for c, p in zip(row["cached"], row["prompt_tokens"], strict=True)]
        r0 = {
            sd: c / p if p else 0.0
            for sd, c, p in zip(ideal["seed"], ideal["cached"], ideal["prompt_tokens"], strict=True)
        }
        rel = [x / r0[sd] if r0[sd] else None for x, sd in zip(r, row["seed"], strict=True)]
        tier, group = labels[(conc, gap_scale, b, s)]
        rows.append(
            {
                "tier": tier,
                "group": group,
                "note": row_note(grid, timing_kind, conc),
                "concurrency": conc,
                "gap_scale": gap_scale,
                "block_size": b,
                **s.label(),
                **{k: list(v) for k, v in row.items()},
                "R": r,
                "R_range": [min(r), max(r)],
                "R_rel_ideal": rel,
                "R_rel_ideal_range": [min(x for x in rel if x is not None), max(rel)]
                if all(x is not None for x in rel)
                else None,
            }
        )
    rows.sort(
        key=lambda x: (
            x["concurrency"],
            str(x["gap_scale"]),
            x["block_size"],
            x["publish"],
            x["scope"],
            str(x["capacity_x"]),
            x["policy"],
            str(x["ttl_s"]),
        )
    )
    return {
        **opts["cell_options"],
        "scaffold": cell.scaffold,
        "entry": cell.entry,
        "timing": TIMING[ds],
        "sessions_in_cell": len(sessions),
        "calls_in_cell": int(sum(len(s.idx) for s in sessions)),
        "static_prefix_tokens": static_prefix(sessions),
        "grid_cells": dict(Counter(c.tier for c in grid_cells)),
        "fleets": fleets,
        "rows": rows,
        "checks": checks,
    }


# ---------------------------------------------------------------- driver


def _source_hash() -> str:
    src = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for name in ("reuse", "render", "tokens", "schema"):
        digest.update((src / f"{name}.py").read_bytes())
    for name in ("profile", "cache", "clairvoyant", "fleet"):
        digest.update((src / "sim" / f"{name}.py").read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def e1_cells(results_dir: Path, split: str, tokenizer: str) -> dict:
    """(dataset, scaffold, entry) -> E1 prompt tokens and best-scope U at m = 0 per B."""
    path = results_dir / split / "e1_census.json"
    if not path.exists():
        return {}
    out = {}
    for c in json.loads(path.read_text())["cells"]:
        if c["tokenizer"] != tokenizer or e1.cell_renderer(c) != "chatml_generic":
            continue
        out[(c["dataset"], c["scaffold"], c["entry"])] = {
            "prompt_tokens": c["prompt_tokens"],
            "trajectories": c["trajectories"],
            "calls": c["calls"],
            "U": {g["B"]: g["U"] for g in c["grid"]["best"]["0"]},
        }
    return out


def shard_owner(weights: dict, n: int) -> dict:
    """Longest work first: each cell goes to the shard with the least work so far (ties: lowest).

    Deterministic for the same weights, so separate worker processes agree on the assignment.
    """
    load = [0.0] * n
    owner = {}
    for key in sorted(weights, key=lambda k: (-weights[k], k.dataset, k.scaffold, k.entry)):
        i = min(range(n), key=lambda j: (load[j], j))
        owner[key] = i
        load[i] += weights[key]
    return owner


def cell_weights(sizes: dict, e1_index: dict, grid: dict) -> dict:
    """Requests per fleet of each cell: sessions up to the fleet size times calls per session.

    Calls per session come from the E1 census of the same split; without it every session
    counts as one call.
    """
    out = {}
    for key, counter in sizes.items():
        n = counter.total()
        ref = e1_index.get((key.dataset, key.scaffold, key.entry))
        per = ref["calls"] / ref["trajectories"] if ref and ref["trajectories"] else 1.0
        out[key] = min(n, fleet_size(grid, TIMING[key.dataset])) * per
    return out


def _write_atomic(path: Path, doc: dict) -> None:
    """Write through a temporary file named by process id, safe when two workers write at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False) + "\n")
    tmp.replace(path)


def run(
    split: str,
    datasets: list[str],
    opts: dict,
    results_dir: Path,
    echo: Callable[[str], None],
) -> dict:
    """``opts`` holds the grid (config values overridden by the command line).

    ``opts["shard"] = (k, n)`` computes only the cells that ``shard_owner`` gives to shard k of n
    (0-based) and leaves the others; the work cache then holds them for a later full run. On the
    dev split each dataset's first cell also calibrates the runtime estimate; the main split
    neither calibrates nor estimates.
    """
    start = time.perf_counter()
    grid = opts["grid"]
    code = _source_hash()
    tokenizer = grid["tokenizer"]
    sizes, fingerprints, _, coverage = e1._index(datasets, split)
    e1_index = e1_cells(results_dir, split, tokenizer)
    shard = opts.get("shard")
    owner = shard_owner(cell_weights(sizes, e1_index, grid), shard[1]) if shard else None
    verification = results_dir / split / "verify_tokens.json"
    work = cache_root() / "work" / "e6_fleet" / split
    clocks: dict[int, Clock] = defaultdict(Clock)
    prep: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    cells = []
    computed = 0
    calib_sessions: dict[str, list[Session]] = {}
    calib_gaps: dict[str, np.ndarray | None] = {}
    revisions = {}
    hash_sizes = sorted(set(opts["block_sizes"]) | set(opts["full_grid"]["block_sizes"]))
    for ds in datasets:
        cfg = dataset_config(ds)
        revisions[ds] = cfg.get("revision", "S3 ETag per file in manifest.jsonl")
        renderer = renderer_for(grid["renderer"], cfg)
        store = TokenStore(tokenizer, max_entries=10_000)
        options = {"dataset": ds, "tokenizer": tokenizer, "tokenizer_sha256": store.sha256}
        options.update(renderer.describe())
        if store.tok.whole_string:
            bad = e1._verified_mismatches(verification, {**options, "split": split, **coverage[ds]})
            if bad:
                echo(f"{ds} {tokenizer}: {bad} tokenization mismatches, using whole-call encoding")
                store.whole_call = True
        options["whole_call"] = store.whole_call
        gaps_path = work / f"gaps_{GAPS_FROM}.json"
        gaps = None
        if TIMING[ds] == "synthetic" and gaps_path.exists():
            gaps = np.array(json.loads(gaps_path.read_text())["gaps"])
        cell_opts = {**opts, "cell_options": options, "split": split}
        keyed = {
            key: work
            / (
                hashlib.sha256(
                    json.dumps(
                        [code, fingerprints[key].hexdigest(), options, opts["cache_key"]],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                + ".json"
            )
            for key in sizes
            if key.dataset == ds
        }
        pending = {
            k: p
            for k, p in keyed.items()
            if not p.exists() and (owner is None or owner[k] == shard[0])
        }
        need_gaps = ds == GAPS_FROM and not gaps_path.exists()
        # The gap file needs every session's recorded times, so every cell is prepared for it.
        wanted = set(keyed) if need_gaps else set(pending)
        calibrating = split == "dev" and ds not in calib_sessions
        results = {k: json.loads(p.read_text()) for k, p in keyed.items() if p.exists()}
        held = defaultdict(list)
        measured = defaultdict(hashlib.sha256)
        all_gaps = []
        if wanted or calibrating:
            for t in iter_dataset(ds, split):
                key = e1.Cell.of(t)
                if key not in wanted and not (calibrating and ds not in calib_sessions):
                    continue
                measured[key].update(t.dumps().encode())
                t0 = time.perf_counter()
                held[key].append(prepare_session(t, renderer, store, hash_sizes))
                prep[ds][0] += time.perf_counter() - t0
                prep[ds][1] += len(t.calls)
                if len(held[key]) < sizes[key].total():
                    continue
                if measured[key].digest() != fingerprints[key].digest():
                    raise ValueError(f"normalized store changed during E6 for {key}")
                sessions = held.pop(key)
                if calibrating and ds not in calib_sessions:
                    calib_sessions[ds] = sessions
                    calib_gaps[ds] = gaps
                if need_gaps:
                    all_gaps.append(recorded_gaps(sessions))
                if key in pending:
                    result = run_cell(key, sessions, ds, grid, cell_opts, gaps, e1_index, clocks)
                    e1.write_json(pending.pop(key), result)
                    results[key] = result
                    computed += 1
                    echo(_cell_line(result, opts))
            if pending:
                raise ValueError("normalized store changed during E6")
        if need_gaps and all_gaps:
            g = np.concatenate(all_gaps)
            _write_atomic(gaps_path, {"split": split, "n": int(len(g)), "gaps": g.tolist()})
        cells += [results[k] for k in sorted(results, key=lambda k: k.entry)]
        del store

    totals = {"global": [0, 0], "session": [0, 0], "e1_json": [0, 0]}
    overflow_rows = 0
    for c in cells:
        for name, (n, bad) in c["checks"].items():
            totals[name][0] += n
            totals[name][1] += bad
        overflow_rows += sum(1 for r in c["rows"] if "overflow_blocks" in r)
    throughput = {
        str(b): {
            "requests_simulated": c.sim_requests,
            "sim_s": c.sim_s,
            "requests_per_s": c.sim_requests / c.sim_s,
            "provisional": True,
        }
        for b, c in sorted(clocks.items())
        if c.sim_s
    }
    calibs = {
        ds: calibrate((ds, s), opts, echo, calib_gaps.get(ds)) for ds, s in calib_sessions.items()
    }
    calib = next(iter(calibs.values()), None)
    estimate = None
    if split == "dev" and calib is not None:
        prep_s = sum(v[0] for v in prep.values())
        prep_calls = sum(v[1] for v in prep.values())
        build_per_call = prep_s / prep_calls if prep_calls else 0.0
        prep_by_ds = {ds: v[0] / v[1] for ds, v in prep.items() if v[1]}
        estimate = estimate_main(opts, results_dir, build_per_call, calib, calibs, prep_by_ds)
    elapsed = time.perf_counter() - start
    return {
        "experiment": "e6_fleet",
        "split": split,
        "seed": grid["seed_base"],
        "shard": list(shard) if shard else None,
        "source_sha256": code,
        "dataset_revisions": revisions,
        "grid": {k: _jsonable(v) for k, v in grid.items()},
        "run_options": {
            "concurrency": opts["concurrency"],
            "block_sizes": opts["block_sizes"],
            "max_seeds": grid.get("max_seeds"),
        },
        "service_model": "n_prefill / 5000 + n_out / 50 s; recorded completion stamps only: "
        "arrival = max(previous stamp, stamp - service); recorded gaps only (lmcache pre_gap): "
        "arrival = previous finish + gap",
        "checks": {
            "global_unbounded_arrive_vs_lcp_over_earlier_requests": totals["global"],
            "session_unbounded_arrive_vs_e1_best_scope": totals["session"],
            "session_vs_e1_census_json": totals["e1_json"],
        },
        "rows_with_overflow_counts": overflow_rows,
        "cells_computed": computed,
        "elapsed_s": elapsed,
        "throughput": throughput,
        "calibration": calib,
        "calibration_by_dataset": calibs,
        "estimate_main": estimate,
        "cells": sorted(cells, key=lambda c: (c["dataset"], c["entry"])),
    }


def _jsonable(v):
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


def _cell_line(cell: dict, opts: dict) -> str:
    parts = [f"  {cell['dataset']} {cell['entry']}: sessions {cell['sessions_in_cell']}"]
    parts.append(f"calls {cell['calls_in_cell']} static prefix {cell['static_prefix_tokens']}")
    concs = sorted({r["concurrency"] for r in cell["rows"]})
    shown = 16 if 16 in concs else concs[0]
    for r in cell["rows"]:
        if r["capacity_x"] == 1 and r["policy"] == "lru" and r["scope"] == "global":
            if (
                r["concurrency"] == shown
                and r["gap_scale"] in (None, 1.0)
                and r["R_rel_ideal_range"]
            ):
                lo, hi = r["R_rel_ideal_range"]
                parts.append(
                    f"| c={shown:g} B={r['block_size']} {r['publish']} lru at W: {lo:.4f}..{hi:.4f}"
                )
    return " ".join(parts)


# ---------------------------------------------------------------- runtime estimate


def calibrate(prepared, opts: dict, echo: Callable[[str], None], gaps=None) -> dict:
    """Seconds per request of fleet building and of every setting of the tiered grid, per B.

    One fleet of the given cell at concurrency 16 runs every setting that any grid cell (either
    timing kind) uses at that block size, without check-only runs, as on the main split.
    Synthetic timing uses ``gaps`` at gap scale 1 when given.
    """
    ds, sessions = prepared
    full = opts["full_grid"]
    conc = 16 if 16 in full["concurrency"] else full["concurrency"][0]
    use = gaps if gaps is not None and len(gaps) else np.array([1.0])
    timing = timing_model(ds, 1.0, use)
    by_b: dict[int, dict[Setting, None]] = defaultdict(dict)
    for kind in ("recorded", "synthetic"):
        for c in expand(full, kind):
            by_b[c.block_size][c.setting] = None
    size = fleet_size(full, TIMING[ds])
    out = {"dataset": ds, "concurrency": conc, "max_sessions": size}
    per = {}
    for b, chosen in sorted(by_b.items()):
        clock = Clock()
        detail: dict = {}
        seed = full["seed_base"]
        args = (sessions, b, conc, timing, seed, full, list(chosen), clock, size, detail)
        run_fleet(*args, check_only=False)
        per[str(b)] = {
            "requests": detail["requests"],
            "build_s_per_request": detail["build_s"] / max(detail["requests"], 1),
            "prepare_s_per_request": detail["prepare"],
            "settings": detail["settings"],
            "sim_requests_per_s": clock.sim_requests / clock.sim_s if clock.sim_s else None,
            "fleet_s_per_request": clock.fleet_s / max(clock.fleet_requests, 1),
        }
    out["per_block_size"] = per
    return out


def _fixed_cost(cost: dict, members: list[GridCell]) -> float:
    """Seconds per request of the slot tables and clairvoyant indexes these cells need."""
    prep = cost["prepare_s_per_request"]
    out = sum(prep[f"slots/{sc}"] for sc in {m.setting.scope for m in members})
    clv = {m.setting.scope for m in members if m.setting.policy == "clairvoyant"}
    return out + sum(prep[f"references/{sc}"] for sc in clv)


def estimate(
    full: dict,
    workload: dict,
    calib: dict,
    prep_s_per_call: float,
    calib_by_ds: dict | None = None,
    prep_by_ds: dict | None = None,
) -> dict:
    """Main-split seconds of the tiered grid with the configured workers.

    ``workload`` maps a dataset to (main sessions, calls per session) per cell. Each fleet holds
    at most ``fleet_size`` sessions. Per fleet, charged to the fleet's tier (core when any of its
    cells is core): building it, the slot table of each scope its cells use, and the clairvoyant
    next-use index when a cell uses that policy. Each grid cell is charged its setting's seconds
    per request under its own tier. The main split runs no check-only simulations. Preparation
    (tokenizing and hashing) covers every main session once.

    Cells of the groups in ``ADDED_GROUPS`` are charged to their group instead, together with any
    slot table or index that only they need; ``est_main_s`` (the budgeted figure) leaves them out
    and ``est_main_s_with_added`` includes them. ``calib_by_ds`` and ``prep_by_ds`` give a
    dataset its own measured costs; other datasets use ``calib`` and ``prep_s_per_call``.
    """
    raw = {"core": 0.0, "sensitivity": 0.0, "prepare": 0.0}
    added_raw = {g: 0.0 for g in ADDED_GROUPS}
    detail = {}
    counts = {}
    for ds, cells in workload.items():
        source = (calib_by_ds or {}).get(ds, calib)
        per_b = {int(b): v for b, v in source["per_block_size"].items()}
        timing = TIMING[ds]
        grid_cells = expand(full, timing)
        counts[ds] = dict(Counter(c.tier for c in grid_cells))
        cap = fleet_size(full, timing)
        requests = sum(min(n, cap) * calls for n, calls in cells)
        calls_all = sum(n * calls for n, calls in cells)
        by_fleet: dict[tuple, list[GridCell]] = defaultdict(list)
        for c in grid_cells:
            by_fleet[c.fleet].append(c)
        tiers = {"core": 0.0, "sensitivity": 0.0, **{g: 0.0 for g in ADDED_GROUPS}}
        for fleet, members in by_fleet.items():
            cost = per_b[fleet[3]]
            base = [m for m in members if m.group not in ADDED_GROUPS]
            if base:
                own = "core" if any(m.tier == "core" for m in base) else "sensitivity"
            else:
                own = members[0].group
            tiers[own] += requests * (cost["build_s_per_request"] + _fixed_cost(cost, base))
            for g in ADDED_GROUPS:
                extra = [m for m in members if m.group == g]
                if extra and base:
                    tiers[g] += requests * (
                        _fixed_cost(cost, base + extra) - _fixed_cost(cost, base)
                    )
                elif extra:
                    tiers[g] += requests * _fixed_cost(cost, extra)
            for m in members:
                key = m.group if m.group in ADDED_GROUPS else m.tier
                tiers[key] += requests * cost["settings"][setting_key(m.setting)]
        prep = calls_all * (prep_by_ds or {}).get(ds, prep_s_per_call)
        detail[ds] = {
            "timing": timing,
            "calibrated_on": source.get("dataset"),
            "fleet_size": cap,
            "fleets_per_cell": len(by_fleet),
            "main_requests_per_fleet_sum": requests,
            "main_calls": calls_all,
            "core_s": tiers["core"],
            "sensitivity_s": tiers["sensitivity"],
            "prepare_s": prep,
            "added_s": {g: tiers[g] for g in ADDED_GROUPS},
        }
        raw["core"] += tiers["core"]
        raw["sensitivity"] += tiers["sensitivity"]
        raw["prepare"] += prep
        for g in ADDED_GROUPS:
            added_raw[g] += tiers[g]
    workers = full["workers"]
    by_tier = {k: v / workers for k, v in raw.items()}
    added = {k: v / workers for k, v in added_raw.items()}
    total = sum(by_tier.values())
    return {
        "est_main_s": total,
        "by_tier": by_tier,
        "added": added,
        "est_main_s_with_added": total + sum(added.values()),
        "within_budget": total <= full["budget_s"],
        "workers": workers,
        "budget_s": full["budget_s"],
        "max_sessions": {
            "recorded": full["max_sessions"],
            "synthetic": full["max_sessions_synthetic"],
        },
        "grid_cells": counts,
        "datasets": detail,
    }


def estimate_main(
    opts: dict,
    results_dir: Path,
    build_per_call: float,
    calib: dict,
    calib_by_ds: dict | None = None,
    prep_by_ds: dict | None = None,
) -> dict:
    """``estimate`` for the main split, from dev measurements.

    Main cell sizes are the dev cells of the E1 census scaled by each dataset's main to dev call
    ratio (ledger). A dataset calibrated in this run uses its own costs.
    """
    full = opts["full_grid"]
    e1_index = e1_cells(results_dir, "dev", full["tokenizer"])
    by_ds = defaultdict(list)
    for (ds, _, _), c in e1_index.items():
        if ds in DATASETS:
            by_ds[ds].append(c)
    workload = {}
    for ds, cs in by_ds.items():
        led = ledger.load(ds)
        calls_all = sum(e.calls for e in led.entries.values())
        calls_dev = sum(c["calls"] for c in cs)
        ratio = (calls_all - calls_dev) / calls_dev if calls_dev else 0.0
        workload[ds] = [
            (c["trajectories"] * ratio, c["calls"] / c["trajectories"])
            for c in cs
            if c["trajectories"]
        ]
    out = estimate(full, workload, calib, build_per_call, calib_by_ds, prep_by_ds)
    out["build_s_per_call"] = build_per_call
    out["build_s_per_call_by_dataset"] = prep_by_ds or {}
    out["datasets_without_dev_cells"] = [ds for ds in DATASETS if ds not in by_ds]
    out["assumption"] = (
        "seconds per request measured on a dataset's calibration fleet apply to every fleet size "
        "of that dataset; datasets not calibrated in the run use the first calibration; work "
        "divides evenly over the workers; PROVISIONAL"
    )
    return out


def merge(old: dict | None, new: dict) -> dict:
    """Replace the cells of the datasets just computed and keep the others."""
    if not old or old.get("split") != new["split"]:
        return new
    done = {c["dataset"] for c in new["cells"]}
    kept = [c for c in old.get("cells", []) if c["dataset"] not in done]
    out = dict(new)
    out["dataset_revisions"] = {**old.get("dataset_revisions", {}), **new["dataset_revisions"]}
    out["cells"] = sorted(kept + new["cells"], key=lambda c: (c["dataset"], c["entry"]))
    return out


write_json = e1.write_json


# ---------------------------------------------------------------- main-split result files


def _csv_value(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def long_rows(cell: dict) -> list[dict]:
    """One record per row and seed, without derived range fields."""
    out = []
    for r in cell["rows"]:
        for i in range(len(r["seed"])):
            rec = {k: cell[k] for k in ("dataset", "scaffold", "entry")}
            rec.update({k: r[k] for k in CSV_FIELDS[3:14]})
            rec.update({k: r[k][i] for k in PER_SEED})
            out.append(rec)
    return out


def _csv_text(records: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for rec in records:
        w.writerow({k: _csv_value(rec[k]) for k in CSV_FIELDS})
    return buf.getvalue()


def write_tables(cells: list[dict], out_dir: Path, limit: int = CSV_LIMIT_BYTES) -> list[str]:
    """One CSV per dataset and tier (``<dataset>_<tier>.csv``), split by concurrency
    (``<dataset>_<tier>_c<concurrency>.csv``) when a file would exceed ``limit`` bytes.

    Earlier files of the datasets written are removed first. Returns the file names.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    by_file: dict[tuple, list[dict]] = defaultdict(list)
    for cell in cells:
        for rec in long_rows(cell):
            by_file[(cell["dataset"], rec["tier"])].append(rec)
    for ds in {c["dataset"] for c in cells}:
        for old in out_dir.glob(f"{ds}_*.csv"):
            old.unlink()
    names = []
    for (ds, tier), records in sorted(by_file.items()):
        text = _csv_text(records)
        if len(text.encode()) <= limit:
            parts = {f"{ds}_{tier}.csv": text}
        else:
            by_conc: dict[float, list[dict]] = defaultdict(list)
            for rec in records:
                by_conc[rec["concurrency"]].append(rec)
            parts = {f"{ds}_{tier}_c{c:g}.csv": _csv_text(rs) for c, rs in sorted(by_conc.items())}
        for name, body in parts.items():
            if len(body.encode()) > limit:
                raise ValueError(f"{name} is over {limit} bytes even split by concurrency")
            (out_dir / name).write_text(body)
            names.append(name)
    return names


def _parse(field: str, text: str):
    if field in ("dataset", "scaffold", "entry", "tier", "group", "policy", "scope", "publish"):
        return text
    if field == "note":
        return text or None
    if field in ("capacity_x", "ttl_s") and text in ("inf", "none"):
        return text
    if text == "":
        return None
    if field in ("seed", "block_size", "cached", "evicted", "overflow_blocks", "expired"):
        return int(text)
    if field in ("capacity_blocks", "prompt_tokens"):
        return int(text)
    if field == "concurrency":
        x = float(text)
        return int(x) if x.is_integer() else x
    return float(text)


def read_tables(out_dir: Path) -> list[dict]:
    """Rows in the format of the dev result file (per-seed lists and ranges), per cell."""
    rows: dict[tuple, dict] = {}
    cells: dict[tuple, dict] = {}
    for path in sorted(out_dir.glob("*.csv")):
        with path.open() as f:
            for raw in csv.DictReader(f):
                rec = {k: _parse(k, raw[k]) for k in CSV_FIELDS}
                ckey = (rec["dataset"], rec["scaffold"], rec["entry"])
                cells.setdefault(ckey, {"dataset": ckey[0], "scaffold": ckey[1], "entry": ckey[2]})
                rkey = (ckey, *(_hashable(rec[k]) for k in CSV_FIELDS[3:14]))
                row = rows.setdefault(
                    rkey, {**{k: rec[k] for k in CSV_FIELDS[3:14]}, **{k: [] for k in PER_SEED}}
                )
                for k in PER_SEED:
                    row[k].append(rec[k])
    by_cell = defaultdict(list)
    for rkey, row in rows.items():
        order = sorted(range(len(row["seed"])), key=lambda i: row["seed"][i])
        for k in PER_SEED:
            row[k] = [row[k][i] for i in order]
        row["R_range"] = [min(row["R"]), max(row["R"])]
        rel = row["R_rel_ideal"]
        ok = all(x is not None for x in rel)
        row["R_rel_ideal_range"] = [min(rel), max(rel)] if ok else None
        by_cell[rkey[0]].append(row)
    return [{**cells[k], "rows": by_cell[k]} for k in sorted(cells)]


def _hashable(v):
    return "none" if v is None else v


def load_result(results_dir: Path, split: str) -> dict:
    """The E6 result of a split with every row: main rows come from ``results/main/e6/``."""
    doc = json.loads((results_dir / split / "e6_fleet.json").read_text())
    if split != "main":
        return doc
    rows = {_cell_id(c): c["rows"] for c in read_tables(results_dir / split / "e6")}
    for c in doc["cells"]:
        c["rows"] = rows.get(_cell_id(c), [])
    return doc


def _cell_id(cell: dict) -> str:
    """Dataset, scaffold and entry: D2 repeats an entry name under several scaffolds."""
    return f"{cell['dataset']}:{cell['scaffold']}:{cell['entry']}"


def _p4_rows(cell: dict) -> list[dict]:
    return [
        r
        for r in cell["rows"]
        if r["concurrency"] == P4_CELL["concurrency"]
        and r["block_size"] == P4_CELL["block_size"]
        and r["gap_scale"] in (None, 1.0)
        and r["tier"] == "core"
    ]


def _span(values: list[float]) -> list[float] | None:
    return [min(values), max(values)] if values else None


def p4_cell(cell: dict) -> dict:
    """P4 for one cell, per publish setting: R relative to the unbounded row at capacity W and
    2W for each policy, and the cross-trajectory share of saved tokens (unbounded global minus
    unbounded session cached tokens, over unbounded global), each as [min, max] over seeds."""
    out = {}
    rows = _p4_rows(cell)
    for pub in sorted({r["publish"] for r in rows}):
        mine = [r for r in rows if r["publish"] == pub]
        entry: dict = {}
        for r in mine:
            if r["scope"] == "global" and r["ttl_s"] == "none" and r["capacity_x"] in (1.0, 2.0):
                name = f"{r['policy']}_{'W' if r['capacity_x'] == 1.0 else '2W'}"
                entry[name] = _span([x for x in r["R_rel_ideal"] if x is not None])
        ideal = next(
            (
                r
                for r in mine
                if r["capacity_x"] == "inf" and r["scope"] == "global" and r["ttl_s"] == "none"
            ),
            None,
        )
        session = next((r for r in mine if r["scope"] == "session"), None)
        if ideal and session:
            g = dict(zip(ideal["seed"], ideal["cached"], strict=True))
            shares = [
                (g[s] - c) / g[s]
                for s, c in zip(session["seed"], session["cached"], strict=True)
                if g.get(s)
            ]
            entry["cross_trajectory_share"] = _span(shares)
        entry["seeds"] = sorted({s for r in mine for s in r["seed"]})
        out[pub] = entry
    return out


def p4_summary(cells: list[dict]) -> dict:
    """P4 per cell (key ``<dataset>:<scaffold>:<entry>``), and per dataset and scaffold over its
    cells: the median of the seed midpoints, the smallest seed minimum and the largest seed
    maximum (keys ``<publish>.<name>``).

    ``share_ratio_max_over_min`` compares the median cross-trajectory share between scaffolds
    (all datasets); it is null when the smallest share is 0.
    """
    per_cell = {_cell_id(c): p4_cell(c) for c in cells}
    groups: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    for c in cells:
        p = per_cell[_cell_id(c)]
        for pub, entry in p.items():
            for name, span in entry.items():
                if name != "seeds" and span:
                    groups[f"{c['dataset']}:{c['scaffold']}"][f"{pub}.{name}"].append(span)
    by_scaffold = {
        g: {
            k: {
                "median": statistics.median((lo + hi) / 2 for lo, hi in v),
                "min": min(lo for lo, _ in v),
                "max": max(hi for _, hi in v),
                "cells": len(v),
            }
            for k, v in sorted(m.items())
        }
        for g, m in sorted(groups.items())
    }
    ratios = {}
    for pub in ("arrive", "done"):
        shares = [
            m[f"{pub}.cross_trajectory_share"]["median"]
            for m in by_scaffold.values()
            if f"{pub}.cross_trajectory_share" in m
        ]
        if shares:
            lo, hi = min(shares), max(shares)
            ratios[pub] = {"min": lo, "max": hi, "max_over_min": hi / lo if lo > 0 else None}
    return {
        "cell": {**P4_CELL, "gap_scale": 1, "tier": "core"},
        "per_cell": per_cell,
        "by_scaffold": by_scaffold,
        "share_ratio_max_over_min": ratios,
    }


def slim(doc: dict) -> dict:
    """The main-split JSON: every field except the rows (those go to ``write_tables``)."""
    out = {k: v for k, v in doc.items() if k != "cells"}
    out["cells"] = [{k: v for k, v in c.items() if k != "rows"} for c in doc["cells"]]
    return out


def finish_main(doc: dict, out_dir: Path) -> dict:
    """Add the CSV names and the P4 summary, both read back from the CSV files in ``out_dir``."""
    out = dict(doc)
    out["rows_files"] = sorted(p.name for p in out_dir.glob("*.csv"))
    out["rows_format"] = (
        "results/main/e6/<dataset>_<tier>[_c<concurrency>].csv, one row per setting and seed; "
        "range fields are recomputed by e6_fleet.read_tables"
    )
    out["p4"] = p4_summary(read_tables(out_dir))
    return out
