"""E7: engine replay against the simulator, negative controls, and the TTFT fit.

Token check: for every call of a closed-loop replay, the engine's cached tokens against the
prediction for that engine (``MlxLmTrieModel`` for mlx-lm; ``sim.cache.simulate`` with the
``slipstream`` profile for slipstream and the stub). Calls with preemptions are left out and
counted. Every mismatch gets a class: direction (engine above or below the prediction) and the
call's position (first call of its session, a prefix break, or a call that extends the previous
prompt of its session).

Negative controls run the prediction again with one rule perturbed (block size 32,
``cache_output=False``, ``min_prefill=0``, ``scope="session"``) on the same engine results; each
must disagree on at least one call, or the replay set cannot tell that rule apart.

Timing fit (PROVISIONAL unless run on a quiet machine): the first session is warmup and left
out; sessions are split in two halves by a hash of the session id; ``ttft = a + b * prefill`` is
fitted on one half and scored on the other (R^2 and MAPE), and the same for the baseline
``ttft = a + b * prompt``.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import replace

import numpy as np

from ..engines.mlx_oracle import TrieConfig, predict
from ..engines.replay_format import ReplayRecord
from ..reuse import lcp
from ..sim import cache as fast
from ..sim.profile import SLIPSTREAM, EngineProfile, Request

CONTROLS = ("block_size_32", "cache_output_false", "min_prefill_0", "scope_session")


def predict_profile(lines: list[dict], profile: EngineProfile) -> list[int]:
    reqs = []
    for i, ln in enumerate(lines):
        prompt = list(ln["prompt_token_ids"])
        out = list(ln.get("output_token_ids") or [])[: ln["max_new_tokens"]]
        reqs.append(
            Request(ln["session_id"], i, float(i), i + 0.5, len(prompt), tuple(prompt + out))
        )
    return [o.cached_tokens for o in fast.simulate(reqs, profile)]


def positions(lines: list[dict]) -> list[str]:
    """first | break | extends, per call, within its session."""
    prev: dict[str, list[int]] = {}
    out = []
    for ln in lines:
        p = ln["prompt_token_ids"]
        q = prev.get(ln["session_id"])
        if q is None:
            out.append("first")
        else:
            a, b = np.asarray(p), np.asarray(q)
            out.append("extends" if lcp(a, b) == b.size else "break")
        prev[ln["session_id"]] = p
    return out


def incomplete_calls(lines: list[dict], rows: list[dict]) -> list[str]:
    """Calls that failed, lack a time, or returned fewer tokens than the forced output."""
    bad = []
    for ln, r in zip(lines, rows, strict=False):
        want = min(len(ln.get("output_token_ids") or []), ln["max_new_tokens"])
        if (
            r.get("error")
            or r.get("finish_reason") == "error"
            or r.get("ttft_s") is None
            or r["output_tokens"] < want
        ):
            bad.append(r["call_id"])
    return bad


def compare(
    lines: list[dict], records: list[ReplayRecord], predicted: list[int], examples: int = 10
) -> dict:
    if [r.call_id for r in records] != [ln["call_id"] for ln in lines]:
        raise ValueError("report calls are not the trace calls in trace order")
    pos = positions(lines)
    classes: Counter[str] = Counter()
    first: dict[str, list[dict]] = {}
    exact = preempted = 0
    for ln, r, p, where in zip(lines, records, predicted, pos, strict=True):
        if r.preemptions > 0:
            preempted += 1
            continue
        if r.cached == p:
            exact += 1
            continue
        cls = f"engine_{'above' if r.cached > p else 'below'}_prediction:{where}"
        classes[cls] += 1
        if len(first.setdefault(cls, [])) < examples:
            first[cls].append({"call_id": ln["call_id"], "engine": r.cached, "predicted": p})
    n = len(records) - preempted
    return {
        "calls": n,
        "exact_matches": exact,
        "mismatches": n - exact,
        "excluded_preempted": preempted,
        "mismatch_classes": dict(sorted(classes.items())),
        "mismatch_examples": first,
        "positions": dict(Counter(pos)),
    }


def mlx_controls(base: TrieConfig) -> dict[str, TrieConfig]:
    return {
        "block_size_32": replace(base, block_size=32),
        "cache_output_false": replace(base, cache_output=False),
        "min_prefill_0": replace(base, min_prefill=0),
        "scope_session": replace(base, scope="session"),
    }


def profile_controls(base: EngineProfile) -> dict[str, EngineProfile]:
    return {
        "block_size_32": replace(base, block_size=32),
        "cache_output_false": replace(base, cache_output=False),
        "min_prefill_0": replace(base, min_prefill=0),
        "scope_session": replace(base, scope="session"),
    }


def check_mlx(
    lines: list[dict],
    rows: list[dict],
    records: list[ReplayRecord],
    config: TrieConfig,
    negative_controls: bool,
) -> dict:
    pred = predict(lines, config)
    out = {"prediction": "MlxLmTrieModel", "config": config.__dict__}
    out["token_check"] = compare(lines, records, [p["cached"] for p in pred])
    bad_bytes = [
        ln["call_id"]
        for ln, r, p in zip(lines, rows, pred, strict=True)
        if r.get("entry_nbytes") != p["nbytes"]
    ]
    out["entry_bytes_check"] = {
        "calls": len(rows),
        "mismatches": len(bad_bytes),
        "examples": bad_bytes[:10],
    }
    if negative_controls:
        out["negative_controls"] = {
            name: compare(lines, records, [p["cached"] for p in predict(lines, cfg)])
            for name, cfg in mlx_controls(config).items()
        }
    return out


def check_profile(
    lines: list[dict], records: list[ReplayRecord], profile: EngineProfile, negative_controls: bool
) -> dict:
    out = {"prediction": "sim.cache.simulate", "profile": profile.__dict__}
    out["token_check"] = compare(lines, records, predict_profile(lines, profile))
    if negative_controls:
        out["negative_controls"] = {
            name: compare(lines, records, predict_profile(lines, prof))
            for name, prof in profile_controls(profile).items()
        }
    return out


def default_profile(block_size: int = 16, cache_blocks: int | None = None) -> EngineProfile:
    return replace(SLIPSTREAM, block_size=block_size, capacity_blocks=cache_blocks)


# ---------------------------------------------------------------- timing


def _half(session: str) -> int:
    return hashlib.blake2b(session.encode(), digest_size=1).digest()[0] % 2


def _fit_score(x_fit, y_fit, x_test, y_test) -> dict:
    b, a = np.polyfit(np.asarray(x_fit, float), np.asarray(y_fit, float), 1)
    pred = a + b * np.asarray(x_test, float)
    y = np.asarray(y_test, float)
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "a_s": float(a),
        "b_s_per_token": float(b),
        "r2_heldout": 1 - ss_res / ss_tot if ss_tot > 0 else None,
        "mape_heldout": float(np.mean(np.abs(pred - y) / y)) if (y > 0).all() else None,
    }


def timing_fit(records: list[ReplayRecord]) -> dict:
    if not records:
        return {"available": False}
    warm = records[0].session
    use = [r for r in records if r.session != warm and r.ttft_s is not None]
    fit = [r for r in use if _half(r.session) == 0]
    test = [r for r in use if _half(r.session) == 1]
    if len(fit) < 3 or len(test) < 3:
        return {"available": False, "calls": len(use)}
    return {
        "available": True,
        "provisional": True,
        "warmup_session_excluded": warm,
        "calls_fit": len(fit),
        "calls_heldout": len(test),
        "split": "blake2b(session_id) first byte parity: even fits, odd is held out",
        "prefill": _fit_score(
            [r.prefill for r in fit],
            [r.ttft_s for r in fit],
            [r.prefill for r in test],
            [r.ttft_s for r in test],
        ),
        "baseline_prompt": _fit_score(
            [r.prompt for r in fit],
            [r.ttft_s for r in fit],
            [r.prompt for r in test],
            [r.ttft_s for r in test],
        ),
    }


def per_call(lines: list[dict], records: list[ReplayRecord], predicted: list[int]) -> dict:
    """Compact per-call columns for F8 (no token ids)."""
    return {
        "prompt": [r.prompt for r in records],
        "prefill_engine": [r.prefill for r in records],
        "prefill_predicted": [r.prompt - p for r, p in zip(records, predicted, strict=True)],
        "ttft_s": [None if r.ttft_s is None else round(r.ttft_s, 6) for r in records],
        "heldout": [_half(r.session) for r in records],
        "warmup": [r.session == records[0].session for r in records] if records else [],
    }
