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

Timing protocol (``protocol_timing``): the timing subset runs 3 times with the cache off and 3
times with it on; per call the median of the 3 TTFTs counts. The registered fit (H5) is the one on
the cache-on runs, where prefill and prompt tokens differ; the cache-off and pooled fits are
printed next to it and are exploratory. The predicted saving of a held-out call is the slope of the
registered fit times its cached tokens, against median off minus median on.

``build_result`` reads a finished quiet run (``engines/quiet.py``) and is the only code that can
write ``provisional: false``: only for the main split, with a passing gate record for every timed
run, no simulated times, nice 0 and one slipstream commit for the timed runs. The runs that only
count tokens may have another commit if the engine's source is the same, byte for byte.

Timing fit (PROVISIONAL unless run on a quiet machine): the first session is warmup and left
out; sessions are split in two halves by a hash of the session id; ``ttft = a + b * prefill`` is
fitted on one half and scored on the other (R^2 and MAPE), and the same for the baseline
``ttft = a + b * prompt``.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..engines.mlx_oracle import TrieConfig, predict, trie_config_from_summary
from ..engines.replay_format import ReplayRecord, meta_path, read_jsonl, records_from_report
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


def default_profile(
    block_size: int = 16, cache_blocks: int | None = None, pool_blocks: int | None = None
) -> EngineProfile:
    return replace(
        SLIPSTREAM, block_size=block_size, capacity_blocks=cache_blocks, pool_blocks=pool_blocks
    )


def profile_of_run(config: dict) -> EngineProfile:
    """The slipstream profile with the block size, cache limit and pool of a run's config echo."""
    return default_profile(
        int(config.get("block_size", 16)), config.get("cache_blocks"), config.get("kv_blocks")
    )


def check_run(
    engine: str, lines: list[dict], rows: list[dict], summary: dict, negative_controls: bool
) -> tuple[dict, list[int]]:
    """(token check body, predicted cached tokens) of one closed-loop run, cache on or off."""
    records = records_from_report(rows)
    run_config = summary.get("config", {})
    if summary.get("cache") == "off" or run_config.get("evict") == "none":
        predicted = [0] * len(lines)
        body = {"prediction": "cache off", "token_check": compare(lines, records, predicted)}
    elif engine == "mlx":
        config = trie_config_from_summary(summary)
        body = check_mlx(lines, rows, records, config, negative_controls)
        predicted = [p["cached"] for p in predict(lines, config)]
    else:
        prof = profile_of_run(run_config)
        body = check_profile(lines, records, prof, negative_controls)
        predicted = predict_profile(lines, prof)
    return body, predicted


def check_lines(body: dict) -> list[str]:
    """The printed form of a token check."""
    tc = body["token_check"]
    out = [
        f"calls: {tc['calls']}, exact matches: {tc['exact_matches']}, mismatches: "
        f"{tc['mismatches']}"
    ]
    out += [f"  mismatch class {cls}: {n}" for cls, n in tc["mismatch_classes"].items()]
    if tc["excluded_preempted"]:
        out.append(f"excluded (preemptions > 0): {tc['excluded_preempted']}")
    if "entry_bytes_check" in body:
        n = body["entry_bytes_check"]["mismatches"]
        out.append(f"entry bytes (predicted vs mlx-lm nbytes): mismatches {n}")
    for name, c in (body.get("negative_controls") or {}).items():
        out.append(f"negative control {name}: mismatches {c['mismatches']} of {c['calls']}")
    return out


def check_failed(body: dict) -> bool:
    controls = (body.get("negative_controls") or {}).values()
    return body["token_check"]["mismatches"] > 0 or any(c["mismatches"] == 0 for c in controls)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_meta(meta: dict) -> dict:
    """The parts of a trace's meta file that go into a results file (no trajectory ids)."""
    left_out = ("session_trajectories", "cells", "renderer_options", "invalid_lines")
    return {k: v for k, v in meta.items() if k not in left_out}


# ---------------------------------------------------------------- RS2 publish bracket


def check_bracket(lines: list[dict], rows: list[dict], summary: dict) -> dict:
    """RS2: every call's cached tokens against the bracket of ``publish="done"`` and
    ``publish="arrive"``, simulated on the run's own admission and finish times.

    The profile has the run's cache limit and pool size. Calls with preemptions are left out and
    counted.
    """
    if [r["call_id"] for r in rows] != [ln["call_id"] for ln in lines]:
        raise ValueError("report calls are not the trace calls in trace order")
    bad = incomplete_calls(lines, rows)
    if bad:
        raise ValueError(f"{len(bad)} failed or incomplete call(s), first: {bad[0]}")
    base = profile_of_run(summary["config"])
    reqs = []
    for i, (ln, r) in enumerate(zip(lines, rows, strict=True)):
        prompt = ln["prompt_token_ids"]
        reqs.append(
            Request(
                ln["session_id"],
                i,
                r["arrival_s"] + r["queue_s"],
                r["arrival_s"] + r["total_s"],
                len(prompt),
                tuple(prompt + ln["output_token_ids"]),
            )
        )
    trace = fast.Trace.from_requests(reqs, base.block_size)
    sim = fast.FastSim(trace)
    done, arrive = (
        [o.cached_tokens for o in sim.run(replace(base, publish=p))] for p in ("done", "arrive")
    )
    n = inside = below = above = preempted = 0
    exact = {"done": 0, "arrive": 0}
    for r, d, a in zip(rows, done, arrive, strict=True):
        if r["preemptions"] > 0:
            preempted += 1
            continue
        n += 1
        c = r["cached_tokens"]
        exact["done"] += c == d
        exact["arrive"] += c == a
        below += c < min(d, a)
        above += c > max(d, a)
        inside += min(d, a) <= c <= max(d, a)
    prompt = sum(r["prompt_tokens"] for r in rows)
    return {
        "calls": n,
        "inside": inside,
        "share_inside": inside / n if n else None,
        "below": below,
        "above": above,
        "exact_done": exact["done"],
        "exact_arrive": exact["arrive"],
        "bracket_width_zero": sum(d == a for d, a in zip(done, arrive, strict=True)),
        "excluded_preempted": preempted,
        "hit_ratio_engine": sum(r["cached_tokens"] for r in rows) / prompt,
        "hit_ratio_done": sum(done) / prompt,
        "hit_ratio_arrive": sum(arrive) / prompt,
        "simulated": any(bool(r.get("simulated")) for r in rows),
    }


def bracket_line(label: str, blocks: int | None, b: dict) -> str:
    share = "no calls" if b["share_inside"] is None else f"{b['share_inside']:.4f}"
    return (
        f"cache limit {label} ({'pool only' if blocks is None else f'{blocks} blocks'}): inside "
        f"the publish bracket {b['inside']} of {b['calls']} calls ({share}), below {b['below']}, "
        f"above {b['above']}, preempted {b['excluded_preempted']}, hit ratio "
        f"{b['hit_ratio_engine']:.4f} (bracket {b['hit_ratio_done']:.4f} to "
        f"{b['hit_ratio_arrive']:.4f}){' SIMULATED' if b['simulated'] else ''}"
    )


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


def _fits(fit: list[ReplayRecord], test: list[ReplayRecord]) -> dict:
    y_fit, y_test = [r.ttft_s for r in fit], [r.ttft_s for r in test]
    return {
        name: _fit_score([x(r) for r in fit], y_fit, [x(r) for r in test], y_test)
        for name, x in (("prefill", lambda r: r.prefill), ("baseline_prompt", lambda r: r.prompt))
    }


def protocol_timing(lines: list[dict], off: list[list[dict]], on: list[list[dict]]) -> dict:
    """The timing protocol on report rows: ``off`` and ``on`` hold one row list per repetition."""
    warm = lines[0]["session_id"]
    use = [i for i, ln in enumerate(lines) if ln["session_id"] != warm]
    med: dict[str, list[ReplayRecord]] = {}
    spread = {}
    for name, reps in (("cache_off", off), ("cache_on", on)):
        t = np.array([[r["ttft_s"] for r in rows] for rows in reps])
        m = np.median(t, axis=0)
        recs = records_from_report(reps[0])
        med[name] = [replace(recs[i], ttft_s=float(m[i])) for i in range(len(lines))]
        rel = ((t.max(axis=0) - t.min(axis=0)) / m)[use]
        spread[name] = {
            "median": float(np.median(rel)),
            "p90": float(np.quantile(rel, 0.9)),
            "max": float(rel.max()),
        }
    held = [i for i in use if _half(lines[i]["session_id"]) == 1]
    fitted = [i for i in use if _half(lines[i]["session_id"]) == 0]
    a, b = med["cache_off"], med["cache_on"]
    fits = {
        "cache_on": _fits([b[i] for i in fitted], [b[i] for i in held]),
        "cache_off": _fits([a[i] for i in fitted], [a[i] for i in held]),
        "pooled": _fits(
            [m[i] for m in (a, b) for i in fitted], [m[i] for m in (a, b) for i in held]
        ),
    }
    reg = fits["cache_on"]
    hit = [i for i in held if b[i].cached > 0]
    pred = np.array([reg["prefill"]["b_s_per_token"] * b[i].cached for i in hit])
    meas = np.array([a[i].ttft_s - b[i].ttft_s for i in hit])
    r2, base = reg["prefill"]["r2_heldout"], reg["baseline_prompt"]["r2_heldout"]
    return {
        "repetitions": len(on),
        "warmup_session_excluded": warm,
        "calls": len(use),
        "calls_fit": len(fitted),
        "calls_heldout": len(held),
        "split": "blake2b(session_id) first byte parity: even fits, odd is held out",
        "registered_fit": "cache_on",
        "fits": fits,
        "saving": {
            "calls": len(hit),
            "predicted_s": float(pred.sum()),
            "measured_s": float(meas.sum()),
            "ratio_predicted_to_measured": float(pred.sum() / meas.sum()) if hit else None,
            "median_abs_error_s": float(np.median(np.abs(pred - meas))) if hit else None,
        },
        "spread": spread,
        "queue_s_max": max(r.get("queue_s") or 0.0 for rows in (*off, *on) for r in rows),
        "cached_tokens_differ_between_reps": sum(
            len({r["cached_tokens"] for r in rows}) > 1 for rows in zip(*on, strict=True)
        ),
        "h5": {
            "r2_at_least_0.95": r2 >= 0.95,
            "beats_baseline": r2 > base,
            "r2_below_0.8": r2 < 0.8,
        },
        "per_call": {
            "prompt": [r.prompt for r in b],
            "prefill": [r.prefill for r in b],
            "ttft_off_s": [round(r.ttft_s, 6) for r in a],
            "ttft_on_s": [round(r.ttft_s, 6) for r in b],
            "heldout": [_half(ln["session_id"]) for ln in lines],
            "warmup": [ln["session_id"] == warm for ln in lines],
        },
    }


# ---------------------------------------------------------------- the quiet run's result


RECORD_KEYS = ("id", "engine", "trace", "cache", "cache_blocks", "timed", "attempts", "waited_s")
RECORD_KEYS += (
    "started",
    "load_before",
    "load_after",
    "wall_s",
    "cpu_s",
    "nice",
    "gate_ok",
    "simulated",
)


def build_result(
    root: Path, s, split: str, engine_source: Callable[[str], dict] | None = None
) -> dict:
    """The body of ``e7_replay.json`` from a finished run directory (``engines/quiet.py``).
    ``engine_source`` maps a slipstream commit to the ids of its engine source."""
    from ..engines import quiet

    runs, rows, summaries = {}, {}, {}
    lines = {k: list(read_jsonl(quiet.trace_path(root, k))) for k in ("rs1", "timing", "rs2")}
    metas = {k: quiet.read_json(meta_path(quiet.trace_path(root, k))) for k in lines}
    plan = quiet.plan_of(root, s)
    for run in plan:
        folder = root / "runs" / run["id"]
        rec = quiet.read_json(folder / "record.json")
        if rec is None:
            raise ValueError(f"run {run['id']} has no record: the quiet run is not complete")
        rows[run["id"]] = list(read_jsonl(folder / "run.report.jsonl"))
        bad = incomplete_calls(lines[run["trace"]], rows[run["id"]])
        if bad:
            raise ValueError(f"{run['id']}: {len(bad)} failed or incomplete call(s): {bad[0]}")
        runs[run["id"]] = rec
        summaries[run["id"]] = quiet.read_json(folder / "run.summary.json")

    problems = []
    for k, r in runs.items():
        gate = r["gate_ok"] and r["load_before"][0] <= s.max_load
        if r["timed"] and not gate:
            problems.append(f"{k}: did not pass the load gate")
        if r["simulated"] or any(x.get("simulated") for x in rows[k]):
            problems.append(f"{k}: simulated times")
        if r["nice"] != 0:
            problems.append(f"{k}: ran at nice {r['nice']}")
    commit_of = {
        k: str(v.get("git_sha")) for k, v in summaries.items() if k.startswith("slipstream")
    }
    commits = sorted(set(commit_of.values()))
    source = None
    if len({commit_of[k] for k in commit_of if runs[k]["timed"]}) != 1:
        problems.append("slipstream's timed runs have more than one commit")
    if len(commits) != 1:
        source = {c: engine_source(c) for c in commits} if engine_source else None
        if source is None or any(source[c] != source[commits[0]] for c in commits):
            problems.append(f"slipstream commits differ between runs: {commits}")
    power_log = root / "power.log"
    readings = []
    if power_log.exists():
        spans = [(r["started"], r["started"] + r["wall_s"]) for r in runs.values() if r["timed"]]
        readings = quiet.power_window(
            quiet.power_readings(power_log.read_text()),
            min(a for a, _ in spans),
            max(b for _, b in spans),
        )

    engines = {}
    for e in quiet.ENGINES:
        body, predicted = check_run(e, lines["rs1"], rows[f"{e}-rs1"], summaries[f"{e}-rs1"], True)
        reps = range(1, s.reps + 1)
        off, on = ([rows[f"{e}-timing-{c}-{k}"] for k in reps] for c in ("off", "on"))
        timing = protocol_timing(lines["timing"], off, on)
        if timing["cached_tokens_differ_between_reps"]:
            problems.append(f"{e}: cached tokens differ between repetitions")
        sources = {
            x
            for r in runs.values()
            if readings and r["timed"] and r["engine"] == e
            for x in quiet.power_during(readings, r["started"], r["started"] + r["wall_s"])
        }
        timing["power"] = " and ".join(sorted(sources)) or None
        records = records_from_report(rows[f"{e}-rs1"])
        engines[e] = {
            **body,
            "summary": summaries[f"{e}-rs1"],
            "timing": timing,
            "per_call": {
                "prefill_predicted": [
                    r.prompt - p for r, p in zip(records, predicted, strict=True)
                ],
                "prefill_engine": [r.prefill for r in records],
            },
        }
    rs2 = [
        {
            "limit": k,
            "cache_blocks": blocks,
            **check_bracket(
                lines["rs2"], rows[f"slipstream-rs2-{k}"], summaries[f"slipstream-rs2-{k}"]
            ),
        }
        for k, blocks in (
            (k, metas["rs2"]["fleet"]["cache_limits_blocks"][k]) for k in ("none", "0.5W", "0.25W")
        )
    ]
    timed = [r for r in runs.values() if r["timed"]]
    simulated = any("simulated" in p for p in problems)
    return {
        "experiment": "e7_replay",
        "split": split,
        "mode": "quiet" if split == "main" else "rehearsal",
        "provisional": split != "main" or bool(problems),
        "simulated": simulated,
        "valid": not problems,
        "problems": problems,
        "settings": s.__dict__,
        "slipstream_commit": commits[0] if len(commits) == 1 else commits,
        "slipstream_source": source,
        "load": {
            "limit": s.max_load,
            "after_reading_gates": s.after_gates,
            "max_before_timed": max(r["load_before"][0] for r in timed),
            "max_after_timed": max(r["load_after"][0] for r in timed),
        },
        "sets": {
            k: {**trace_meta(m), "sha256": sha256(quiet.trace_path(root, k))}
            for k, m in metas.items()
        },
        "engines": engines,
        "rs2": rs2,
        "power_readings": readings,
        "runs": [
            {**{k: r.get(k) for k in RECORD_KEYS}, "slipstream_commit": commit_of.get(run_id)}
            for run_id, r in runs.items()
        ],
    }


def result_flags(doc: dict) -> list[str]:
    """Why the numbers of an E7 result may not be quoted as measured (empty: they may)."""
    out = []
    if doc.get("simulated") or (doc.get("timing_fit") or {}).get("simulated"):
        out.append("SIMULATED")
    if doc.get("valid") is False:
        out.append("INVALID")
    fit = doc.get("timing_fit") or {}
    if doc.get("provisional", fit.get("provisional", False)):
        out.append("PROVISIONAL")
    return out
