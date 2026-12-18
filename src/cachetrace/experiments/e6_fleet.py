"""E6: cross-trajectory sharing, capacity, eviction and TTL on fleets of concurrent sessions.

One fleet per (cell, concurrency, timing, seed): sessions of one cell interleaved in time
(``sim/fleet.py``). Every fleet is simulated at each block size under each setting of the grid
in ``config/experiments.toml``:

- capacity sweep: capacity in multiples of the fleet's working set W, each eviction policy
  (the unbounded row once, as the ideal every other row is compared with);
- TTL sweep: unbounded capacity, lru, each finite TTL;
- scope: unbounded capacity with ``scope="session"`` (no sharing between trajectories), which
  gives the cross-trajectory share of saved tokens;

each under both ``publish`` settings. The cache rules shared by every row (input-only
reference, nothing recomputed) match the E1 census, so two exact checks hold on every fleet:
the unbounded global row with ``publish="arrive"`` equals each prompt's longest match with any
earlier prompt of the fleet (computed from tokens, not by the simulator), and the unbounded
session row equals the E1 best-scope count. When a fleet holds every trajectory of its cell,
the session row is also compared with ``results/<split>/e1_census.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import tomllib
from collections import defaultdict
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
# Upper end of the search for the largest max_sessions whose estimate fits the budget.
SEARCH_MAX_SESSIONS = 10_000
INF = math.inf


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


def settings(grid: dict) -> list[Setting]:
    """The grid's settings; the unbounded global row is always present (it is the ideal)."""
    policies = list(grid["policies"])
    first = "lru" if "lru" in policies else policies[0]
    out = []
    for pub in grid["publish"]:
        caps = sorted({float(x) for x in grid["capacity_x"]} | {INF})
        for x in caps:
            for pol in policies if math.isfinite(x) else [first]:
                out.append(Setting(x, pol, None, "global", pub))
        for ttl in grid["ttl_s"]:
            if math.isfinite(ttl):
                out.append(Setting(INF, first, float(ttl), "global", pub))
        for scope in grid["scopes"]:
            if scope != "global":
                out.append(Setting(INF, first, None, scope, pub))
    return out


def timings(ds: str, grid: dict, gaps: np.ndarray | None) -> list[tuple[float | None, TimingModel]]:
    if TIMING[ds] == "recorded":
        return [(None, TimingModel("recorded"))]
    if gaps is None or not len(gaps):
        raise ValueError(f"synthetic timing for {ds} needs the {GAPS_FROM} gaps: run it first")
    gaps_t = tuple(float(g) for g in gaps)
    return [(float(g), TimingModel("synthetic", float(g), gaps_t)) for g in grid["gap_scale"]]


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


def run_fleet(sessions, block_size, conc, timing, seed, grid, grid_settings, clock: Clock):
    """Simulate one fleet under every setting; return (fleet info, per-setting totals, checks)."""
    start = time.perf_counter()
    f = build_fleet(
        sessions,
        block_size=block_size,
        concurrency=conc,
        timing=timing,
        seed=seed,
        max_sessions=grid["max_sessions"],
    )
    sim = FastSim(f.trace)
    totals = {}
    for s in grid_settings:
        t0 = time.perf_counter()
        out = sim.run(s.profile(block_size, f.w_tokens, grid))
        clock.sim_s += time.perf_counter() - t0
        clock.sim_requests += len(out)
        totals[s] = {
            "cached": sum(o.cached_tokens for o in out),
            "evicted": sum(o.evicted for o in out),
            "overflow_blocks": sum(o.overflow_blocks for o in out),
            "expired": sum(o.expired for o in out),
            "capacity_blocks": s.profile(block_size, f.w_tokens, grid).capacity_blocks,
        }
    checks = {}
    exact_rules = grid["min_prefill"] == 0 and not grid["cache_output"]
    for s in grid_settings:
        if not (exact_rules and math.isinf(s.capacity_x) and s.ttl_s is None):
            continue
        if s.publish != "arrive":
            continue
        if s.scope == "global":
            checks["global"] = (totals[s]["cached"], expected_global_cached(f, block_size))
        else:
            checks["session"] = (totals[s]["cached"], expected_session_cached(f, block_size))
    clock.fleet_s += time.perf_counter() - start
    clock.fleet_requests += len(f.trace)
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
    grid_settings = settings(grid)
    ideal_of = {s.publish: s for s in grid_settings if s.is_ideal}
    fleets = []
    per = defaultdict(lambda: defaultdict(list))
    checks = {"global": [0, 0], "session": [0, 0], "e1_json": [0, 0]}
    for conc in opts["concurrency"]:
        for gap_scale, timing in timings(ds, grid, gaps):
            for k in range(grid["seeds"]):
                seed = grid["seed_base"] + k
                for b in opts["block_sizes"]:
                    info, totals, chk = run_fleet(
                        sessions, b, conc, timing, seed, grid, grid_settings, clocks[b]
                    )
                    fleets.append({**info, "gap_scale": gap_scale})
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
        r0 = [
            c / p if p else 0.0
            for c, p in zip(ideal["cached"], ideal["prompt_tokens"], strict=True)
        ]
        rel = [x / y if y else None for x, y in zip(r, r0, strict=True)]
        rows.append(
            {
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


def run(
    split: str,
    datasets: list[str],
    opts: dict,
    results_dir: Path,
    echo: Callable[[str], None],
) -> dict:
    """``opts`` holds the grid (config values overridden by the command line)."""
    start = time.perf_counter()
    grid = opts["grid"]
    code = _source_hash()
    tokenizer = grid["tokenizer"]
    sizes, fingerprints, _, coverage = e1._index(datasets, split)
    e1_index = e1_cells(results_dir, split, tokenizer)
    verification = results_dir / split / "verify_tokens.json"
    work = cache_root() / "work" / "e6_fleet" / split
    clocks: dict[int, Clock] = defaultdict(Clock)
    prep_s = 0.0
    prep_calls = 0
    cells = []
    computed = 0
    calibration_sessions = None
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
        cell_opts = {**opts, "cell_options": options}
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
        pending = {k: p for k, p in keyed.items() if not p.exists()}
        if ds == GAPS_FROM and not gaps_path.exists():
            pending = dict(keyed)  # the gap file needs every session's recorded times
        results = {k: json.loads(p.read_text()) for k, p in keyed.items() if k not in pending}
        held = defaultdict(list)
        measured = defaultdict(hashlib.sha256)
        all_gaps = []
        if pending or calibration_sessions is None:
            for t in iter_dataset(ds, split):
                key = e1.Cell.of(t)
                if key not in pending and calibration_sessions is not None:
                    continue
                measured[key].update(t.dumps().encode())
                t0 = time.perf_counter()
                held[key].append(prepare_session(t, renderer, store, hash_sizes))
                prep_s += time.perf_counter() - t0
                prep_calls += len(t.calls)
                if len(held[key]) < sizes[key].total():
                    continue
                if measured[key].digest() != fingerprints[key].digest():
                    raise ValueError(f"normalized store changed during E6 for {key}")
                sessions = held.pop(key)
                if calibration_sessions is None:
                    calibration_sessions = (ds, sessions)
                if ds == GAPS_FROM:
                    all_gaps.append(recorded_gaps(sessions))
                if key in pending:
                    result = run_cell(key, sessions, ds, grid, cell_opts, gaps, e1_index, clocks)
                    e1.write_json(pending.pop(key), result)
                    results[key] = result
                    computed += 1
                    echo(_cell_line(result, opts))
            if pending:
                raise ValueError("normalized store changed during E6")
        if ds == GAPS_FROM and all_gaps:
            g = np.concatenate(all_gaps)
            e1.write_json(gaps_path, {"split": split, "n": int(len(g)), "gaps": g.tolist()})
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
    calib = calibrate(calibration_sessions, opts, echo) if calibration_sessions else None
    estimate = None
    if split == "dev" and calib is not None:
        build_per_call = prep_s / prep_calls if prep_calls else calib["build_s_per_call"]
        estimate = estimate_main(opts, results_dir, build_per_call, calib)
    elapsed = time.perf_counter() - start
    return {
        "experiment": "e6_fleet",
        "split": split,
        "source_sha256": code,
        "dataset_revisions": revisions,
        "grid": {k: _jsonable(v) for k, v in grid.items()},
        "run_options": {
            "concurrency": opts["concurrency"],
            "block_sizes": opts["block_sizes"],
        },
        "service_model": "n_prefill / 5000 + n_out / 50 s; recorded completion stamps only: "
        "arrival = max(previous stamp, stamp - service)",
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
    for r in cell["rows"]:
        if r["capacity_x"] == 1 and r["policy"] == "lru" and r["scope"] == "global":
            if r["R_rel_ideal_range"]:
                lo, hi = r["R_rel_ideal_range"]
                parts.append(f"| B={r['block_size']} {r['publish']} lru at W: {lo:.4f}..{hi:.4f}")
    return " ".join(parts)


# ---------------------------------------------------------------- runtime estimate


def calibrate(prepared, opts: dict, echo: Callable[[str], None]) -> dict:
    """Seconds per request for one fleet through the full grid's settings, per block size."""
    ds, sessions = prepared
    full = opts["full_grid"]
    grid_settings = settings(full)
    conc = 16 if 16 in full["concurrency"] else full["concurrency"][0]
    gaps = np.array([1.0])
    _, timing = timings(ds, full, gaps)[0]
    out = {"dataset": ds, "settings": len(grid_settings), "concurrency": conc}
    per = {}
    for b in full["block_sizes"]:
        clock = Clock()
        run_fleet(sessions, b, conc, timing, full["seed_base"], full, grid_settings, clock)
        per[b] = {
            "fleet_s_per_request": clock.fleet_s / clock.fleet_requests,
            "sim_requests_per_s": clock.sim_requests / clock.sim_s,
            "requests": clock.fleet_requests,
        }
    out["per_block_size"] = {str(b): v for b, v in per.items()}
    out["build_s_per_call"] = None
    return out


def estimate_main(opts: dict, results_dir: Path, build_per_call: float, calib: dict) -> dict:
    """Main-split seconds for the full grid with the configured workers, from dev measurements.

    Main cell sizes are the dev cells of the E1 census scaled by each dataset's main to dev
    call ratio (ledger). Each fleet is charged the calibrated seconds per request at each
    block size; preparation is charged per call.
    """
    full = opts["full_grid"]
    e1_index = e1_cells(results_dir, "dev", full["tokenizer"])
    by_ds = defaultdict(list)
    for (ds, _, _), c in e1_index.items():
        if ds in DATASETS:
            by_ds[ds].append(c)
    per_b = {int(b): v["fleet_s_per_request"] for b, v in calib["per_block_size"].items()}
    missing = [ds for ds in DATASETS if ds not in by_ds]

    def total(max_sessions: int) -> tuple[float, dict]:
        detail = {}
        seconds = 0.0
        for ds, cs in by_ds.items():
            led = ledger.load(ds)
            calls_all = sum(e.calls for e in led.entries.values())
            calls_dev = sum(c["calls"] for c in cs)
            ratio = (calls_all - calls_dev) / calls_dev if calls_dev else 0.0
            n_timing = 1 if TIMING[ds] == "recorded" else len(full["gap_scale"])
            fleets_per_cell = len(full["concurrency"]) * full["seeds"] * n_timing
            requests = 0.0
            for c in cs:
                sessions = min(c["trajectories"] * ratio, max_sessions)
                requests += sessions * c["calls"] / c["trajectories"]
            sim = sum(requests * fleets_per_cell * s for s in per_b.values())
            build = requests * build_per_call
            detail[ds] = {"main_requests_per_fleet_sum": requests, "sim_s": sim, "build_s": build}
            seconds += sim + build
        return seconds / full["workers"], detail

    est, detail = total(full["max_sessions"])
    fit = None
    lo, hi = 1, SEARCH_MAX_SESSIONS
    if total(lo)[0] <= full["budget_s"]:
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if total(mid)[0] <= full["budget_s"]:
                lo = mid
            else:
                hi = mid - 1
        fit = lo
    return {
        "est_main_s": est,
        "workers": full["workers"],
        "budget_s": full["budget_s"],
        "max_sessions": full["max_sessions"],
        "max_sessions_within_budget": fit,
        "build_s_per_call": build_per_call,
        "datasets": detail,
        "datasets_without_dev_cells": missing,
        "assumption": "seconds per request measured on the calibration fleet apply to every "
        "dataset; PROVISIONAL",
    }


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
