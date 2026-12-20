"""E2: the append-only gap. Exact per-call inputs against the append-only reconstruction of the
final transcript, paired per trajectory.

Primary setting (P1): renderer chatml_generic, input-only reference, best earlier call, B = 1,
no minimum, no reserved prefill. Per trajectory and arm: prompt tokens and cached tokens; U is
their difference. Cost is ``C_r = U + r * cached``. Per cell: ``U_exact / U_appendonly``, the
cost ratio at each r, ``R_appendonly - R_exact`` in percentage points and the ratio of total
prompt tokens, all as ratios of sums with paired trajectory-bootstrap intervals (withheld under
30 trajectories), plus the decomposition of ``U_exact - U_appendonly`` (``reconstruct``), whose
identity is asserted on every trajectory. For SWE-agent runs the cell also carries the ratio of
exact prompt tokens to the run's own ``model_stats.tokens_sent`` (a different tokenizer, so a
consistency check, not an equality).
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from .. import ledger, reconstruct, reuse
from ..config import dataset_config, probe_exclusions
from ..render import renderer_for
from ..schema import Trajectory, split_of
from ..stats import MIN_N_FOR_CI, N_BOOT, SEED, cluster_bootstrap, percentile_ci
from ..store import iter_dataset
from ..tokens import TokenStore
from . import e1_census as e1
from . import workcache
from .e4_counterfactual import Prompts

DATASETS = ("sweagent", "exgentic_v2", "lmcache")
R_GRID = (0.0, 0.1, 0.25)
BLOCK = 1
CONTROL_PROCESSORS = ["cache_control"]
CONTROL_TOLERANCE = 0.01
CONTROL_R = 0.1
COMPONENTS = ("side_thread", "prefix_break", "content_delta")
# D3 entries differ in history processing (that is the H1 contrast), so they are never pooled.
NO_SCAFFOLD_POOL = ("sweagent",)


def _uncached(records: list[reuse.CallRecord]) -> tuple[int, int, list[int]]:
    cached = [reuse.cached_tokens(r.lcp_best, r.n_tokens, BLOCK) for r in records]
    prompt = [r.n_tokens for r in records]
    return sum(prompt), sum(cached), [n - k for n, k in zip(prompt, cached, strict=True)]


def measure(t: Trajectory, prompts, tokenizer_id: str) -> dict:
    """One paired row: exact calls against the append-only reconstruction."""
    ids = prompts.calls(t)
    records = reuse.records_from_ids(t, ids, [None] * len(ids), tokenizer_id=tokenizer_id)
    final = reconstruct.final_of(t, [r.thread for r in records])
    recon = reconstruct.append_only_trajectory(t, final)
    rids = prompts.calls(recon)
    rrec = reuse.records_from_ids(recon, rids, [None] * len(rids), tokenizer_id=tokenizer_id)
    p_e, k_e, u_e = _uncached(records)
    p_r, k_r, u_r = _uncached(rrec)
    matches = reconstruct.match_calls(t, recon, final.source_calls)
    parts = reconstruct.decompose(u_e, u_r, matches, reconstruct.breaks(t, matches))
    if sum(parts[c] for c in COMPONENTS) != (p_e - k_e) - (p_r - k_r):
        raise ValueError(f"{t.traj_id}: decomposition identity fails")
    source = set(final.source_calls)
    absent = [i for i, k in enumerate(matches) if k is None]
    sent = t.flags.get("tokens_sent")
    return {
        "traj_id": t.traj_id,
        "final_kind": final.kind,
        "trailing_call": final.trailing,
        "history_processors": list(t.flags.get("history_processors") or []),
        "calls_exact": len(records),
        "calls_recon": len(rrec),
        "prompt_exact": p_e,
        "cached_exact": k_e,
        "prompt_recon": p_r,
        "cached_recon": k_r,
        **parts,
        "absent_other_thread": sum(1 for i in absent if i not in source),
        "absent_no_turn": sum(1 for i in absent if i in source),
        "tokens_sent": sent if type(sent) is int else None,
    }


def _stats(pe, ke, pa, ka):
    """U ratio, cost ratio per r, R difference (pp), total prompt ratio; resamples last."""
    ue, ua = pe - ke, pa - ka
    with np.errstate(divide="ignore", invalid="ignore"):
        out = [ue / ua]
        out += [(ue + r * ke) / (ua + r * ka) for r in R_GRID]
        out += [100 * (ka / pa - ke / pe), pe / pa]
    return np.stack([np.broadcast_to(np.asarray(x, dtype=np.float64), np.shape(pe)) for x in out])


def _num(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no rows")
    cols = [
        np.array([r[k] for r in rows], dtype=np.float64)
        for k in ("prompt_exact", "cached_exact", "prompt_recon", "cached_recon")
    ]
    point = _stats(*(c.sum() for c in cols))
    pe, ke, pa, ka = (int(c.sum()) for c in cols)
    diff = (pe - ke) - (pa - ka)
    tokens = {c: sum(r[c] for r in rows) for c in COMPONENTS}
    out = {
        "trajectories": len(rows),
        "ci_reportable": len(rows) >= MIN_N_FOR_CI,
        "final_kind": sorted({r["final_kind"] for r in rows}),
        "calls_exact": sum(r["calls_exact"] for r in rows),
        "calls_recon": sum(r["calls_recon"] for r in rows),
        "prompt_exact": pe,
        "cached_exact": ke,
        "prompt_recon": pa,
        "cached_recon": ka,
        "U_exact": pe - ke,
        "U_recon": pa - ka,
        "U_ratio": _num(point[0]),
        "cost_ratio": {str(r): _num(point[1 + i]) for i, r in enumerate(R_GRID)},
        "R_exact": ke / pe if pe else None,
        "R_recon": ka / pa if pa else None,
        "R_diff_pp": _num(point[1 + len(R_GRID)]),
        "total_ratio": _num(point[2 + len(R_GRID)]),
        "decomposition": {
            "tokens": tokens,
            "share": {c: (v / diff if diff else None) for c, v in tokens.items()},
        },
        "counts": {
            k: sum(r[k] for r in rows)
            for k in (
                "matched",
                "break_calls",
                "extra_recon",
                "absent_other_thread",
                "absent_no_turn",
            )
        }
        | {"trailing_calls": sum(1 for r in rows if r["trailing_call"])},
        "ci95": None,
    }
    if len(rows) >= MIN_N_FOR_CI:
        ci = [percentile_ci(d) for d in cluster_bootstrap(cols, _stats)]
        out["ci95"] = {
            "U_ratio": ci[0],
            "cost_ratio": {str(r): ci[1 + i] for i, r in enumerate(R_GRID)},
            "R_diff_pp": ci[1 + len(R_GRID)],
            "total_ratio": ci[2 + len(R_GRID)],
        }
    sent = [r for r in rows if r["tokens_sent"] is not None]
    if sent:
        num = [r["prompt_exact"] for r in sent]
        den = [r["tokens_sent"] for r in sent]
        out["tokens_sent"] = {
            "trajectories": len(sent),
            "missing": len(rows) - len(sent),
            "tokens_sent": sum(den),
            "ratio_exact_to_tokens_sent": sum(num) / sum(den) if sum(den) else None,
            "ci95": None,
        }
        if len(sent) >= MIN_N_FOR_CI and sum(den):
            draws = cluster_bootstrap([np.array(num), np.array(den)], np.divide)
            out["tokens_sent"]["ci95"] = percentile_ci(draws)
    return out


def is_control(cell: dict, rows: list[dict]) -> bool:
    return cell["dataset"] == "sweagent" and all(
        r["history_processors"] == CONTROL_PROCESSORS for r in rows
    )


def within_tolerance(summary: dict) -> bool:
    vals = (summary["U_ratio"], summary["cost_ratio"][str(CONTROL_R)])
    return all(v is not None and abs(v - 1) <= CONTROL_TOLERANCE for v in vals)


# ---------------------------------------------------------------- driver


def _source_hash() -> str:
    src = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for name in ("reuse", "render", "tokens", "schema", "stats", "reconstruct"):
        digest.update((src / f"{name}.py").read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def cell_name(cell: dict) -> str:
    """The entry, prefixed by the scaffold where the entry name alone is ambiguous (D2 models)."""
    if cell["level"] == "scaffold":
        return f"{cell['scaffold']} (all entries)"
    entry = cell["entry"]
    if cell["dataset"] == "sweagent" or entry.startswith(cell["scaffold"]):
        return entry
    return f"{cell['scaffold']}/{entry}"


def _line(cell: dict) -> str:
    def f(x, spec=".4f"):
        return "n/a" if x is None else format(x, spec)

    s = cell["summary"]
    share = s["decomposition"]["share"]
    line = (
        f"  {cell['dataset']} {cell_name(cell)} [{','.join(s['final_kind'])}]: "
        f"n {s['trajectories']} U ratio {f(s['U_ratio'])}"
        f" cost ratio r=0.1 {f(s['cost_ratio']['0.1'])} dR {f(s['R_diff_pp'], '+.2f')} pp"
        f" | shares side {f(share['side_thread'], '.3f')} break {f(share['prefix_break'], '.3f')}"
        f" content {f(share['content_delta'], '.3f')}"
    )
    if "tokens_sent" in s:
        line += f" | exact/tokens_sent {f(s['tokens_sent']['ratio_exact_to_tokens_sent'])}"
    return line


def coverage(ds: str, split: str) -> dict:
    """The fields ``verify-tokens`` records for these inputs (as in E1), with the split check."""
    forced = probe_exclusions()
    inputs = hashlib.sha256()
    n = calls = 0
    for t in iter_dataset(ds, split):
        if t.dataset != ds or split_of(t, forced) != split:
            raise ValueError("normalized dataset or split differs from recomputed value")
        inputs.update(t.dumps().encode())
        n += 1
        calls += len(t.calls)
    if not n:
        raise ValueError(f"no {split} trajectories for {ds}, normalize the dataset first")
    return {"trajectories": n, "calls_checked": calls, "inputs_sha256": inputs.hexdigest()}


def _dataset_unit(ds: str, split: str, store, renderer, options: dict) -> dict:
    """Every cell of one dataset: entry cells and, where pooled, harness rows."""
    t0 = time.perf_counter()
    prompts = Prompts(store, renderer)
    rows_by_cell: dict[e1.Cell, list[dict]] = defaultdict(list)
    n = calls = 0
    for t in iter_dataset(ds, split):
        if len(prompts.memo) > 200_000:
            prompts.memo.clear()
        rows_by_cell[e1.Cell.of(t)].append(measure(t, prompts, store.tokenizer_id))
        n += 1
        calls += len(t.calls)
    cells = []
    by_scaffold = defaultdict(list)
    for key in sorted(rows_by_cell, key=lambda k: k.entry):
        rows = rows_by_cell[key]
        cell = {**options, "level": "entry", "scaffold": key.scaffold, "entry": key.entry}
        cell["summary"] = summarize(rows)
        cell["control"] = is_control(cell, rows)
        if cell["control"]:
            cell["within_tolerance"] = within_tolerance(cell["summary"])
        cells.append(cell)
        by_scaffold[key.scaffold].append(key)
    if ds not in NO_SCAFFOLD_POOL:
        for scaffold, keys in sorted(by_scaffold.items()):
            if len(keys) < 2:
                continue
            rows = [r for k in keys for r in rows_by_cell[k]]
            cell = {**options, "level": "scaffold", "scaffold": scaffold}
            cell.update(entry="all entries", entries=len(keys), summary=summarize(rows))
            cell["control"] = False
            cells.append(cell)
    return {
        "cells": cells,
        "trajectories": n,
        "calls_split": calls,
        "calls_all": sum(e.calls for e in ledger.load(ds).entries.values()),
        "elapsed_s": time.perf_counter() - t0,
    }


def run(
    split: str,
    datasets: list[str],
    tokenizer: str,
    results_dir: Path,
    echo: Callable[[str], None],
) -> dict:
    start = time.perf_counter()
    verification = results_dir / split / "verify_tokens.json"
    cells = []
    revisions = {}
    units = []
    computed = 0
    code = workcache.package_sha256()
    for ds in datasets:
        cfg = dataset_config(ds)
        revisions[ds] = cfg.get("revision", "S3 ETag per file in manifest.jsonl")
        renderer = renderer_for("chatml_generic", cfg)
        store = TokenStore(tokenizer, max_entries=10_000)
        options = {"dataset": ds, "tokenizer": tokenizer, "tokenizer_sha256": store.sha256}
        options.update(renderer.describe())
        if store.tok.whole_string:
            expected = {**options, "split": split, **coverage(ds, split)}
            bad = e1._verified_mismatches(verification, expected)
            if bad:
                echo(f"{ds} {tokenizer}: {bad} tokenization mismatches, using whole-call encoding")
                store.whole_call = True
        options["whole_call"] = store.whole_call
        identity = [code, options, workcache.store_sha256(ds)]
        path = workcache.unit_path("e2_gap", split, identity)
        unit, fresh = workcache.load_or_compute(
            path, partial(_dataset_unit, ds, split, store, renderer, options)
        )
        computed += fresh
        units.append(unit)
        cells.extend(unit["cells"])
        del store
    checked = sum(u["trajectories"] for u in units)
    controls = [c for c in cells if c["control"]]

    for cell in cells:
        if cell["level"] == "entry":
            echo(_line(cell))
    for cell in cells:
        if cell["level"] == "scaffold":
            echo(_line(cell))
    echo(f"decomposition identity: ok ({checked} trajectories)")
    verdict = None
    if controls:
        for c in controls:
            s = c["summary"]
            echo(
                f"  control {c['entry']}: U ratio {s['U_ratio']:.4f} cost ratio r=0.1 "
                f"{s['cost_ratio']['0.1']:.4f} within 1%: "
                f"{'yes' if c['within_tolerance'] else 'no'}"
            )
        verdict = all(c["within_tolerance"] for c in controls)
        echo(f"control cells within 1%: {'yes' if verdict else 'no'}")
    else:
        echo("control cells within 1%: not run (no cache_control cells in these datasets)")
    elapsed = time.perf_counter() - start
    echo(f"cells computed: {computed}")
    echo(f"elapsed_s: {elapsed:.1f} PROVISIONAL")
    est = workcache.est_main_s(units)
    if split == "dev" and est is not None:
        echo(f"est_main_s: {est:.1f} PROVISIONAL (recorded seconds per dataset)")
    return {
        "experiment": "e2_gap",
        "split": split,
        "source_sha256": _source_hash(),
        "package_sha256": code,
        "dataset_revisions": revisions,
        "seed": SEED,
        "n_boot": N_BOOT,
        "min_trajectories_for_ci": MIN_N_FOR_CI,
        "block_size": BLOCK,
        "reference": "input_only",
        "scope": "best",
        "min_cacheable": 0,
        "min_prefill": 0,
        "r_grid": R_GRID,
        "control": {
            "history_processors": CONTROL_PROCESSORS,
            "tolerance": CONTROL_TOLERANCE,
            "r": CONTROL_R,
            "within_tolerance": verdict,
        },
        "decomposition_identity_checked": checked,
        "cells": sorted(cells, key=lambda c: (c["dataset"], c["level"], c["entry"])),
    }


def merge(old: dict | None, new: dict) -> dict:
    """Replace the cells of the datasets just computed and keep the others."""
    if not old or old.get("split") != new["split"]:
        return new
    done = {c["dataset"] for c in new["cells"]}
    kept = [
        {"source_sha256": old.get("source_sha256"), **c}
        for c in old.get("cells", [])
        if c["dataset"] not in done
    ]
    out = dict(new)
    out["dataset_revisions"] = {**old.get("dataset_revisions", {}), **new["dataset_revisions"]}
    out["cells"] = sorted(kept + new["cells"], key=lambda c: (c["dataset"], c["level"], c["entry"]))
    controls = [c for c in out["cells"] if c.get("control")]
    out["control"] = {
        **new["control"],
        "within_tolerance": all(c["within_tolerance"] for c in controls) if controls else None,
    }
    return out


write_json = e1.write_json
