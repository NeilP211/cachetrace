"""E4: counterfactual context management on fixed trajectories.

Every trajectory is measured under the identity and under each transform setting of section 7.2:
total prompt tokens and cached tokens (input only, best earlier call, m = 0) at every block size.
Cost is ``C_r = U + r * cached``. ``r*`` is the cached-price ratio at which a setting costs the
same as the identity: ``(U_t - U_0) / (K_0 - K_t)`` (the setting is cheaper for ``r > r*``).

Cells are one model entry (as in E1) and, pooled over the entries of one dataset and scaffold,
one harness. Statistics are ratios of sums over trajectories; intervals resample trajectories
(each holds both the setting and the identity, so the contrast is paired) and are withheld for
fewer than 30 trajectories.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .. import ledger, reuse, transforms
from ..config import cache_root, dataset_config
from ..render import ChatMLGeneric, renderer_for
from ..schema import Call, Trajectory
from ..stats import MIN_N_FOR_CI, N_BOOT, SEED, cluster_bootstrap, percentile_ci, reuse_stats
from ..store import iter_dataset
from ..tokens import TokenStore
from . import e1_census as e1

DATASETS = ("mini_v2", "open_swe_traces")
KINDS = ("elide", "window", "compact", "dynamic", "reorder")
R_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)
BLOCKS = reuse.BLOCK_SIZES
PRIMARY_B = 1
KEEP_LAST = (1, 5, 20)
BATCH = (1, 5, 20)
WINDOWS = (16_384, 32_768, 65_536)
TRIGGERS = (32_768, 65_536)
RATIOS = (0.05, 0.2)
POSITIONS = ("start", "end", "last_user")
# Datasets without call times read the dynamic_system clock as idx * gap, with the gap set to the
# median interval between consecutive calls of this dataset and split (decided on dev, frozen).
SYNTHETIC_CLOCK = ("open_swe_traces",)
CLOCK_FROM = ("mini_v2", "dev")


def settings(kinds: list[str] | tuple[str, ...] = KINDS) -> list[dict]:
    out = [{"name": "identity", "kind": "identity"}]
    if "elide" in kinds:
        out += [
            {"name": f"elide_k{k}_b{b}", "kind": "elide", "keep_last": k, "batch": b}
            for k in KEEP_LAST
            for b in BATCH
        ]
    if "window" in kinds:
        out += [{"name": f"window_{w}", "kind": "window", "max_tokens": w} for w in WINDOWS]
    if "compact" in kinds:
        out += [
            {"name": f"compact_{t}_{r}", "kind": "compact", "trigger_tokens": t, "ratio": r}
            for t in TRIGGERS
            for r in RATIOS
        ]
    if "dynamic" in kinds:
        out += [{"name": f"dynamic_{p}", "kind": "dynamic", "where": p} for p in POSITIONS]
    if "reorder" in kinds:
        out += [{"name": "reorder_tools", "kind": "reorder", "seed": 0}]
    return out


def skip_reason(setting: dict, renderer: ChatMLGeneric) -> str | None:
    if setting["kind"] == "reorder" and not renderer.include_tools:
        return "tool definitions are not rendered for this dataset"
    return None


def median_call_interval(dataset: str, split: str) -> float:
    """Median time between consecutive calls of a trajectory, on the clock dynamic_system reads
    (start time, else end time); trajectories with a call lacking both are left out."""
    gaps: list[float] = []
    for t in iter_dataset(dataset, split):
        times = [c.t_start if c.t_start is not None else c.t_end for c in t.calls]
        if all(x is not None for x in times):
            gaps += [b - a for a, b in zip(times, times[1:], strict=False)]
    if not gaps:
        raise ValueError(f"{dataset} {split}: no consecutive calls with times")
    return float(np.median(gaps))


def apply(
    setting: dict,
    t: Trajectory,
    store: TokenStore,
    renderer: ChatMLGeneric,
    synthetic_gap_s: float | None = None,
) -> Trajectory:
    kind = setting["kind"]
    if kind == "identity":
        return t
    if kind == "elide":
        return transforms.elide_observations(t, setting["keep_last"], setting["batch"])
    if kind == "window":
        return transforms.truncate_window(t, setting["max_tokens"], store, renderer)
    if kind == "compact":
        return transforms.compact(t, setting["trigger_tokens"], setting["ratio"], store, renderer)
    if kind == "dynamic":
        return transforms.dynamic_system(t, setting["where"], synthetic_gap_s=synthetic_gap_s)
    if kind == "reorder":
        return transforms.reorder_tools(t, setting["seed"])
    raise ValueError(f"unknown transform kind {kind!r}")


class Prompts:
    """Call token vectors built from per-message token vectors (chunk-wise tokenization).

    Equal to ``TokenStore.call_ids`` of the rendered call when the store is chunk-wise; with
    the whole-call fallback the store is used directly.
    """

    def __init__(self, store: TokenStore, renderer: ChatMLGeneric) -> None:
        self.store, self.renderer = store, renderer
        self.memo: dict[str, np.ndarray] = {}
        # The generation prompt alone: a call with no input messages.
        self.gen = store.call_ids(renderer.chunks(None, Call(0, [])))

    def message(self, m) -> np.ndarray:
        arr = self.memo.get(m.sha)
        if arr is None:
            chunks = self.renderer.message_chunks(m)
            arr = self.memo[m.sha] = self.store.chunkwise_ids(list(chunks))
        return arr

    def calls(self, t: Trajectory) -> list[np.ndarray]:
        if self.store.whole_call:
            return [self.store.call_ids(self.renderer.chunks(t, c)) for c in t.calls]
        return [
            np.concatenate([self.message(t.msgs[i]) for i in c.input] + [self.gen]) for c in t.calls
        ]


def measure(t: Trajectory, prompts: Prompts, tokenizer_id: str) -> list[int]:
    """[calls, prompt tokens, cached tokens at each block size] (input only, best scope, m=0)."""
    ids = prompts.calls(t)
    records = reuse.records_from_ids(t, ids, [None] * len(ids), tokenizer_id=tokenizer_id)
    hits = [sum(reuse.cached_tokens(r.lcp_best, r.n_tokens, b) for r in records) for b in BLOCKS]
    return [len(records), sum(r.n_tokens for r in records), *hits]


def measure_all(
    t: Trajectory,
    grid: list[dict],
    store: TokenStore,
    renderer: ChatMLGeneric,
    synthetic_gap_s: float | None = None,
) -> dict[str, list[int]]:
    prompts = Prompts(store, renderer)
    out = {}
    for s in grid:
        if skip_reason(s, renderer) is None:
            changed = apply(s, t, store, renderer, synthetic_gap_s)
            out[s["name"]] = measure(changed, prompts, store.tokenizer_id)
    return out


# ---------------------------------------------------------------- summaries


def _r_star(du, dk) -> float | None:
    return float(du / dk) if dk > 0 else None


def contrast(rows: list[dict], name: str) -> dict:
    """A setting against the identity over the same trajectories, at the primary block size."""
    j = 2 + BLOCKS.index(PRIMARY_B)
    t_t = np.array([r[name][1] for r in rows], dtype=np.float64)
    k_t = np.array([r[name][j] for r in rows], dtype=np.float64)
    t_0 = np.array([r["identity"][1] for r in rows], dtype=np.float64)
    k_0 = np.array([r["identity"][j] for r in rows], dtype=np.float64)
    u_t, u_0 = t_t - k_t, t_0 - k_0

    def stats(tt, kt, t0, k0):
        ut, u0 = tt - kt, t0 - k0
        with np.errstate(divide="ignore", invalid="ignore"):
            out = [tt / t0 - 1, ut / u0 - 1]
            out += [(ut + r * kt) / (u0 + r * k0) for r in R_GRID]
            out.append(np.where(k0 - kt > 0, (ut - u0) / (k0 - kt), np.nan))
        return np.stack(
            [np.broadcast_to(np.asarray(x, dtype=np.float64), np.shape(tt)) for x in out]
        )

    point = stats(t_t.sum(), k_t.sum(), t_0.sum(), k_0.sum())
    result = {
        "rel_change_total": float(point[0]),
        "rel_change_U": float(point[1]) if u_0.sum() else None,
        "cost_ratio": {
            str(r): (float(point[2 + i]) if u_0.sum() + r * k_0.sum() else None)
            for i, r in enumerate(R_GRID)
        },
        "r_star": _r_star(u_t.sum() - u_0.sum(), k_0.sum() - k_t.sum()),
        "ci95": None,
    }
    if len(rows) >= MIN_N_FOR_CI:
        draws = cluster_bootstrap([t_t, k_t, t_0, k_0], stats)
        ci = [percentile_ci(d) for d in draws]
        result["ci95"] = {
            "rel_change_total": ci[0],
            "rel_change_U": ci[1],
            "cost_ratio": {str(r): ci[2 + i] for i, r in enumerate(R_GRID)},
            "r_star": ci[-1] if result["r_star"] is not None else None,
        }
    return result


def summarize(rows: list[dict], grid: list[dict], skipped: dict[str, str]) -> dict:
    out = {}
    for s in grid:
        name = s["name"]
        if name in skipped:
            out[name] = {"skipped": skipped[name]}
            continue
        calls = sum(r[name][0] for r in rows)
        prompt = [r[name][1] for r in rows]
        blocks = []
        for j, b in enumerate(BLOCKS):
            blocks.append({"B": b, **reuse_stats([r[name][2 + j] for r in rows], prompt)})
        entry = {"calls": calls, "prompt_tokens": sum(prompt), "blocks": blocks}
        if name != "identity":
            entry["vs_identity"] = contrast(rows, name)
        out[name] = entry
    return out


def check_identity(cells: list[dict], e1_doc: dict | None, tokenizer: str) -> None:
    """Identity totals must equal the E1 census exactly (best scope, m = 0, every B)."""
    if not e1_doc:
        raise ValueError("no E1 census results, run `cachetrace census` for these datasets first")
    index = {
        (c["dataset"], c["scaffold"], c["entry"], c["tokenizer"]): c
        for c in e1_doc["cells"]
        if e1.cell_renderer(c) == "chatml_generic"
    }
    for cell in cells:
        if cell["level"] != "entry":
            continue
        ref = index.get((cell["dataset"], cell["scaffold"], cell["entry"], tokenizer))
        if ref is None:
            raise ValueError(f"E1 has no cell for {cell['dataset']}/{cell['entry']} {tokenizer}")
        ident = cell["settings"]["identity"]
        got = (cell["trajectories"], ident["calls"], ident["prompt_tokens"])
        want = (ref["trajectories"], ref["calls"], ref["prompt_tokens"])
        if got != want:
            raise ValueError(f"identity differs from E1 for {cell['entry']}: {got} vs {want}")
        for mine, theirs in zip(ident["blocks"], ref["grid"]["best"]["0"], strict=True):
            if (mine["B"], mine["U"], mine["R"]) != (theirs["B"], theirs["U"], theirs["R"]):
                raise ValueError(f"identity differs from E1 for {cell['entry']} at B={mine['B']}")


# ---------------------------------------------------------------- driver


def _source_hash() -> str:
    src = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for name in ("reuse", "render", "tokens", "schema", "stats", "transforms"):
        digest.update((src / f"{name}.py").read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def run(
    split: str,
    datasets: list[str],
    tokenizer: str,
    kinds: list[str],
    results_dir: Path,
    echo: Callable[[str], None],
) -> dict:
    start = time.perf_counter()
    grid = settings(kinds)
    sizes, fingerprints, _, coverage = e1._index(datasets, split)
    code = _source_hash()
    work = cache_root() / "work" / "e4_counterfactual" / split
    verification = results_dir / split / "verify_tokens.json"
    e1_path = results_dir / split / "e1_census.json"
    e1_doc = json.loads(e1_path.read_text()) if e1_path.exists() else None
    cells = []
    computed = 0
    calls_all = calls_split = 0
    revisions = {}
    for ds in datasets:
        cfg = dataset_config(ds)
        revisions[ds] = cfg.get("revision", "S3 ETag per file in manifest.jsonl")
        calls_all += sum(e.calls for e in ledger.load(ds).entries.values())
        renderer = renderer_for("chatml_generic", cfg)
        store = TokenStore(tokenizer, max_entries=10_000)
        options = {"dataset": ds, "tokenizer": tokenizer, "tokenizer_sha256": store.sha256}
        options.update(renderer.describe())
        if store.tok.whole_string:
            bad = e1._verified_mismatches(verification, {**options, "split": split, **coverage[ds]})
            if bad:
                echo(f"{ds} {tokenizer}: {bad} tokenization mismatches, using whole-call encoding")
                store.whole_call = True
        options["whole_call"] = store.whole_call
        if ds in SYNTHETIC_CLOCK and any(s["kind"] == "dynamic" for s in grid):
            options["synthetic_gap_s"] = median_call_interval(*CLOCK_FROM)
            options["synthetic_clock_from"] = " ".join(CLOCK_FROM)
            echo(
                f"{ds}: no call times, dynamic_system clock is idx * "
                f"{options['synthetic_gap_s']:.4f} s (median call interval of "
                f"{options['synthetic_clock_from']})"
            )
        gap = options.get("synthetic_gap_s")
        skipped = {s["name"]: r for s in grid if (r := skip_reason(s, renderer))}
        pending = {}
        rows_by_cell: dict[e1.Cell, list[dict]] = {}
        for key in sizes:
            if key.dataset != ds:
                continue
            identity = [code, fingerprints[key].hexdigest(), options, grid]
            name = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            path = work / f"{name}.json"
            if path.exists():
                rows_by_cell[key] = json.loads(path.read_text())["rows"]
            else:
                pending[key] = path
        if pending:
            rows = defaultdict(list)
            measured = defaultdict(hashlib.sha256)
            for t in iter_dataset(ds, split):
                key = e1.Cell.of(t)
                if key not in pending:
                    continue
                measured[key].update(t.dumps().encode())
                measured_rows = measure_all(t, grid, store, renderer, gap)
                rows[key].append({"traj_id": t.traj_id, **measured_rows})
                if len(rows[key]) == sizes[key].total():
                    if measured[key].digest() != fingerprints[key].digest():
                        raise ValueError(f"normalized store changed during E4 for {key}")
                    e1.write_json(pending.pop(key), {"cell": key.__dict__, "rows": rows[key]})
                    rows_by_cell[key] = rows.pop(key)
                    computed += 1
            if pending:
                raise ValueError("normalized store changed during E4")
        by_scaffold = defaultdict(list)
        for key in sorted(rows_by_cell, key=lambda k: k.entry):
            rows = rows_by_cell[key]
            calls_split += sum(r["identity"][0] for r in rows)
            by_scaffold[key.scaffold] += rows
            cells.append(
                {
                    **options,
                    "level": "entry",
                    "scaffold": key.scaffold,
                    "entry": key.entry,
                    "trajectories": len(rows),
                    "ci_reportable": len(rows) >= MIN_N_FOR_CI,
                    "settings": summarize(rows, grid, skipped),
                }
            )
        for scaffold, rows in sorted(by_scaffold.items()):
            cells.append(
                {
                    **options,
                    "level": "scaffold",
                    "scaffold": scaffold,
                    "entry": "all entries",
                    "trajectories": len(rows),
                    "ci_reportable": len(rows) >= MIN_N_FOR_CI,
                    "settings": summarize(rows, grid, skipped),
                }
            )
        del store

    for cell in cells:
        k5 = cell["settings"].get("elide_k5_b1", {}).get("vs_identity")
        line = f"  {cell['dataset']} {cell['entry']}: trajectories {cell['trajectories']}"
        ident = cell["settings"]["identity"]
        line += f" identity prompt {ident['prompt_tokens']} U {ident['blocks'][0]['U']}"
        if k5:
            line += (
                f" | elide_k5_b1 total {k5['rel_change_total']:+.3f}"
                f" U {k5['rel_change_U']:+.3f} r* {k5['r_star']}"
            )
        echo(line)
    check_identity(cells, e1_doc, tokenizer)
    echo("identity reproduces E1: ok")
    elapsed = time.perf_counter() - start
    echo(f"cells computed: {computed}")
    echo(f"elapsed_s: {elapsed:.1f} PROVISIONAL")
    if split == "dev" and calls_split:
        echo(f"est_main_s: {elapsed * (calls_all - calls_split) / calls_split:.1f} PROVISIONAL")
    check_path = results_dir / split / "transform_check.json"
    check = json.loads(check_path.read_text()) if check_path.exists() else None
    return {
        "experiment": "e4_counterfactual",
        "split": split,
        "source_sha256": code,
        "dataset_revisions": revisions,
        "seed": SEED,
        "n_boot": N_BOOT,
        "min_trajectories_for_ci": MIN_N_FOR_CI,
        "block_sizes": BLOCKS,
        "primary_block_size": PRIMARY_B,
        "r_grid": R_GRID,
        "reference": "input_only",
        "scope": "best",
        "min_cacheable": 0,
        "settings": grid,
        "transform_validated": None if check is None else check["transform_validated"],
        "transform_check": None
        if check is None
        else {k: check[k] for k in ("entry", "calls", "message_exact", "share", "commit")},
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
    return out


write_json = e1.write_json
