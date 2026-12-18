"""E1 input-only census. Keep trajectory totals until the cell bootstrap.

A cell is a dataset, scaffold and model (the leaderboard entry for mini_v2),
measured with one tokenizer. The three scopes share one tokenization per call.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .. import ledger, reuse, reuse_reference
from ..config import cache_root, dataset_config, probe_exclusions
from ..render import ChatMLGeneric, NativeJinja, renderer_for
from ..schema import Trajectory, split_of
from ..stats import MIN_N_FOR_CI, N_BOOT, SEED, reuse_stats
from ..store import iter_dataset
from ..tokens import TokenStore

DATASETS = ("mini_v2", "exgentic_v2", "sweagent", "lmcache", "open_swe_traces")
SCOPES = ("prev", "thread", "best")
MINIMUMS = (0, 1024, 4096)
REFERENCE_N = 20


@dataclass(frozen=True)
class Cell:
    dataset: str
    scaffold: str
    entry: str

    @classmethod
    def of(cls, t: Trajectory) -> Cell:
        return cls(t.dataset, t.scaffold, t.flags.get("entry") or t.model or "unknown")


@dataclass
class Totals:
    calls: int
    prompt: int
    hits: dict[tuple[str, int, int], int]
    # Calls after the first whose input starts with the whole previous input (lcp_prev == n_prev).
    full_prev: int = 0


def check_monotone(counts: Sequence[int]) -> None:
    if any(x < y for x, y in zip(counts, counts[1:], strict=False)):
        raise ValueError(f"cached tokens not monotone in B: {counts}")


def verification_key(tokenizer: str, dataset: str, renderer: str = "chatml_generic") -> str:
    """Run key in ``verify_tokens.json``; renderers other than chatml_generic add their name."""
    key = f"{tokenizer}/{dataset}"
    return key if renderer == "chatml_generic" else f"{key}/{renderer}"


def cell_renderer(cell: dict) -> str:
    return cell.get("renderer", "chatml_generic")


def measure(
    t: Trajectory, renderer: ChatMLGeneric | NativeJinja, store: TokenStore, *, check: bool
) -> Totals:
    """The block-floor identity gives exact counts without building hash arrays."""
    prompts, outputs = reuse.tokenize_calls(t, renderer, store)
    records = reuse.records_from_ids(t, prompts, outputs, tokenizer_id=store.tokenizer_id)
    if check:
        oracle = reuse_reference.records(t, prompts, outputs)
        if [r.metrics() for r in records] != oracle:
            raise ValueError("reference disagreement in call records")
    hits = Counter()
    for i, record in enumerate(records):
        for scope in SCOPES:
            common = getattr(record, f"lcp_{scope}")
            for m in MINIMUMS:
                counts = []
                for b in reuse.BLOCK_SIZES:
                    k = reuse.cached_tokens(common, record.n_tokens, b, m)
                    if check:
                        expected = reuse_reference.cached_tokens(common, len(prompts[i]), b, m)
                        if k != expected:
                            raise ValueError(
                                f"reference disagreement at call {i}, {scope}, {b}, {m}"
                            )
                    counts.append(k)
                    hits[scope, m, b] += k
                check_monotone(counts)
    full_prev = sum(
        1 for a, b in zip(records, records[1:], strict=False) if b.lcp_prev == a.n_tokens
    )
    return Totals(len(records), sum(r.n_tokens for r in records), dict(hits), full_prev)


def summarize(rows: list[Totals]) -> dict:
    prompt = [row.prompt for row in rows]
    grid = {}
    for scope in SCOPES:
        grid[scope] = {}
        for m in MINIMUMS:
            series = []
            for b in reuse.BLOCK_SIZES:
                cached = [row.hits[scope, m, b] for row in rows]
                series.append({"B": b, **reuse_stats(cached, prompt)})
            grid[scope][str(m)] = series
    after_first = sum(max(row.calls - 1, 0) for row in rows)
    full_prev = sum(row.full_prev for row in rows)
    return {
        "trajectories": len(rows),
        "calls": sum(row.calls for row in rows),
        "prompt_tokens": sum(prompt),
        "prev_full_prefix": {
            "calls_after_first": after_first,
            "lcp_prev_eq_n_prev": full_prev,
            "share": full_prev / after_first if after_first else None,
        },
        "ci_reportable": len(rows) >= MIN_N_FOR_CI,
        "grid": grid,
    }


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, allow_nan=False, indent=1) + "\n")
    tmp.replace(path)


def _source_hash() -> str:
    src = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for name in ("reuse", "reuse_reference", "render", "tokens", "schema", "stats"):
        digest.update((src / f"{name}.py").read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def _index(datasets: list[str], split: str):
    """Plan cell completion and sample without retaining any trajectory bodies."""
    forced = probe_exclusions()
    sizes = defaultdict(Counter)
    fingerprints = defaultdict(hashlib.sha256)
    coverage = {}
    keys = []
    for ds in datasets:
        before = len(keys)
        inputs = hashlib.sha256()
        calls = 0
        for t in iter_dataset(ds, split):
            if t.dataset != ds or split_of(t, forced) != split:
                raise ValueError("normalized dataset or split differs from recomputed value")
            cell = Cell.of(t)
            sizes[cell][t.benchmark or "unknown"] += 1
            data = t.dumps().encode()
            fingerprints[cell].update(data)
            inputs.update(data)
            calls += len(t.calls)
            keys.append((ds, t.traj_id))
        if len(keys) == before:
            raise ValueError(f"no {split} trajectories for {ds}, normalize the dataset first")
        coverage[ds] = {
            "trajectories": len(keys) - before,
            "calls_checked": calls,
            "inputs_sha256": inputs.hexdigest(),
        }
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate trajectory id in census")
    sample = set()
    if split == "dev":
        if len(keys) < REFERENCE_N:
            raise ValueError(f"reference check requires {REFERENCE_N} dev trajectories")
        sample = set(random.Random(SEED).sample(keys, REFERENCE_N))
    return sizes, fingerprints, sample, coverage


def _verified_mismatches(path: Path, expected: dict) -> int:
    """Only an explicit zero for these inputs and settings permits chunk-wise encoding."""
    tok, ds = expected["tokenizer"], expected["dataset"]
    doc = json.loads(path.read_text()) if path.exists() else {}
    runs = doc.get("runs") if isinstance(doc, dict) else None
    key = verification_key(tok, ds, expected.get("renderer", "chatml_generic"))
    run = runs.get(key) if isinstance(runs, dict) else None
    if isinstance(run, dict) and all(run.get(k) == v for k, v in expected.items()):
        bad = run.get("mismatches")
        if type(bad) is int and 0 <= bad <= expected["calls_checked"]:
            return bad
    raise ValueError(
        f"missing or stale verification for {key}, run "
        f"make verify-tokens SPLIT={expected['split']} DATASETS={ds} TOKENIZER={tok} "
        f"RENDERER={expected.get('renderer', 'chatml_generic')}"
    )


def run(
    split: str,
    datasets: list[str],
    tokenizers: list[str],
    results_dir: Path,
    echo: Callable[[str], None],
    renderer_name: str = "chatml_generic",
) -> dict:
    start = time.perf_counter()
    sizes, fingerprints, sample, coverage = _index(datasets, split)
    code = _source_hash()
    sample_hash = hashlib.sha256(json.dumps(sorted(sample)).encode()).hexdigest()
    verification = results_dir / split / "verify_tokens.json"
    work = cache_root() / "work" / "e1_census" / split
    cells = []
    computed = 0
    calls_all = 0
    calls_split = 0
    revisions = {}
    for ds in datasets:
        cfg = dataset_config(ds)
        revisions[ds] = cfg.get("revision", "S3 ETag per file in manifest.jsonl")
        calls_all += sum(e.calls for e in ledger.load(ds).entries.values())
        renderer = renderer_for(renderer_name, cfg)
        for tok in tokenizers:
            store = TokenStore(tok, max_entries=10_000)
            options = {
                "dataset": ds,
                "tokenizer": tok,
                "tokenizer_sha256": store.sha256,
                **renderer.describe(),
            }
            if store.tok.whole_string:
                bad = _verified_mismatches(
                    verification, {**options, "split": split, **coverage[ds]}
                )
                if bad:
                    echo(f"{ds} {tok}: {bad} tokenization mismatches, using whole-call encoding")
                    store.whole_call = True
            options["whole_call"] = store.whole_call
            pending = {}
            finished = []
            for key in sizes:
                if key.dataset != ds:
                    continue
                # A change to inputs, code, renderer, tokenizer or sample invalidates the cell.
                identity = [code, fingerprints[key].hexdigest(), options, sample_hash]
                name = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                path = work / f"{name}.json"
                if path.exists():
                    finished.append(json.loads(path.read_text()))
                else:
                    pending[key] = path
            rows = defaultdict(list)
            checked = Counter()
            measured = defaultdict(hashlib.sha256)
            if pending:
                for t in iter_dataset(ds, split):
                    key = Cell.of(t)
                    if key not in pending:
                        continue
                    measured[key].update(t.dumps().encode())
                    check = (ds, t.traj_id) in sample
                    rows[key].append(measure(t, renderer, store, check=check))
                    checked[key] += check
                    if len(rows[key]) == sizes[key].total():
                        if measured[key].digest() != fingerprints[key].digest():
                            raise ValueError(f"normalized store changed during census for {key}")
                        cell = {
                            **options,
                            "source_sha256": code,
                            "scaffold": key.scaffold,
                            "entry": key.entry,
                            "exactness": t.exactness,
                            "benchmarks": sizes[key],
                            "reference_trajectories": checked[key],
                            **summarize(rows.pop(key)),
                        }
                        write_json(pending.pop(key), cell)
                        finished.append(cell)
                        computed += 1
                if pending:
                    raise ValueError("normalized store changed during census")
            calls = sum(c["calls"] for c in finished)
            if tok == tokenizers[0]:
                calls_split += calls
            cells.extend(finished)
            for cell in sorted(finished, key=lambda c: c["entry"]):
                full = cell["prev_full_prefix"]
                share = "n/a" if full["share"] is None else f"{full['share']:.4f}"
                echo(
                    f"  {cell['entry']} {tok}: share of calls with lcp_prev == n_prev "
                    f"{share} ({full['lcp_prev_eq_n_prev']}/{full['calls_after_first']})"
                )
            echo(
                f"{ds} {tok} {renderer.id}: cells {len(finished)} trajectories "
                f"{sum(c['trajectories'] for c in finished)} calls {calls} "
                f"prompt tokens {sum(c['prompt_tokens'] for c in finished)}"
            )
            del store

    for cell in cells:
        for scope in cell["grid"].values():
            for series in scope.values():
                check_monotone([cell["prompt_tokens"] - row["U"] for row in series])
    echo("monotone in B: ok")
    if split == "dev":
        for tok in tokenizers:
            n = sum(c["reference_trajectories"] for c in cells if c["tokenizer"] == tok)
            if n != REFERENCE_N:
                raise ValueError(f"reference check incomplete for {tok}: {n}")
        echo(f"reference agreement: ok ({REFERENCE_N} seeded dev trajectories per tokenizer)")
    elapsed = time.perf_counter() - start
    echo(f"cells computed: {computed}")
    echo(f"elapsed_s: {elapsed:.1f} PROVISIONAL")
    if split == "dev":
        estimate = elapsed * (calls_all - calls_split) / calls_split
        echo(f"est_main_s: {estimate:.1f} PROVISIONAL")
    return {
        "experiment": "e1_census",
        "split": split,
        "source_sha256": code,
        "dataset_revisions": revisions,
        "seed": SEED,
        "n_boot": N_BOOT,
        "min_trajectories_for_ci": MIN_N_FOR_CI,
        "block_sizes": reuse.BLOCK_SIZES,
        "minimums": MINIMUMS,
        "scopes": SCOPES,
        "reference": "input_only",
        "min_prefill": 0,
        "reference_trajectories": len(sample),
        "cells": sorted(cells, key=_cell_order),
    }


def _cell_order(c: dict) -> tuple:
    return (c["dataset"], c["scaffold"], c["entry"], c["tokenizer"], cell_renderer(c))


def merge(old: dict | None, new: dict) -> dict:
    """Replace the cells of the (dataset, tokenizer, renderer) triples just computed and keep the
    rest.

    A kept cell carries the source hash it was computed with, so mixed code versions stay visible.
    """
    if not old or old.get("split") != new["split"]:
        return new
    done = {(c["dataset"], c["tokenizer"], cell_renderer(c)) for c in new["cells"]}
    kept = []
    for c in old.get("cells", []):
        if (c["dataset"], c["tokenizer"], cell_renderer(c)) in done:
            continue
        kept.append({"source_sha256": old.get("source_sha256"), **c})
    out = dict(new)
    out["dataset_revisions"] = {**old.get("dataset_revisions", {}), **new["dataset_revisions"]}
    out["cells"] = sorted(kept + new["cells"], key=_cell_order)
    return out
