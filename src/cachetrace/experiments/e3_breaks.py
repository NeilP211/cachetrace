"""E3: which scaffold choices break the prefix.

Per trajectory of the exact-input datasets: call records as in E1 (chatml_generic, input only),
breaks within a thread (``breaks.detect``), each classified on the two message lists
(``breaks.classify``), lost tokens summed by cause. Cells are model entries; D2 entries are also
pooled per harness. Causes named in ``merged_into_unknown`` (config) are reported as ``unknown``;
the raw split is kept beside it.

Injection validation (oracle 7): on the append-only trajectories of the injection dataset, each
injection rewrites the inputs with one known cause (``INJECTIONS``); every break it creates is
classified, giving precision and recall per cause (table T4). Trajectories that already break
without an injection are skipped and counted.
"""

from __future__ import annotations

import hashlib
import time
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

from .. import breaks, ledger, reuse, transforms
from ..config import CONFIG_DIR, dataset_config
from ..render import renderer_for
from ..schema import Trajectory
from ..stats import SEED
from ..store import iter_dataset
from ..tokens import TokenStore
from . import e1_census as e1
from . import e2_gap as e2
from . import workcache
from .e4_counterfactual import Prompts

DATASETS = ("sweagent", "exgentic_v2", "lmcache")
NO_SCAFFOLD_POOL = ("sweagent",)
ELISION_PROCESSORS = ["last_n_observations"]

# name, injected cause
INJECTIONS = (
    ("elide", "history_elided"),
    ("window", "history_truncated"),
    ("compact", "compaction"),
    ("clock_start", "system_dynamic"),
    ("clock_end", "system_dynamic"),
    ("reorder_tools", "tools_changed"),
    ("drop_old_reasoning", "reasoning_dropped"),
    ("retry", "retry_or_fork"),
)


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "experiments.toml", "rb") as f:
        return tomllib.load(f)["e3"]


def _apply(name: str, t: Trajectory, s: dict, store: TokenStore, renderer) -> Trajectory:
    if name == "elide":
        return transforms.elide_observations(t, s["keep_last"])
    if name == "window":
        return transforms.truncate_window(t, s["window_tokens"], store, renderer)
    if name == "compact":
        trigger, ratio = s["compaction_trigger_tokens"], s["compaction_summary_ratio"]
        return transforms.compact(t, trigger, ratio, store, renderer)
    if name in ("clock_start", "clock_end"):
        return transforms.dynamic_system(t, name.split("_")[1], s["clock_period_s"])
    if name == "reorder_tools":
        return transforms.reorder_tools(t, 0)
    if name == "drop_old_reasoning":
        return breaks.drop_old_reasoning(t)
    if name == "retry":
        return breaks.insert_retries(t, s["retry_every"])
    raise KeyError(name)


def _records(t: Trajectory, prompts: Prompts) -> list[reuse.CallRecord]:
    ids = prompts.calls(t)
    tok = prompts.store.tokenizer_id
    return reuse.records_from_ids(t, ids, [None] * len(ids), tokenizer_id=tok)


def _detect(t: Trajectory, prompts: Prompts) -> tuple[list[reuse.CallRecord], list, list[bool]]:
    rec = _records(t, prompts)
    task = breaks.same_task(t)
    return rec, breaks.detect(rec, task), task


def score(confusion: dict[str, Counter]) -> dict:
    """Precision and recall per cause over every injected break."""
    out = {}
    for c in breaks.CAUSES:
        injected = sum(confusion.get(c, Counter()).values())
        predicted = sum(row[c] for row in confusion.values())
        correct = confusion.get(c, Counter())[c]
        out[c] = {
            "injected": injected,
            "predicted": predicted,
            "correct": correct,
            "precision": correct / predicted if predicted else None,
            "recall": correct / injected if injected else None,
        }
    return out


def merge_check(per_cause: dict, merged: set[str], target: float) -> list[str]:
    """Injected causes under the recall target that the configuration does not merge."""
    return [
        c
        for c, row in per_cause.items()
        if row["injected"] and row["recall"] < target and c not in merged
    ]


def injection(trajs: Iterable[Trajectory], store: TokenStore, renderer, settings: dict) -> dict:
    prompts = Prompts(store, renderer)
    per = {
        name: {"cause": cause, "trajectories": 0, "breaks": 0, "lost": 0, "classified": Counter()}
        for name, cause in INJECTIONS
    }
    confusion: dict[str, Counter] = defaultdict(Counter)
    n = skipped = 0
    for t in trajs:
        if len(prompts.memo) > 200_000:
            prompts.memo.clear()
        n += 1
        if _detect(t, prompts)[1]:
            skipped += 1
            continue
        for name, cause in INJECTIONS:
            u = _apply(name, t, settings, store, renderer)
            found = _detect(u, prompts)[1]
            row = per[name]
            row["trajectories"] += bool(found)
            for b in found:
                got = breaks.classify(u, b.prev, b.cur, prompts.message).name
                row["breaks"] += 1
                row["lost"] += b.lost
                row["classified"][got] += 1
                confusion[cause][got] += 1
    for row in per.values():
        row["classified"] = dict(sorted(row["classified"].items()))
    return {
        "trajectories": n,
        "skipped_baseline_breaks": skipped,
        "settings": dict(settings),
        "per_injection": per,
        "per_cause": score(confusion),
    }


# ---------------------------------------------------------------- real data


def measure(t: Trajectory, prompts: Prompts) -> dict:
    rec, found, task = _detect(t, prompts)
    lost: Counter = Counter()
    count: Counter = Counter()
    labels: Counter = Counter()
    append_only_unknown = append_only_unknown_lost = 0
    for b in found:
        c = breaks.classify(t, b.prev, b.cur, prompts.message)
        lost[c.name] += b.lost
        count[c.name] += 1
        labels[c.label] += b.lost
        prev = t.calls[b.prev].input
        if c.name == "unknown" and t.calls[b.cur].input[: len(prev)] == prev:
            append_only_unknown += 1
            append_only_unknown_lost += b.lost
    starts = breaks.thread_starts(rec, task)
    return {
        "traj_id": t.traj_id,
        "history_processors": list(t.flags.get("history_processors") or []),
        "calls": len(rec),
        "prompt": sum(r.n_tokens for r in rec),
        "breaks": len(found),
        "lost": sum(b.lost for b in found),
        "lost_by_cause": dict(lost),
        "breaks_by_cause": dict(count),
        "lost_by_label": dict(labels),
        "unknown_message_append_only": append_only_unknown,
        "unknown_message_append_only_lost": append_only_unknown_lost,
        "thread_starts": len(starts),
        "thread_start_lost": sum(max(0, rec[i - 1].n_tokens - rec[i].lcp_prev) for i in starts),
    }


def _sum(rows: list[dict], key: str) -> dict[str, int]:
    out: Counter = Counter()
    for r in rows:
        out.update(r[key])
    return dict(sorted(out.items()))


def summarize(rows: list[dict], merged: set[str]) -> dict:
    lost = sum(r["lost"] for r in rows)
    prompt = sum(r["prompt"] for r in rows)
    raw = {c: 0 for c in breaks.CAUSES} | _sum(rows, "lost_by_cause")
    shown = {c: 0 for c in breaks.CAUSES if c not in merged}
    for c, v in raw.items():
        shown["unknown" if c in merged else c] += v
    return {
        "trajectories": len(rows),
        "calls": sum(r["calls"] for r in rows),
        "prompt_tokens": prompt,
        "breaks": sum(r["breaks"] for r in rows),
        "lost_tokens": lost,
        "lost_share_of_prompt": lost / prompt if prompt else None,
        "lost_by_cause": shown,
        "lost_share_by_cause": {c: (v / lost if lost else None) for c, v in shown.items()},
        "unknown_share": shown["unknown"] / lost if lost else None,
        "lost_by_cause_raw": raw,
        "breaks_by_cause_raw": {c: 0 for c in breaks.CAUSES} | _sum(rows, "breaks_by_cause"),
        "lost_by_label_raw": _sum(rows, "lost_by_label"),
        "unknown_message_append_only": sum(r["unknown_message_append_only"] for r in rows),
        "unknown_message_append_only_lost": sum(
            r["unknown_message_append_only_lost"] for r in rows
        ),
        "thread_starts": sum(r["thread_starts"] for r in rows),
        "thread_start_lost": sum(r["thread_start_lost"] for r in rows),
    }


def is_elision_cell(cell: dict, rows: list[dict]) -> bool:
    return cell["dataset"] == "sweagent" and all(
        r["history_processors"] == ELISION_PROCESSORS for r in rows
    )


# ---------------------------------------------------------------- driver


def _source_hash() -> str:
    src = Path(__file__).parents[1]
    digest = hashlib.sha256()
    for name in ("reuse", "render", "tokens", "schema", "breaks", "transforms"):
        digest.update((src / f"{name}.py").read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def _store(ds: str, split: str, tokenizer: str, verification: Path, echo) -> tuple:
    """Token store and renderer behind the same verification gate as E1, E2 and E4."""
    cfg = dataset_config(ds)
    renderer = renderer_for("chatml_generic", cfg)
    store = TokenStore(tokenizer, max_entries=10_000)
    options = {"dataset": ds, "tokenizer": tokenizer, "tokenizer_sha256": store.sha256}
    options.update(renderer.describe())
    if store.tok.whole_string:
        expected = {**options, "split": split, **e2.coverage(ds, split)}
        bad = e1._verified_mismatches(verification, expected)
        if bad:
            echo(f"{ds} {tokenizer}: {bad} tokenization mismatches, using whole-call encoding")
            store.whole_call = True
    options["whole_call"] = store.whole_call
    return store, renderer, options


def _f(x, spec=".4f") -> str:
    return "n/a" if x is None else format(x, spec)


def _line(cell: dict) -> str:
    s = cell["summary"]
    top = max(
        (c for c in s["lost_by_cause"] if c != "unknown"),
        key=lambda c: s["lost_by_cause"][c],
        default=None,
    )
    shown = top is not None and s["lost_by_cause"][top] > 0
    top_txt = f"{top} {_f(s['lost_share_by_cause'][top])}" if shown else "none"
    return (
        f"  {cell['dataset']} {e2.cell_name(cell)}: n {s['trajectories']} calls {s['calls']} "
        f"breaks {s['breaks']} lost {s['lost_tokens']} ({_f(s['lost_share_of_prompt'])} of prompt)"
        f" | unknown share {_f(s['unknown_share'])} | largest {top_txt}"
        f" | thread starts {s['thread_starts']}"
    )


def _dataset_unit(ds: str, split: str, store, renderer, options: dict, merged: set[str]) -> dict:
    """Every cell of one dataset: entry cells and, where pooled, harness rows."""
    t0 = time.perf_counter()
    prompts = Prompts(store, renderer)
    rows_by_cell: dict[e1.Cell, list[dict]] = defaultdict(list)
    calls = 0
    for t in iter_dataset(ds, split):
        if len(prompts.memo) > 200_000:
            prompts.memo.clear()
        rows_by_cell[e1.Cell.of(t)].append(measure(t, prompts))
        calls += len(t.calls)
    cells = []
    by_scaffold = defaultdict(list)
    for key in sorted(rows_by_cell, key=lambda k: k.entry):
        rows = rows_by_cell[key]
        cell = {**options, "level": "entry", "scaffold": key.scaffold, "entry": key.entry}
        cell["summary"] = summarize(rows, merged)
        cell["elision_entry"] = is_elision_cell(cell, rows)
        cells.append(cell)
        by_scaffold[key.scaffold].append(key)
    if ds not in NO_SCAFFOLD_POOL:
        for scaffold, keys in sorted(by_scaffold.items()):
            if len(keys) < 2:
                continue
            rows = [r for k in keys for r in rows_by_cell[k]]
            cell = {**options, "level": "scaffold", "scaffold": scaffold}
            cell.update(entry="all entries", entries=len(keys), summary=summarize(rows, merged))
            cell["elision_entry"] = False
            cells.append(cell)
    return {
        "cells": cells,
        "calls_split": calls,
        "calls_all": sum(e.calls for e in ledger.load(ds).entries.values()),
        "elapsed_s": time.perf_counter() - t0,
    }


def _injection_unit(ids: str, split: str, store, renderer, options: dict, params: dict) -> dict:
    t0 = time.perf_counter()
    trajs = list(iter_dataset(ids, split))
    calls = sum(len(t.calls) for t in trajs)
    inj = injection(trajs, store, renderer, params)
    inj.update(dataset=ids, renderer_options=options)
    return {
        "injection": inj,
        "calls_split": calls,
        "calls_all": sum(e.calls for e in ledger.load(ids).entries.values()),
        "elapsed_s": time.perf_counter() - t0,
    }


def run(
    split: str,
    datasets: list[str],
    tokenizer: str,
    results_dir: Path,
    echo: Callable[[str], None],
    cfg: dict | None = None,
) -> dict:
    cfg = cfg or load_config()
    merged = set(cfg["merged_into_unknown"])
    unknown_causes = merged - set(breaks.CAUSES[:-1])
    if unknown_causes:
        raise ValueError(f"merged_into_unknown names unknown causes {sorted(unknown_causes)}")
    start = time.perf_counter()
    verification = results_dir / split / "verify_tokens.json"
    cells = []
    revisions = {}
    units = []
    computed = 0
    code = workcache.package_sha256()
    for ds in datasets:
        revisions[ds] = dataset_config(ds).get("revision", "S3 ETag per file in manifest.jsonl")
        store, renderer, options = _store(ds, split, tokenizer, verification, echo)
        identity = [code, options, sorted(merged), workcache.store_sha256(ds)]
        unit, fresh = workcache.load_or_compute(
            workcache.unit_path("e3_breaks", split, identity),
            partial(_dataset_unit, ds, split, store, renderer, options, merged),
        )
        computed += fresh
        units.append(unit)
        cells.extend(unit["cells"])
        del store

    for level in ("entry", "scaffold"):
        for cell in cells:
            if cell["level"] == level:
                echo(_line(cell))

    checks = []
    for cell in cells:
        if cell["elision_entry"]:
            s = cell["summary"]
            lost = s["lost_tokens"]
            share = s["lost_by_cause_raw"]["history_elided"] / lost if lost else None
            ok = share is not None and share >= cfg["elision_check_share"]
            checks.append({"entry": cell["entry"], "history_elided_share": share, "ok": ok})
            echo(
                f"real-data check {cell['entry']}: history_elided share of lost tokens "
                f"{_f(share)} (target {cfg['elision_check_share']:.2f}): {'ok' if ok else 'FAIL'}"
            )
    if not checks:
        echo("real-data check: not run (no last_n_observations entry in these datasets)")

    ids = cfg["injection_dataset"]
    istore, irenderer, ioptions = _store(ids, split, tokenizer, verification, echo)
    identity = [code, ioptions, cfg["injection"], workcache.store_sha256(ids)]
    unit, fresh = workcache.load_or_compute(
        workcache.unit_path("e3_breaks", split, ["injection", *identity]),
        partial(_injection_unit, ids, split, istore, irenderer, ioptions, cfg["injection"]),
    )
    computed += fresh
    units.append(unit)
    inj = unit["injection"]
    del istore
    echo(
        f"injection on {ids}: trajectories {inj['trajectories']} skipped (breaks without an "
        f"injection) {inj['skipped_baseline_breaks']}"
    )
    for name, row in inj["per_injection"].items():
        echo(
            f"  injected {name} ({row['cause']}): breaks {row['breaks']} classified "
            f"{row['classified']}"
        )
    for c, row in inj["per_cause"].items():
        if row["injected"] or row["predicted"]:
            echo(
                f"  {c}: injected {row['injected']} predicted {row['predicted']} precision "
                f"{_f(row['precision'])} recall {_f(row['recall'])}"
                + (" (merged into unknown)" if c in merged else "")
            )
    bad = merge_check(inj["per_cause"], merged, cfg["recall_target"])
    echo(
        f"merge configuration matches recall target {cfg['recall_target']}: "
        + ("yes" if not bad else f"no (not merged: {', '.join(bad)})")
    )
    elapsed = time.perf_counter() - start
    echo(f"cells computed: {computed}")
    echo(f"elapsed_s: {elapsed:.1f} PROVISIONAL")
    est = workcache.est_main_s(units)
    if split == "dev" and est is not None:
        echo(f"est_main_s: {est:.1f} PROVISIONAL (recorded seconds per dataset)")
    return {
        "experiment": "e3_breaks",
        "split": split,
        "source_sha256": _source_hash(),
        "package_sha256": code,
        "seed": SEED,
        "dataset_revisions": revisions,
        "reference": "input_only",
        "scope": "thread",
        "causes": list(breaks.CAUSES),
        "merged_into_unknown": sorted(merged),
        "recall_target": cfg["recall_target"],
        "merge_consistent": not bad,
        "real_data_checks": checks,
        "injection": inj,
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
