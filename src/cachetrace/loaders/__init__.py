"""Dataset loaders and the normalize driver."""

from __future__ import annotations

import json
from collections.abc import Callable

from .. import ledger as ledger_mod
from ..config import cache_root, dataset_config, probe_exclusions
from ..fetch import load_manifest, load_plan
from ..schema import split_key, split_of, split_of_key
from ..store import PartWriter, iter_part, part_path
from . import exgentic_v2, lmcache_agentic, mini_v2, open_swe_traces, sweagent_traj


class NormalizeError(RuntimeError):
    """A selected source failed a layout requirement; the ledger is not written."""


def normalize_s3_bash_only(
    dataset: str, split: str = "all", echo: Callable[[str], None] = print
) -> ledger_mod.DatasetLedger:
    """Parse every planned file of a mini-swe-agent dataset into the normalized store."""
    cfg = dataset_config(dataset)
    plan = load_plan(dataset)
    root = cache_root()
    manifest = load_manifest()
    forced_dev = probe_exclusions()
    led = ledger_mod.DatasetLedger(dataset)
    led.selection = {
        k: plan.get(k)
        for k in (
            "n_common",
            "n_eligible",
            "excluded_over_cap",
            "over_cap_in_first_n_plus_10",
            "listed_files",
            "planned_bytes",
            "missing",
            "over_cap_in_entry",
        )
    }
    items = {(it["entry"], it["iid"]): it for it in plan["items"]}
    seen_sha: dict[tuple[str, str], str] = {}  # (iid, sha256) -> first entry with that file

    reference: dict[str, str | None] = {}
    if cfg.get("reference_entry"):
        ref_path = part_path(cfg["ids_from"], cfg["reference_entry"])
        if ref_path.exists():
            for _, t in iter_part(ref_path):
                reference[t.task_id] = t.flags.get("config_sha")

    for entry in plan["entries"]:
        e = led.entry(entry)
        hidden = 0
        n_calls_hidden_known = 0
        config_match = 0
        with _writer(dataset, entry, enabled=(split == "all")) as w:
            for iid in plan["selected"]:
                traj_id = f"{entry}/{iid}"
                s = split_of_task(iid, cfg["benchmark"], dataset, traj_id, forced_dev)
                if split != "all" and s != split:
                    continue
                e.listed += 1
                if iid in plan.get("over_cap_in_entry", {}).get(entry, []):
                    e.drop("over_size_cap", traj_id)
                    continue
                it = items.get((entry, iid))
                path = root / it["path"] if it else None
                if it is None or not path.exists():
                    e.drop("not_fetched", traj_id)
                    continue
                e.fetched += 1
                try:
                    d = json.loads(path.read_bytes())
                    parsed = mini_v2.parse(d, entry, dataset)
                except (ValueError, KeyError, TypeError) as exc:
                    e.drop("parse_error", traj_id)
                    echo(f"  parse_error {traj_id}: {exc}")
                    continue
                e.parsed += 1
                t = parsed.traj
                if parsed.prefix_ok:
                    e.passed_prefix_check += 1
                sha = (manifest.get(it["url"]) or {}).get("sha256")
                if sha and (iid, sha) in seen_sha:
                    t.flags["duplicate_of"] = f"{seen_sha[(iid, sha)]}/{iid}"
                    e.drop("duplicate", traj_id)
                    continue
                if sha:
                    seen_sha[(iid, sha)] = entry
                reason = mini_v2.drop_reason(parsed)
                if reason:
                    e.drop(reason, traj_id)
                    continue
                e.kept += 1
                e.calls += len(t.calls)
                if t.flags.get("hidden_calls") is not None:
                    hidden += t.flags["hidden_calls"]
                    n_calls_hidden_known += 1
                if reference and reference.get(iid) == t.flags.get("config_sha"):
                    config_match += 1
                w.write(t, s)
        share = e.passed_prefix_check / e.parsed if e.parsed else 0.0
        line = (
            f"{entry}: listed {e.listed} kept {e.kept} dropped {sum(e.dropped.values())} "
            f"{dict(e.dropped)} calls {e.calls} prefix_check_pass {e.passed_prefix_check}/"
            f"{e.parsed} ({share:.1%}) hidden_calls {hidden} "
            f"listed==kept+dropped {e.balanced()}"
        )
        if reference:
            line += f" config_equal_to_reference {config_match}/{e.kept}"
        echo(line)
    led.check()
    return led


class _NullWriter:
    def write(self, traj, split) -> None:
        pass


class _writer:
    """One part file per entry. A partial split is parsed and counted but not written."""

    def __init__(self, dataset: str, entry: str, enabled: bool) -> None:
        self.w = PartWriter(part_path(dataset, entry)) if enabled else None

    def __enter__(self):
        return self.w if self.w is not None else _NullWriter()

    def __exit__(self, *exc):
        if self.w is not None:
            self.w.__exit__(*exc)
        return False


def split_of_task(
    iid: str | None, benchmark: str | None, dataset: str, traj_id: str, forced_dev
) -> str:
    _, key = split_key(benchmark, iid, dataset, traj_id)
    return split_of_key(key, forced_dev, iid)


def normalize_hf_parquet(
    dataset: str, split: str = "all", echo: Callable[[str], None] = print
) -> ledger_mod.DatasetLedger:
    """Parse the Exgentic parquet files one row at a time into the normalized store.

    One part file per parquet file; one ledger entry per (harness, benchmark, model) cell.
    """
    import pyarrow.parquet as pq

    cfg = dataset_config(dataset)
    plan = load_plan(dataset)
    root = cache_root()
    forced_dev = probe_exclusions()
    led = ledger_mod.DatasetLedger(dataset)
    seen: set[str] = set()
    listed = 0
    failed_spans = 0
    for it in plan["items"]:
        path = root / it["path"]
        part = it["iid"].rsplit(".", 1)[0]
        if not path.exists():
            raise FileNotFoundError(f"{path} not fetched; run `cachetrace fetch {dataset}`")
        pf = pq.ParquetFile(path)
        with _writer(dataset, part, enabled=(split == "all")) as w:
            # One row at a time, single-threaded: the reader still decodes one row group's
            # column chunks at a time, but only one row is ever turned into Python objects.
            # Reading whole 10-row groups peaked at 2.9 GB RSS; this stays near 1.2 GB.
            for batch in pf.iter_batches(
                batch_size=1, columns=exgentic_v2.ROW_COLUMNS, use_threads=False
            ):
                for row in batch.to_pylist():
                    sid = str(row["session_id"])
                    s = split_of_task(None, None, dataset, sid, forced_dev)
                    if split != "all" and s != split:
                        continue
                    listed += 1
                    e = led.entry(exgentic_v2.cell_of(row))
                    e.listed += 1
                    e.fetched += 1
                    if sid in seen:
                        e.drop("duplicate", sid)
                        continue
                    seen.add(sid)
                    try:
                        parsed = exgentic_v2.parse_row(row, dataset)
                    except (ValueError, KeyError, TypeError) as exc:
                        e.drop("parse_error", sid)
                        echo(f"  parse_error {sid}: {exc}")
                        continue
                    e.parsed += 1
                    t = parsed.traj
                    failed_spans += sum(t.flags["failed_spans"].values())
                    reason = exgentic_v2.drop_reason(parsed)
                    if reason:
                        e.drop(reason, sid)
                        continue
                    e.kept += 1
                    e.calls += len(t.calls)
                    w.write(t, s)
    for cell in sorted(led.entries):
        e = led.entries[cell]
        echo(
            f"{cell}: listed {e.listed} kept {e.kept} dropped {sum(e.dropped.values())} "
            f"{dict(e.dropped)} calls {e.calls} listed==kept+dropped {e.balanced()}"
        )
    expected = cfg.get("expected_sessions")
    line = f"sessions listed: {listed} failed chat spans (not calls): {failed_spans}"
    if expected and split == "all":
        diff = (listed - expected) / expected
        line += f" expected {expected} difference {diff:+.2%} within 1% {abs(diff) <= 0.01}"
    echo(line)
    led.selection = {
        "sessions_listed": listed,
        "expected_sessions": expected,
        "files": [it["iid"] for it in plan["items"]],
        "revision": plan.get("revision"),
        "failed_chat_spans": failed_spans,
    }
    led.check()
    return led


def normalize_s3_sweagent(
    dataset: str, split: str = "all", echo: Callable[[str], None] = print
) -> ledger_mod.DatasetLedger:
    """Parse the planned SWE-agent .traj files (D3), one part file per leaderboard entry."""
    from collections import Counter

    cfg = dataset_config(dataset)
    plan = load_plan(dataset)
    root = cache_root()
    forced_dev = probe_exclusions()
    led = ledger_mod.DatasetLedger(dataset)
    led.selection = {
        k: plan.get(k)
        for k in ("listed_files", "over_cap_in_entry", "planned_bytes", "per_file_cap_bytes")
    }
    items = {(it["entry"], it["iid"]): it for it in plan["items"]}
    failed = []
    for entry in plan["entries"]:
        e = led.entry(entry)
        fields: Counter = Counter()
        procs: Counter = Counter()
        autosubmit = hidden = 0
        with _writer(dataset, entry, enabled=(split == "all")) as w:
            for iid in plan["selected_by_entry"][entry]:
                traj_id = f"{entry}/{iid}"
                s = split_of_task(iid, cfg["benchmark"], dataset, traj_id, forced_dev)
                if split != "all" and s != split:
                    continue
                e.listed += 1
                it = items.get((entry, iid))
                path = root / it["path"] if it else None
                if it is None or not path.exists():
                    e.drop("not_fetched", traj_id)
                    continue
                e.fetched += 1
                try:
                    parsed = sweagent_traj.parse(json.loads(path.read_bytes()), entry, iid, dataset)
                except sweagent_traj.NoExactInput as exc:
                    fields["none"] += 1
                    e.drop("parse_error", traj_id)
                    echo(f"  parse_error {traj_id}: {exc}")
                    continue
                except (ValueError, KeyError, TypeError) as exc:
                    e.drop("parse_error", traj_id)
                    echo(f"  parse_error {traj_id}: {exc}")
                    continue
                e.parsed += 1
                t = parsed.traj
                fields[parsed.exact_field] += 1
                for name in t.flags["history_processors"] or ["none"]:
                    procs[name] += 1
                reason = sweagent_traj.drop_reason(parsed)
                if reason:
                    e.drop(reason, traj_id)
                    continue
                e.kept += 1
                e.calls += len(t.calls)
                autosubmit += t.flags["autosubmit_steps"]
                hidden += t.flags["hidden_calls"] or 0
                w.write(t, s)
        size_drops = len(plan.get("over_cap_in_entry", {}).get(entry, []))
        echo(
            f"{entry}: listed {e.listed} kept {e.kept} dropped {sum(e.dropped.values())} "
            f"{dict(e.dropped)} calls {e.calls} exact-input field {dict(fields)} "
            f"history processors {dict(procs)} dropped for size {size_drops} "
            f"autosubmit steps {autosubmit} hidden calls {hidden} "
            f"listed==kept+dropped {e.balanced()}"
        )
        if not (fields.get("messages") or fields.get("query")):
            echo(f"{entry}: no file with messages or query")
            failed.append(entry)
    led.check()
    if failed:
        raise NormalizeError(f"entries without an exact-input field: {failed}")
    return led


def normalize_lmcache(
    dataset: str, split: str = "all", echo: Callable[[str], None] = print
) -> ledger_mod.DatasetLedger:
    """Stream the pinned D5 shards in order, rebuild sessions and store complete ones.

    A session that is last in the last fetched shard may continue in the next (unfetched) shard,
    so it is dropped as ``incomplete_session``. Rows are read 16 at a time.
    """
    from collections import Counter

    import pyarrow.parquet as pq

    plan = load_plan(dataset)
    root = cache_root()
    forced_dev = probe_exclusions()
    led = ledger_mod.DatasetLedger(dataset)

    def rows():
        for it in plan["items"]:
            path = root / it["path"]
            if not path.exists():
                raise FileNotFoundError(f"{path} not fetched; run `cachetrace fetch {dataset}`")
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(
                batch_size=16, columns=lmcache_agentic.ROW_COLUMNS, use_threads=False
            ):
                yield from batch.to_pylist()

    listed = complete = 0
    dropped: Counter = Counter()
    with _writer(dataset, "sessions", enabled=(split == "all")) as w:
        for sid, group, last in lmcache_agentic.iter_sessions(rows()):
            try:
                t = lmcache_agentic.parse_session(sid, group, dataset)
            except (ValueError, KeyError, TypeError) as exc:
                e = led.entry("unparsed")
                e.listed += 1
                e.fetched += 1
                e.drop("parse_error", sid)
                dropped["parse_error"] += 1
                listed += 1
                echo(f"  parse_error {sid}: {exc}")
                continue
            s = split_of_task(t.task_id, t.benchmark, dataset, sid, forced_dev)
            if split != "all" and s != split:
                continue
            listed += 1
            e = led.entry(lmcache_agentic.cell_of(t))
            e.listed += 1
            e.fetched += 1
            e.parsed += 1
            reason = "incomplete_session" if last else ("no_calls" if not t.calls else None)
            if reason:
                e.drop(reason, sid)
                dropped[reason] += 1
                continue
            e.kept += 1
            e.calls += len(t.calls)
            complete += 1
            w.write(t, s)
    for cell in sorted(led.entries):
        e = led.entries[cell]
        echo(
            f"{cell}: listed {e.listed} kept {e.kept} dropped {sum(e.dropped.values())} "
            f"{dict(e.dropped)} calls {e.calls} listed==kept+dropped {e.balanced()}"
        )
    echo(
        f"sessions listed {listed} complete {complete} dropped {sum(dropped.values())} "
        f"{dict(dropped)}"
    )
    led.selection = {
        "files": [it["iid"] for it in plan["items"]],
        "revision": plan.get("revision"),
        "sessions_listed": listed,
        "incomplete_rule": "last session of the last fetched shard",
    }
    led.check()
    return led


def normalize_row_groups(
    dataset: str, split: str = "all", echo: Callable[[str], None] = print
) -> ledger_mod.DatasetLedger:
    """Parse the fetched D4 row groups, one part file per (harness, teacher) entry.

    Prints per entry the kept trajectories, calls, resolved count, elision and truncation
    markers seen, then task-matched pair counts against the reference harness and the
    trajectories per harness for each teacher. Rows are read 8 at a time.
    """
    from collections import Counter, defaultdict

    import pyarrow.parquet as pq

    cfg = dataset_config(dataset)
    plan = load_plan(dataset)
    root = cache_root()
    forced_dev = probe_exclusions()
    benchmark = cfg.get("benchmark", "scale-swe")
    led = ledger_mod.DatasetLedger(dataset)
    by_entry: dict[str, list[dict]] = defaultdict(list)
    for it in plan["items"]:
        by_entry[it["entry"]].append(it)
    tasks: dict[str, Counter] = {}
    for entry, items in by_entry.items():
        harness, teacher = entry.split("/", 1)
        e = led.entry(entry)
        seen: set[str] = set()
        elision: Counter = Counter()
        truncation: Counter = Counter()
        resolved = recon = 0
        tasks[entry] = Counter()
        with _writer(dataset, entry.replace("/", "__"), enabled=(split == "all")) as w:
            for it in items:
                path = root / it["path"]
                if not path.exists():
                    raise FileNotFoundError(f"{path} not fetched; run `cachetrace fetch {dataset}`")
                pf = pq.ParquetFile(path)
                if pf.metadata.num_rows != it["rows"]:
                    raise NormalizeError(
                        f"{it['iid']}: {pf.metadata.num_rows} rows on disk, plan says {it['rows']}"
                    )
                for batch in pf.iter_batches(batch_size=8, use_threads=False):
                    for row in batch.to_pylist():
                        traj_id = f"{entry}/{row.get('trajectory_id')}"
                        iid = row.get("instance_id") or None
                        s = split_of_task(iid, benchmark, dataset, traj_id, forced_dev)
                        if split != "all" and s != split:
                            continue
                        e.listed += 1
                        e.fetched += 1
                        if traj_id in seen:
                            e.drop("duplicate", traj_id)
                            continue
                        seen.add(traj_id)
                        try:
                            t = open_swe_traces.parse_row(row, harness, teacher, dataset, benchmark)
                        except (ValueError, KeyError, TypeError) as exc:
                            e.drop("parse_error", traj_id)
                            echo(f"  parse_error {traj_id}: {exc}")
                            continue
                        e.parsed += 1
                        if not t.calls:
                            e.drop("no_calls", traj_id)
                            continue
                        e.kept += 1
                        e.calls += len(t.calls)
                        recon += t.exactness == "reconstructed"
                        resolved += t.flags.get("resolved") == 1
                        tasks[entry][t.task_id] += 1
                        elision.update(t.flags["elision_markers_seen"])
                        truncation.update(t.flags["truncation_markers_seen"])
                        w.write(t, s)
        if recon != e.kept:
            raise NormalizeError(f"{entry}: {e.kept - recon} trajectories not reconstructed")
        echo(
            f"{entry}: listed {e.listed} kept {e.kept} dropped {sum(e.dropped.values())} "
            f"{dict(e.dropped)} calls {e.calls} tasks {len(tasks[entry])} resolved {resolved} "
            f"exactness reconstructed {recon}/{e.kept} listed==kept+dropped {e.balanced()}"
        )
        echo(
            f"{entry}: elision markers seen: {'yes' if elision else 'no'}"
            + (f" {dict(sorted(elision.items()))}" if elision else "")
            + f" truncation markers {dict(sorted(truncation.items()))}"
        )
    ref = cfg.get("reference_harness", "minisweagent")
    pairs = {}
    teachers = sorted({entry.split("/", 1)[1] for entry in by_entry})
    for teacher in teachers:
        ref_entry = f"{ref}/{teacher}"
        per_harness = {
            entry.split("/", 1)[0]: led.entries[entry].kept
            for entry in by_entry
            if entry.endswith("/" + teacher)
        }
        echo(f"{teacher} trajectories per harness: {dict(sorted(per_harness.items()))}")
        if ref_entry not in tasks:
            continue
        for entry in sorted(by_entry):
            if not entry.endswith("/" + teacher) or entry == ref_entry:
                continue
            common = set(tasks[entry]) & set(tasks[ref_entry])
            pairs[f"{entry} vs {ref_entry}"] = len(common)
            echo(
                f"task-matched vs {ref_entry}: {entry} common tasks {len(common)} "
                f"trajectories {sum(tasks[entry][k] for k in common)} "
                f"/ {sum(tasks[ref_entry][k] for k in common)}"
            )
    led.selection = {
        "revision": plan.get("revision"),
        "seed": plan.get("seed"),
        "row_groups": {e: [it["iid"] for it in v] for e, v in by_entry.items()},
        "rows_listed": plan.get("rows_listed"),
        "task_matched_common_tasks": pairs,
    }
    led.check()
    return led


NORMALIZERS: dict[str, Callable] = {
    "s3_bash_only": normalize_s3_bash_only,
    "hf_parquet": normalize_hf_parquet,
    "s3_sweagent": normalize_s3_sweagent,
    "lmcache_parquet": normalize_lmcache,
    "hf_row_groups": normalize_row_groups,
}

__all__ = [
    "NORMALIZERS",
    "normalize_s3_bash_only",
    "normalize_hf_parquet",
    "normalize_s3_sweagent",
    "normalize_lmcache",
    "normalize_row_groups",
    "NormalizeError",
    "sweagent_traj",
    "lmcache_agentic",
    "split_of",
    "mini_v2",
    "exgentic_v2",
]
