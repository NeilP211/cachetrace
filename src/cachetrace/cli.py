"""`cachetrace` command line."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import typer

from . import fetch as fetch_mod
from . import ledger as ledger_mod
from .config import RESULTS_DIR, cache_root, dataset_config, probe_exclusions
from .loaders import NORMALIZERS
from .schema import split_key, split_of, split_of_key
from .store import datasets_on_disk, iter_part, norm_dir

app = typer.Typer(add_completion=False, no_args_is_help=True)

SPLITS = ("dev", "main", "all")


class FreezeError(RuntimeError):
    pass


def freeze_guard(split: str, results_dir: Path | None = None) -> None:
    """Refuse main-split analysis until results/FREEZE exists.

    Every analysis command calls this first. "all" includes main, so it is refused too.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "dev":
        return
    freeze = (results_dir or RESULTS_DIR) / "FREEZE"
    if not freeze.exists():
        raise FreezeError(
            f"--split {split} is refused: {freeze} does not exist (the main split is analysed "
            "only after the pre-registered freeze)"
        )


@app.command()
def fetch(
    dataset: str,
    plan: bool = typer.Option(False, "--plan", help="List and plan only; download nothing."),
) -> None:
    """Plan from public listings, then download missing files under the byte caps."""
    cfg = dataset_config(dataset)
    p = fetch_mod.plan_dataset(dataset)
    fetch_mod.save_plan(p)
    if "n_common" in p:
        typer.echo(f"common ids in all {len(p['entries'])} entries: {p['n_common']}")
        typer.echo(
            f"eligible ids (every file <= {p['per_file_cap_bytes']} bytes): {p['n_eligible']}"
        )
        typer.echo(
            f"ids excluded by the per-file size rule: {len(p['excluded_over_cap'])} "
            f"{p['excluded_over_cap']}"
        )
        typer.echo(
            f"excluded among the first {cfg['n_select'] + 10} candidates: "
            f"{p['over_cap_in_first_n_plus_10']}"
        )
    typer.echo(f"selected ids: {len(p['selected'])}")
    for e, ids in p["missing"].items():
        typer.echo(f"  {e}: {len(ids)} selected ids not listed")
    for e, ids in p["over_cap_in_entry"].items():
        typer.echo(f"  {e}: {len(ids)} selected ids over the per-file cap")
    typer.echo(f"planned files: {len(p['items'])}")
    typer.echo(f"planned bytes: {p['planned_bytes']} (dataset cap {cfg['cap_bytes']})")
    if plan:
        typer.echo("downloaded: 0 (plan only)")
        return
    r = fetch_mod.download(p)
    typer.echo(f"files: {r['files']} already current: {r['already_current']}")
    typer.echo(f"downloaded: {r['downloaded']} ({r['downloaded_bytes']} bytes)")


@app.command()
def normalize(
    dataset: str,
    split: str = typer.Option("all", "--split", help="dev, main or all"),
) -> None:
    """Parse fetched files into the normalized store and write the ledger."""
    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    cfg = dataset_config(dataset)
    led = NORMALIZERS[cfg["kind"]](dataset, split=split, echo=typer.echo)
    tot_listed = sum(e.listed for e in led.entries.values())
    tot_kept = sum(e.kept for e in led.entries.values())
    tot_drop = sum(sum(e.dropped.values()) for e in led.entries.values())
    typer.echo(
        f"total: listed {tot_listed} kept {tot_kept} dropped {tot_drop} "
        f"listed==kept+dropped {tot_listed == tot_kept + tot_drop}"
    )
    if split == "all":
        p = ledger_mod.save(led)
        typer.echo(f"ledger written: {p}")
    else:
        typer.echo("partial split: store and ledger not written")


@app.command()
def ledger() -> None:
    """Print the denominator ledger of every normalized dataset."""
    leds = ledger_mod.load_all()
    if not leds:
        typer.echo("no ledgers yet")
        raise typer.Exit(1)
    for led in leds:
        typer.echo(f"== {led.dataset}")
        sel = led.selection or {}
        if sel.get("n_common") is not None:
            typer.echo(
                f"selection: common {sel['n_common']} eligible {sel['n_eligible']} "
                f"over_size_cap {len(sel.get('excluded_over_cap') or [])}"
            )
        for line in ledger_mod.format_table(led):
            typer.echo(line)
        led.check()


@app.command("split-check")
def split_check() -> None:
    """Check that no task is in both splits and report the dev share per key kind."""
    forced = probe_exclusions()
    task_splits: dict[str, set[str]] = defaultdict(set)
    key_kind: dict[str, str] = {}
    kinds: dict[tuple[str, str | None], Counter] = defaultdict(Counter)
    mismatched = 0
    n = 0
    for ds in datasets_on_disk():
        for p in sorted(norm_dir(ds).glob("*.jsonl.zst")):
            for stored, t in iter_part(p):
                n += 1
                if split_of(t, forced) != stored:
                    mismatched += 1
                kind, key = split_key(t.benchmark, t.task_id, t.dataset, t.traj_id)
                kinds[(ds, t.benchmark)][kind] += 1
                task_splits[key].add(stored)
                key_kind[key] = kind
    both = sum(1 for s in task_splits.values() if len(s) > 1)
    typer.echo(f"trajectories: {n} stored split differs from recomputed: {mismatched}")
    for (ds, bench), c in sorted(kinds.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        typer.echo(f"  {ds} benchmark={bench}: split key {dict(c)}")
    for kind in ("task", "trajectory"):
        keys = [k for k, kd in key_kind.items() if kd == kind]
        if not keys:
            continue
        dev = sum(1 for k in keys if task_splits[k] == {"dev"})
        hash_dev = sum(1 for k in keys if split_of_key(k) == "dev")
        line = f"{kind} keys: {len(keys)} dev: {dev} ({dev / len(keys):.1%})"
        if kind == "task":
            forced_present = sum(1 for k in keys if k.split(":", 1)[-1] in forced)
            line += f" forced into dev by probe exclusions: {forced_present}"
        typer.echo(line)
        typer.echo(
            f"  dev by the hash rule alone: {hash_dev} ({hash_dev / len(keys):.1%}); "
            f"added only by probe exclusions: {dev - hash_dev}"
        )
    typer.echo(f"tasks in both splits: {both}")
    if both or mismatched:
        raise typer.Exit(1)


@app.command("cache-info")
def cache_info() -> None:
    """Print the cache location and its size."""
    root = cache_root()
    typer.echo(f"{root}: {fetch_mod.cache_bytes(root) if root.exists() else 0} bytes")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
