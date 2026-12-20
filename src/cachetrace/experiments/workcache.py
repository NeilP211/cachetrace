"""Finished work units of experiments that have no cell cache of their own (E2, E3, E5).

A unit is one dataset of an experiment (or one extra pass, such as the E3 injection run). It is
stored under ``~/.cache/cachetrace/work/<experiment>/<split>/<identity hash>.json`` and reused
when its identity is unchanged. The identity always holds the hash of the package source
(``package_sha256``) and of the normalized store of the dataset (``store_sha256``), so a change to
code or inputs recomputes the unit. A unit records the seconds it took, so a rerun from the cache
can still print a main-split estimate from the recorded measurement.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from ..config import cache_root
from ..ledger import ledger_path
from ..store import norm_dir

PACKAGE = Path(__file__).parents[1]
# The engine check may adapt to an engine after the freeze (section 7.1), so it is left out.
EXEMPT = ("engines/", "experiments/e7_replay.py")


def package_sha256(root: Path = PACKAGE) -> str:
    """Hash of every Python file of the package except the engine check."""
    digest = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if rel.startswith(EXEMPT):
            continue
        digest.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    return digest.hexdigest()


def store_sha256(dataset: str, root: Path | None = None) -> str:
    """Hash of the normalized parts and the ledger of a dataset (names and bytes)."""
    digest = hashlib.sha256()
    paths = sorted(norm_dir(dataset, root).glob("*.jsonl.zst"))
    if not paths:
        raise ValueError(f"{dataset} is not normalized, run cachetrace normalize first")
    for p in [*paths, ledger_path(dataset, root)]:
        digest.update(p.name.encode() + b"\0")
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def unit_path(experiment: str, split: str, identity: object, root: Path | None = None) -> Path:
    name = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return (root or cache_root()) / "work" / experiment / split / f"{name}.json"


def load_or_compute(path: Path, compute: Callable[[], dict]) -> tuple[dict, bool]:
    """The stored unit, or ``compute()`` stored and read back (so both paths give JSON values).

    Returns the unit and whether it was computed now.
    """
    if path.exists():
        return json.loads(path.read_text()), False
    unit = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(unit, allow_nan=False))
    tmp.replace(path)
    return json.loads(path.read_text()), True


def est_main_s(units: list[dict]) -> float | None:
    """Main-split seconds from the recorded unit times, each scaled by its dataset's main to dev
    call ratio. None when no unit has dev calls."""
    parts = [
        u["elapsed_s"] * (u["calls_all"] - u["calls_split"]) / u["calls_split"]
        for u in units
        if u.get("calls_split")
    ]
    return sum(parts) if parts else None
