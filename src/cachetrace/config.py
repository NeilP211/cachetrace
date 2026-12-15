"""Paths and configuration files."""

from __future__ import annotations

import os
import tomllib
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
RESULTS_DIR = REPO_ROOT / "results"


def cache_root() -> Path:
    """Data cache; never inside the repo. CACHETRACE_HOME overrides it (tests use this)."""
    env = os.environ.get("CACHETRACE_HOME")
    return Path(env) if env else Path.home() / ".cache" / "cachetrace"


@cache
def _datasets_toml(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def datasets_config(path: Path | None = None) -> dict:
    return _datasets_toml(str(path or CONFIG_DIR / "datasets.toml"))


def dataset_config(name: str, path: Path | None = None) -> dict:
    cfg = datasets_config(path)
    if name not in cfg.get("datasets", {}):
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(cfg.get('datasets', {}))}")
    return cfg["datasets"][name]


def probe_exclusions(path: Path | None = None) -> frozenset[str]:
    """Task ids opened during design and review; forced into the dev split."""
    p = path or CONFIG_DIR / "probe_exclusions.txt"
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return frozenset(out)
