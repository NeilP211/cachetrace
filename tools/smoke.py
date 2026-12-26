"""End-to-end smoke run on ten dev tasks: fetch, normalize, token check, census, provider
delivery, fleet simulation and a stub engine replay, through the same command line as the study.

    uv run python tools/smoke.py [--home DIR] [--keep]

The run cannot touch the committed results or the data cache. It copies ``src/`` and ``config/``
into a workspace, cuts the D1 configuration there to two model entries and the ten dev tasks
below, and runs the copied package with ``CACHETRACE_HOME`` inside the workspace. The workspace
has no ``results/FREEZE``, so only the dev split can run. Everything is downloaded again (about
18 MB); the workspace is a temporary directory and is removed unless ``--keep`` or ``--home`` is
given. The numbers it prints are not results.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = (
    "20260217_mini-v2.0.0_claude-4-5-haiku-high",  # chat layout, documented cache profile
    "20260217_mini-v2.0.0_gpt-5-mini",  # Responses layout, inferred cache profile
)
# The ten smallest dev tasks of the D1 selection. Two tasks would exercise the same steps, but the
# census checks itself against an exhaustive count on 20 dev trajectories and refuses fewer.
TASKS = (
    "django__django-13089",
    "django__django-14373",
    "django__django-15572",
    "django__django-15987",
    "matplotlib__matplotlib-25122",
    "pytest-dev__pytest-10051",
    "pytest-dev__pytest-5262",
    "pytest-dev__pytest-7205",
    "scikit-learn__scikit-learn-14141",
    "scikit-learn__scikit-learn-25931",
)
REPLAY = "replay/rs1_dev.jsonl.gz"
STEPS = (
    ("fetch-tokenizer", "qwen3"),
    ("fetch", "mini_v2", "mini_v2_retest"),
    ("normalize", "mini_v2", "mini_v2_retest", "--split", "all"),
    ("ledger",),
    ("verify-tokens", "--split", "dev", "--datasets", "mini_v2", "--tokenizer", "qwen3"),
    ("census", "--split", "dev", "--datasets", "mini_v2", "--tokenizers", "qwen3"),
    ("provider", "--split", "dev"),
    ("fleet", "--split", "dev", "--dataset", "mini_v2", "--concurrency", "4")
    + ("--capacity-x", "0.5,1,inf", "--policy", "lru,clairvoyant", "--block", "64"),
    ("replay-export", "--set", "rs1", "--split", "dev", "--cut", "6000"),
    ("replay-run", "--engine", "stub", "--trace", f"{{home}}/{REPLAY}"),
    ("replay-compare", "--engine", "stub", "--trace", f"{{home}}/{REPLAY}"),
)


def smoke_config(text: str) -> str:
    """``config/datasets.toml`` with D1 cut to the smoke entries and tasks. The tasks come from a
    plan file, the mechanism D1b uses to share the D1 ids."""
    head, sep, rest = text.partition("[datasets.mini_v2]\n")
    if not sep:
        raise ValueError("no [datasets.mini_v2] section")
    body, sep2, tail = rest.partition("\n[")
    entries = "".join(f'    "{e}",\n' for e in ENTRIES)
    body, n = re.subn(r"^entries = \[.*?^\]", f"entries = [\n{entries}]", body, flags=re.M | re.S)
    if n != 1:
        raise ValueError("no entries list in [datasets.mini_v2]")
    return head + sep + 'ids_from = "smoke"\n' + body + sep2 + tail


def prepare(work: Path) -> Path:
    """Copy the package and its configuration into ``work``; return the data home."""
    for name in ("src", "config"):
        shutil.copytree(
            ROOT / name,
            work / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    cfg = work / "config" / "datasets.toml"
    cfg.write_text(smoke_config(cfg.read_text(encoding="utf-8")), encoding="utf-8")
    home = work / "home"
    (home / "plans").mkdir(parents=True, exist_ok=True)
    (home / "plans" / "smoke.json").write_text(json.dumps({"selected": list(TASKS)}))
    return home


def run(work: Path) -> int:
    home = prepare(work)
    env = dict(os.environ, CACHETRACE_HOME=str(home), PYTHONPATH=str(work / "src"))
    for step in STEPS:
        args = [a.format(home=home) for a in step]
        print(f"\n$ cachetrace {' '.join(args)}", flush=True)
        code = subprocess.run(
            [sys.executable, "-m", "cachetrace.cli", *args], cwd=work, env=env
        ).returncode
        if code:
            print(f"smoke: FAILED at `{step[0]}` (exit {code})")
            return code
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--home", type=Path, help="workspace directory (kept; a rerun resumes)")
    ap.add_argument("--keep", action="store_true", help="keep the temporary workspace")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    work = (args.home or Path(tempfile.mkdtemp(prefix="cachetrace-smoke-"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    print(f"smoke: workspace {work}", flush=True)
    try:
        code = run(work)
    finally:
        if not (args.keep or args.home):
            shutil.rmtree(work, ignore_errors=True)
    if code == 0:
        print(f"\nsmoke: ok ({len(STEPS)} steps, {time.perf_counter() - t0:.0f} s)")
    return code


if __name__ == "__main__":
    sys.exit(main())
