"""Adapter for ``slipstream replay`` (schema ``slipstream.replay/v1``, slipstream's section 9).

The only module besides the ``slipstream`` simulator profile that knows slipstream's names.
It writes the trace as plain JSONL (slipstream reads uncompressed JSONL), runs ``slipstream
replay`` in the directory given by ``--slipstream-dir`` or ``CACHETRACE_SLIPSTREAM_DIR``, and maps
the report to ``ReplayRecord`` (``computed_tokens`` is cachetrace's prefill). The summary JSON's
config echo and ``provisional`` flag are returned as they are. ``uv run --no-sync`` leaves that
directory's environment as it is.

slipstream writes its report only at the end. With ``progress`` the same command line runs through
``slipstream_driver.py``, which writes a heartbeat line per finished call.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

from .replay_format import ReplayRecord, read_jsonl, records_from_report

ENV_DIR = "CACHETRACE_SLIPSTREAM_DIR"
DEFAULT_EXE = ("uv", "run", "--no-sync", "slipstream")
DRIVER = Path(__file__).with_name("slipstream_driver.py")
MODEL = "qwen3-0.6b"
ENGINE_SOURCE = ("src", "pyproject.toml", "uv.lock", "models.toml")


def command(
    trace: Path,
    report: Path,
    summary: Path,
    *,
    exe: tuple[str, ...] | list[str] = DEFAULT_EXE,
    runner: str = "fake",
    model: str = MODEL,
    block_size: int = 16,
    kv_blocks: int | None = None,
    cache_blocks: int | None = None,
    evict: str = "lru",
    timing: str = "closed",
    concurrency: int = 1,
) -> list[str]:
    """The ``slipstream replay`` command line of section 9; cache off is ``evict="none"``."""
    if runner not in ("fake", "mlx"):
        raise ValueError("runner is fake or mlx")
    if evict not in ("lru", "none"):
        raise ValueError("evict is lru or none")
    if timing not in ("closed", "arrival"):
        raise ValueError("timing is closed or arrival")
    cmd = [*exe, "replay", "--trace", str(trace), "--out", str(report), "--summary", str(summary)]
    cmd += ["--runner", runner, "--model", model, "--block-size", str(block_size)]
    if kv_blocks is not None:
        cmd += ["--kv-blocks", str(kv_blocks)]
    if cache_blocks is not None:
        cmd += ["--cache-blocks", str(cache_blocks)]
    cmd += ["--evict", evict, "--timing", timing, "--concurrency", str(concurrency)]
    return cmd


def resolve_dir(slipstream_dir: str | Path | None) -> Path:
    d = slipstream_dir or os.environ.get(ENV_DIR)
    if not d:
        raise ValueError(f"give --slipstream-dir or set {ENV_DIR}")
    p = Path(d).expanduser()
    if not p.is_dir():
        raise ValueError(f"slipstream directory {p} does not exist")
    return p


def tokenizer_sha256(slipstream_dir: str | Path | None, model: str = MODEL) -> str:
    """sha256 of the model's tokenizer.json as slipstream's ``models.toml`` pins it."""
    doc = tomllib.loads((resolve_dir(slipstream_dir) / "models.toml").read_text(encoding="utf-8"))
    for a in doc["artifact"]:
        if a["name"] == model:
            return next(f["sha256"] for f in a["files"] if f["path"] == "tokenizer.json")
    raise ValueError(f"slipstream's models.toml has no {model}")


def engine_source(slipstream_dir: str | Path | None, commit: str) -> dict[str, str]:
    """Git object ids of what decides the engine's behaviour at a commit: its package, its locked
    dependencies and its model pins. Equal ids mean equal bytes."""
    cmd = ["git", "rev-parse", *(f"{commit}:{p}" for p in ENGINE_SOURCE)]
    out = subprocess.run(
        cmd, cwd=resolve_dir(slipstream_dir), capture_output=True, text=True, check=True
    )
    return dict(zip(ENGINE_SOURCE, out.stdout.split(), strict=True))


def echo_problems(config: dict, options: dict) -> list[str]:
    """Options of the command line that the summary's config echo does not repeat."""
    return [
        f"{k} is {config.get(k)!r}, asked for {v!r}"
        for k, v in options.items()
        if v is not None and k in config and config[k] != v
    ]


def run(
    trace: Path,
    workdir: Path,
    *,
    slipstream_dir: str | Path | None = None,
    exe: tuple[str, ...] | list[str] = DEFAULT_EXE,
    progress: Path | None = None,
    **options,
) -> tuple[list[ReplayRecord], dict, list[dict]]:
    """Run one replay. Returns (records, summary, raw report rows)."""
    cwd = resolve_dir(slipstream_dir)
    workdir.mkdir(parents=True, exist_ok=True)
    plain = workdir / "trace.jsonl"
    with open(plain, "w", encoding="utf-8") as f:
        for ln in read_jsonl(trace):
            f.write(json.dumps(ln, separators=(",", ":")) + "\n")
    report, summary = workdir / "report.jsonl", workdir / "summary.json"
    for p in (report, summary):
        p.unlink(missing_ok=True)
    if not shutil.which(exe[0]) and not Path(exe[0]).exists():
        raise ValueError(f"{exe[0]} not found")
    if progress is not None and exe is DEFAULT_EXE:
        # -P: without it Python puts this folder, with this file's name, ahead of slipstream.
        exe = (*exe[:-1], "python", "-P", str(DRIVER), str(progress))
    cmd = command(plain, report, summary, exe=exe, **options)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"slipstream replay failed ({proc.returncode}): {proc.stderr[-2000:]}")
    rows = list(read_jsonl(report))
    errors = [r for r in rows if r.get("finish_reason") == "error"]
    if errors:
        raise RuntimeError(f"{len(errors)} calls ended with an error, first: {errors[0]}")
    doc = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    wrong = echo_problems(doc.get("config", {}), options)
    if wrong:
        raise RuntimeError(f"slipstream ran with other settings: {'; '.join(wrong)}")
    return records_from_report(rows), doc, rows
