"""The quiet-machine run of E7: every engine run of the timing protocol and the token checks, one
after another, detached, gated on machine load and resumable.

Run directory (``<cache>/replay/quiet-<split>/``)::

    settings.json          the settings of the first start; a start with others is refused
    rs1 | timing | rs2     .jsonl.gz traces with their meta files
    runs/<run id>/         run.report.jsonl, run.summary.json, progress.jsonl, log.txt and
                           record.json, which is written last and marks the run as done
    job.json, current.json, stop.json, job.log
    power.log              optional, saved by hand from ``pmset -g log``: the power source over time

Order: the timed runs first, per engine cache off, on, off, on (3 repetitions each), then the
full RS1 token check on both engines, then RS2 on slipstream at its three cache limits. Each run
is one ``cachetrace replay-run`` process, so every run starts with an empty cache.

Load gate: before each timed run the 1-minute load average must be at most ``max_load``. Above
it the job waits and reads again every ``poll_s`` seconds, up to ``max_wait_s`` per run, then
stops with exit code 3. The reading after a run is always recorded; with ``after_gates`` a run
whose reading after it is above the limit is repeated at most ``max_repeats`` times. Runs that
only count tokens are not gated: their results do not depend on time.

Watchdog: an engine that finishes no call for ``call_timeout_s`` seconds is killed and the job
stops with exit code 4, as it does when an engine exits with an error or reports a failed or short
call. Starting the job again continues with the first run that has no record.

``run_all`` also takes its own list of runs and conditions on the machine beyond load: the timing
follow-up (``engines/followup.py``) uses both, the registered run neither.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from . import replay_format as rf

ENGINES = ("mlx", "slipstream")
EXIT_LOAD, EXIT_ENGINE = 3, 4


@dataclass(frozen=True)
class Settings:
    """Sizes and limits, fixed on the dev split (docs/engines.md, "Quiet run")."""

    seed: int = 20261214
    cut: int = 12_000
    token_budget: int = 2_000_000
    timing_budget: int = 1_000_000  # prompt tokens of the timing subset (its cache-off run)
    reps: int = 3
    block_size: int = 16
    pool_blocks: int = 832
    mlx_max_size: int = 10
    mlx_max_bytes: int = 1_500_000_000
    prefill_step: int = 512
    max_load: float = 2.0
    poll_s: float = 30
    max_wait_s: float = 10_800
    after_gates: bool = True
    max_repeats: int = 2
    call_timeout_s: float = 600


class EngineFailure(RuntimeError):
    pass


def write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------------------------------------------------------------- plan


def plan(s: Settings, limits: dict[str, int | None]) -> list[dict]:
    """The runs in order; ``limits`` are the RS2 cache limits in blocks."""

    def run(run_id, engine, trace, cache="on", cache_blocks=None, timed=False):
        return {
            "id": run_id,
            "engine": engine,
            "trace": trace,
            "cache": cache,
            "cache_blocks": cache_blocks,
            "timed": timed,
        }

    out = [
        run(f"{e}-timing-{cache}-{rep}", e, "timing", cache, timed=True)
        for e in ENGINES
        for rep in range(1, s.reps + 1)
        for cache in ("off", "on")
    ]
    out += [run(f"{e}-rs1", e, "rs1") for e in ENGINES]
    out += [
        run(f"slipstream-rs2-{k}", "slipstream", "rs2", cache_blocks=limits[k])
        for k in ("none", "0.5W", "0.25W")
    ]
    return out


def trace_path(root: Path, name: str) -> Path:
    return root / f"{name}.jsonl.gz"


def plan_of(root: Path, s: Settings) -> list[dict]:
    meta = read_json(rf.meta_path(trace_path(root, "rs2")))
    return plan(s, meta["fleet"]["cache_limits_blocks"])


def replay_command(
    run: dict, s: Settings, root: Path, prefix: Path, progress: Path, slipstream_dir: str
) -> list[str]:
    cmd = [sys.executable, "-m", "cachetrace.cli", "replay-run", "--engine", run["engine"]]
    cmd += ["--trace", str(trace_path(root, run["trace"])), "--cache", run["cache"]]
    cmd += ["--out-prefix", str(prefix), "--progress", str(progress)]
    if run["engine"] == "mlx":
        cmd += ["--max-bytes", str(s.mlx_max_bytes), "--max-size", str(s.mlx_max_size)]
        return cmd + ["--prefill-step", str(s.prefill_step)]
    cmd += ["--runner", "mlx", "--block-size", str(s.block_size)]
    cmd += ["--kv-blocks", str(s.pool_blocks), "--slipstream-dir", slipstream_dir]
    if run["cache_blocks"] is not None:
        cmd += ["--cache-blocks", str(run["cache_blocks"])]
    return cmd


# ---------------------------------------------------------------- one run


def _finished_calls(progress: Path) -> int:
    n = 0
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError):  # a line may be half written
                n = max(n, json.loads(line).get("calls", 0))
    return n


def _children_cpu_s() -> float:
    """CPU seconds of every finished child; over the wall time of a run, what it adds to load."""
    t = os.times()
    return t.children_user + t.children_system


def _kill_group(proc: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(5)
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def execute(
    cmd: list[str], folder: Path, run: dict, lines: list[dict], timeout_s: float, poll_s: float
) -> dict:
    """Run one engine process under the watchdog. Returns its cost; raises ``EngineFailure``."""
    from ..experiments.e7_replay import incomplete_calls

    progress = folder / "progress.jsonl"
    t0, cpu0 = time.time(), _children_cpu_s()
    with open(folder / "log.txt", "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True
        )
        calls, last = 0, time.time()
        try:
            while proc.poll() is None:
                time.sleep(poll_s)
                n = _finished_calls(progress)
                if n > calls:
                    calls, last = n, time.time()
                    current = {"id": run["id"], "calls": n, "of": len(lines), "started": t0}
                    write_json(folder.parent.parent / "current.json", current)
                if time.time() - last > timeout_s:
                    raise EngineFailure(f"{run['id']}: no call finished for {timeout_s:g} s")
        finally:
            if proc.poll() is None:
                _kill_group(proc)
    wall, cpu = time.time() - t0, _children_cpu_s() - cpu0
    if proc.returncode != 0:
        raise EngineFailure(f"{run['id']}: exit code {proc.returncode} (see {folder / 'log.txt'})")
    rows = list(rf.read_jsonl(folder / "run.report.jsonl"))
    if [r["call_id"] for r in rows] != [ln["call_id"] for ln in lines]:
        raise EngineFailure(f"{run['id']}: the report does not hold the calls of the trace")
    bad = incomplete_calls(lines, rows)
    if bad:
        raise EngineFailure(f"{run['id']}: {len(bad)} failed or incomplete call(s): {bad[0]}")
    simulated = any(r["simulated"] for r in rows)
    return {"calls": len(rows), "wall_s": wall, "cpu_s": cpu, "simulated": simulated}


# ---------------------------------------------------------------- the job


def check_settings(root: Path, s: Settings) -> None:
    """Record the settings at the first start; later starts must use the same ones."""
    have = read_json(root / "settings.json")
    if have is None:
        write_json(root / "settings.json", asdict(s))
        return
    changed = sorted(k for k, v in asdict(s).items() if have.get(k) != v)
    if changed:
        raise ValueError(f"settings differ from the ones this run started with: {changed}")


def run_all(
    root: Path,
    s: Settings,
    *,
    command: Callable[[dict, Path, Path], list[str]],
    runs: list[dict] | None = None,
    machine=None,
    load: Callable[[], tuple[float, float, float]] = os.getloadavg,
    sleep: Callable[[float], None] = time.sleep,
    poll_s: float = 1.0,
    echo: Callable[[str], None] = print,
) -> int:
    """Do every run of the plan that has no record yet. Returns the job's exit code.

    ``machine`` adds conditions to the timed runs: ``blocked()`` names what keeps a run from
    starting (or None) and ``check(started, ended)`` returns a dict with ``ok`` and ``problems``
    for the time of a run. They act like the load gate: wait before, repeat after."""
    check_settings(root, s)
    (root / "stop.json").unlink(missing_ok=True)
    lines: dict[str, list[dict]] = {}

    def stop(code: int, reason: str) -> int:
        write_json(root / "stop.json", {"code": code, "reason": reason, "t": time.time()})
        echo(f"stopped: {reason}")
        return code

    def blocked(before: tuple[float, float, float]) -> str | None:
        if before[0] > s.max_load:
            return f"load {before[0]:.2f} above {s.max_load}"
        return machine.blocked() if machine else None

    for run in plan_of(root, s) if runs is None else runs:
        folder = root / "runs" / run["id"]
        if (folder / "record.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if run["trace"] not in lines:
            lines = {run["trace"]: list(rf.read_jsonl(trace_path(root, run["trace"])))}
        waited = 0.0
        history = []
        while True:
            before = load()
            run_wait = 0.0
            while run["timed"] and (why := blocked(before)):
                if run_wait >= s.max_wait_s:
                    return stop(EXIT_LOAD, f"{run['id']}: {why} for {run_wait:g} s")
                sleep(s.poll_s)
                run_wait += s.poll_s
                before = load()
            waited += run_wait
            for old in folder.glob("run.*"):
                old.unlink()
            (folder / "progress.jsonl").unlink(missing_ok=True)
            echo(f"{time.strftime('%H:%M:%S')} {run['id']}: start, load {before[0]:.2f}")
            started = time.time()
            try:
                cost = execute(
                    command(run, folder / "run", folder / "progress.jsonl"),
                    folder,
                    run,
                    lines[run["trace"]],
                    s.call_timeout_s,
                    poll_s,
                )
            except EngineFailure as e:
                return stop(EXIT_ENGINE, str(e))
            after = load()
            history.append({"load_before": before, "load_after": after, "started": started, **cost})
            after_ok = after[0] <= s.max_load or not s.after_gates
            why = f"load {after[0]:.2f} after the run"
            if run["timed"] and machine:
                history[-1]["machine"] = seen = machine.check(started, started + cost["wall_s"])
                after_ok = after_ok and seen["ok"]
                why = "; ".join([why, *seen["problems"]])
            if not run["timed"] or after_ok or len(history) > s.max_repeats:
                break
            echo(f"{run['id']}: {why}, repeating it")
        write_json(
            folder / "record.json",
            {
                **run,
                **history[-1],
                "ok": True,
                "gate_ok": not run["timed"] or (before[0] <= s.max_load and after_ok),
                "attempts": len(history),
                "waited_s": waited,
                "nice": os.nice(0),
                "history": history,
            },
        )
        echo(
            f"{time.strftime('%H:%M:%S')} {run['id']}: done in {cost['wall_s']:.0f} s, load "
            f"after {after[0]:.2f}"
        )
    (root / "current.json").unlink(missing_ok=True)
    echo("complete")
    return 0


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def job_alive(job: dict) -> bool:
    """Whether the recorded job still runs. A pid can be given to another program after a restart
    of the machine, so its command line must be the job's."""
    if not _alive(job.get("pid")):
        return False
    if "argv" not in job:
        return True
    ps = subprocess.run(
        ["ps", "-ww", "-o", "command=", "-p", str(job["pid"])], capture_output=True, text=True
    )
    return " ".join(job["argv"][1:]) in ps.stdout


def status(root: Path, s: Settings, runs: list[dict] | None = None) -> dict:
    if runs is None:
        runs = plan_of(root, s) if rf.meta_path(trace_path(root, "rs2")).exists() else []
    records = {r["id"]: read_json(root / "runs" / r["id"] / "record.json") for r in runs}
    done = sum(v is not None for v in records.values())
    job = read_json(root / "job.json") or {}
    return {
        "state": "complete" if runs and done == len(runs) else "not complete",
        "runs": len(runs),
        "done": done,
        "running": job_alive(job),
        "pid": job.get("pid"),
        "current": read_json(root / "current.json"),
        "last_stop": (read_json(root / "stop.json") or {}).get("reason"),
        "records": records,
    }


def launch(root: Path, argv: list[str]) -> int:
    """Start ``argv`` in its own session with the log in ``job.log``; returns its pid. A child
    started this way keeps nice 0, unlike a zsh background job."""
    with open(root / "job.log", "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True
        )
    write_json(root / "job.json", {"pid": proc.pid, "started": time.time(), "argv": argv})
    return proc.pid


def stop(root: Path, wait_s: float = 20) -> bool:
    """Ask the job to end; its engine process is killed with it. True if it is gone."""
    job = read_json(root / "job.json") or {}
    if not job_alive(job):
        return True
    pid = job["pid"]
    os.kill(pid, signal.SIGTERM)
    end = time.time() + wait_s
    while _alive(pid) and time.time() < end:
        time.sleep(0.2)
    return not _alive(pid)


# ---------------------------------------------------------------- power source

_POWER = re.compile(r"^(\S+ \S+ [+-]\d{4}) .*Using (AC|Batt)\s*\(Charge:\s*(\d+)", re.I | re.M)


def power_readings(pmset_log: str) -> list[dict]:
    """The power source and battery charge of every ``pmset -g log`` line that names them."""
    return [
        {
            "at": at,
            "t": datetime.strptime(at, "%Y-%m-%d %H:%M:%S %z").timestamp(),
            "source": "ac" if source.lower() == "ac" else "battery",
            "charge": int(charge),
        }
        for at, source, charge in _POWER.findall(pmset_log)
    ]


def power_window(readings: list[dict], start: float, end: float) -> list[dict]:
    """The readings from the last one at or before ``start`` to the first one after ``end``."""
    first = max((i for i, r in enumerate(readings) if r["t"] <= start), default=0)
    last = min((i for i, r in enumerate(readings) if r["t"] > end), default=len(readings))
    return readings[first : last + 1]


def power_during(readings: list[dict], start: float, end: float) -> list[str]:
    """The sources of a run: the last reading at or before its start and every reading inside."""
    before = [r for r in readings if r["t"] <= start][-1:]
    inside = [r for r in readings if start < r["t"] <= end]
    return sorted({r["source"] for r in before + inside})


# ---------------------------------------------------------------- traces of a run directory


def root_of(cache_root: Path, split: str) -> Path:
    return cache_root / "replay" / f"quiet-{split}"


def rehearsal(s: Settings, max_load: float) -> Settings:
    """Dev-split settings: the same path on small sets. Its results stay provisional."""
    return Settings(**{**asdict(s), "timing_budget": 60_000, "max_load": max_load})


REHEARSAL_RS1_PROMPT_TOKENS = 250_000
REHEARSAL_RS2_SESSIONS = 12
REHEARSAL_TIMING_CUT = 2_500  # short prompts, so that few tokens still give enough sessions


def prepare(root: Path, s: Settings, split: str, rs1: Path, rs2: Path | None) -> None:
    """Fill the run directory: the whole exported RS1 and RS2 for main, small draws of the
    exported RS1 for dev. Traces that are there already are kept."""
    if all(trace_path(root, k).exists() for k in ("rs1", "timing", "rs2")):
        return
    meta = read_json(rf.meta_path(rs1))
    want = {"split": split, "set": "rs1", "cut": s.cut, "token_budget": s.token_budget}
    want["seed"] = s.seed
    wrong = [f"{k} {meta.get(k)!r}" for k, v in want.items() if meta.get(k) != v]
    if wrong:
        raise ValueError(f"{rs1.name} was not exported with the registered settings: {wrong}")
    root.mkdir(parents=True, exist_ok=True)
    own = trace_path(root, "rs1")
    if split == "main":
        fleet = read_json(rf.meta_path(rs2))
        if fleet["source_sha256"] != _sha256(rs1) or fleet["cut"] != rf.RS2_CUT:
            raise ValueError(f"{rs2.name} was not drawn from {rs1.name} at the registered cut")
        for src, name in ((rs1, "rs1"), (rs2, "rs2")):
            dst = trace_path(root, name)
            dst.write_bytes(src.read_bytes())
            rf.meta_path(dst).write_bytes(rf.meta_path(src).read_bytes())
    else:
        lines = rf.timing_subset(list(rf.read_jsonl(rs1)), REHEARSAL_RS1_PROMPT_TOKENS, s.seed)
        rf.write_subset(rs1, "rs1", lines, own)
        rf.export_rs2(
            own,
            split,
            cut=rf.RS2_CUT,
            seed=s.seed,
            out=trace_path(root, "rs2"),
            sessions=REHEARSAL_RS2_SESSIONS,
        )
    lines = list(rf.read_jsonl(own if split == "main" else rs1))
    if split != "main":
        lines = rf.recut(lines, REHEARSAL_TIMING_CUT)
    subset = rf.timing_subset(lines, s.timing_budget, s.seed)
    rf.write_subset(
        own if split == "main" else rs1,
        "timing",
        subset,
        trace_path(root, "timing"),
        prompt_token_budget=s.timing_budget,
    )


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
