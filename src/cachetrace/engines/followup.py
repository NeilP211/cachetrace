"""The timing follow-up of E7: the 12 timed runs again, on AC with the machine idle.

The design is ``docs/followup_timing.md``. The registered run (``engines/quiet.py``) and its result
are only read here: settings and trace are copied from its folder byte for byte, slipstream runs
from a separate checkout of the commit of the registered timed runs, and the timing analysis is
``e7_replay.protocol_timing`` as it is. New are the conditions on the machine (``Machine``) and a
result file of its own.

Commands (``uv run --extra engine python -m cachetrace.engines.followup ...``)::

    launch --slipstream-dir DIR   prepare the folder, then start or resume the job, detached
    status                        one line per run; the last line is ``complete`` when all are done
    stop                          end the job; finished runs are kept
    build                         results/main/e7_followup_timing.json

``--split dev`` rehearses the same path on the dev timing set of the registered rehearsal. Its
result stays in the run folder and is always provisional.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import REPO_ROOT, RESULTS_DIR, cache_root
from ..experiments import e7_replay as e7
from . import quiet
from . import replay_format as rf

DESIGN = "docs/followup_timing.md"
VERDICT = (
    "registered H5, timing part: failed (held-out R^2 {mlx:.4f} for mlx-lm and {slipstream:.4f} "
    "for slipstream against 0.95). It stays failed whatever this follow-up shows."
)
SAME_AS_REGISTERED = (
    "mlx_version",
    "mlx_lm_version",
    "mlx_buffer_cache_limit_bytes",
    "model_dir_name",
    "model",
)


def root_of(cache: Path, split: str) -> Path:
    return cache / "replay" / f"followup-timing-{split}"


def engine_dir(root: Path) -> Path:
    """The slipstream checkout, next to the run folders and shared by them."""
    return root.parent / "followup-slipstream"


def timed_runs(s: quiet.Settings) -> list[dict]:
    no_limits = dict.fromkeys(("none", "0.5W", "0.25W"))
    return [r for r in quiet.plan(s, no_limits) if r["timed"]]


# ---------------------------------------------------------------- the state of the machine

_LINE = re.compile(r"^(\S+ \S+ [+-]\d{4}) (.+?) *\t(.*)$", re.M)


def power_events(log: str) -> list[dict]:
    """Sleep, wake and lid events of a ``pmset -g log``."""
    out = []
    for at, domain, text in _LINE.findall(log):
        kinds = [domain.lower()] if domain in ("Sleep", "Wake", "DarkWake") else []
        if domain == "Sleep" and "Clamshell" in text or "Created" in text and "lidclose" in text:
            kinds.append("lid closed")
        elif "Created" in text and "lidopen" in text:
            kinds.append("lid open")
        t = datetime.strptime(at, "%Y-%m-%d %H:%M:%S %z").timestamp() if kinds else 0.0
        out += [{"at": at, "t": t, "kind": k} for k in kinds]
    return out


def parse_state(batt: str, settings: str, lid: str, hid: str) -> dict:
    """The outputs of ``pmset -g batt``, ``pmset -g`` and two ``ioreg`` queries as one state."""
    return {
        "source": "ac" if "'AC Power'" in batt else "battery",
        "charge": int(re.search(r"(\d+)%", batt)[1]),
        "lid_closed": '"AppleClamshellState" = Yes' in lid,
        "low_power_mode": re.search(r"lowpowermode\s+(\d)", settings)[1] != "0",
        "idle_s": int(re.search(r'"HIDIdleTime" = (\d+)', hid)[1]) / 1e9,
    }


def _output(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True).stdout


def read_state() -> dict:
    return parse_state(
        _output("pmset", "-g", "batt"),
        _output("pmset", "-g"),
        _output("ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"),
        _output("ioreg", "-r", "-c", "IOHIDSystem", "-d", "1"),
    )


def read_log() -> str:
    return _output("pmset", "-g", "log")


def state_problems(state: dict) -> list[str]:
    out = [] if state["source"] == "ac" else ["on battery"]
    out += ["lid closed"] if state["lid_closed"] else []
    return out + (["Low Power Mode on"] if state["low_power_mode"] else [])


class Machine:
    """The follow-up's conditions on a timed run (see ``quiet.run_all``): AC power, lid open, Low
    Power Mode off, no sleep. Input during a run is recorded and breaks nothing."""

    def __init__(self, read: Callable[[], dict] = read_state, log: Callable[[], str] = read_log):
        self.read, self.log = read, log
        self.before: dict = {}

    def blocked(self) -> str | None:
        self.before = self.read()
        return ", ".join(state_problems(self.before)) or None

    def check(self, started: float, ended: float) -> dict:
        after, log = self.read(), self.log()
        # Log times are whole seconds, rounded down.
        readings = quiet.power_readings(log)
        last = [r for r in readings if r["t"] <= started][-1:]
        seen = last + [r for r in readings if started < r["t"] <= ended]
        events = [e for e in power_events(log) if int(started) <= e["t"] <= ended]
        problems = [f"after the run: {p}" for p in state_problems(after)]
        if not last:
            problems.append("power log: no reading at or before the run")
        for x in seen:
            if x["source"] != "ac":
                problems.append(f"power log: on battery at {x['at'].split()[1]}")
        problems += [f"power log: {e['kind']} at {e['at'].split()[1]}" for e in events]
        return {
            "ok": not problems,
            "problems": problems,
            "readings": seen,
            "events": events,
            "before": self.before,
            "after": after,
            "input_during_run": after["idle_s"] < ended - started,
        }


# ---------------------------------------------------------------- the run folder


def _git(folder: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def design_commit(repo: Path, name: str = DESIGN) -> dict:
    """The last commit of the design document; it must be committed as it stands."""
    last = _git(repo, "log", "-1", "--format=%H %ct", "--", name) if _has_commits(repo) else ""
    if not last:
        raise ValueError(f"{name} is not committed")
    if _git(repo, "status", "--porcelain", "--", name):
        raise ValueError(f"{name} has uncommitted changes")
    commit, at = last.split()
    return {"file": name, "commit": commit, "committed_at": float(at)}


def _has_commits(repo: Path) -> bool:
    cmd = ["git", "rev-parse", "-q", "--verify", "HEAD"]
    return subprocess.run(cmd, cwd=repo, capture_output=True).returncode == 0


def registered_commit(doc: dict) -> str:
    """slipstream's commit in the registered timed runs."""
    timed = [r for r in doc["runs"] if r["timed"] and r["engine"] == "slipstream"]
    found = {r.get("slipstream_commit") or doc["slipstream_commit"] for r in timed}
    if len(found) != 1:
        raise ValueError(f"the registered timed runs have several slipstream commits: {found}")
    return found.pop()


def checkout(source: Path | None, commit: str, dest: Path, sync: bool = True) -> None:
    """slipstream at ``commit`` in a folder of its own, so that later work in its repository
    cannot change the engine. ``source`` is only read, and only needed the first time."""
    if not dest.exists():
        if source is None:
            raise ValueError("give --slipstream-dir for the first start")
        subprocess.run(["git", "clone", "-q", "--no-checkout", str(source), str(dest)], check=True)
        _git(dest, "checkout", "-q", "--detach", commit)
    if _git(dest, "rev-parse", "HEAD") != commit:
        raise ValueError(f"{dest} is not at the registered commit {commit[:7]}")
    if _git(dest, "status", "--porcelain"):
        raise ValueError(f"{dest} has changed files")
    if sync and not (dest / ".venv/bin/slipstream").exists():
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        subprocess.run(["uv", "sync", "--frozen", "--no-dev"], cwd=dest, env=env, check=True)


def prepare(
    root: Path,
    registered_root: Path,
    registered_result: Path,
    source: Path | None,
    *,
    sync: bool = True,
    design: dict | None = None,
) -> quiet.Settings:
    """Fill or check the run folder: the design's commit, the registered settings and timing trace
    as they are, and the engine. Returns the settings."""
    doc = json.loads(registered_result.read_text(encoding="utf-8"))
    trace = quiet.trace_path(registered_root, "timing")
    if e7.sha256(trace) != doc["sets"]["timing"]["sha256"]:
        raise ValueError(f"{trace} is not the registered timing trace")
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "design.json").exists():
        quiet.write_json(root / "design.json", design or design_commit(REPO_ROOT))
    for src in (registered_root / "settings.json", trace, rf.meta_path(trace)):
        dst = root / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)
        if dst.read_bytes() != src.read_bytes():
            raise ValueError(f"{dst} differs from the registered {src}")
    s = settings_of(root)
    if s.__dict__ != doc["settings"]:
        raise ValueError(f"{root / 'settings.json'} differs from the settings of the result")
    checkout(source, registered_commit(doc), engine_dir(root), sync)
    return s


def settings_of(root: Path) -> quiet.Settings:
    return quiet.Settings(**quiet.read_json(root / "settings.json"))


def print_status(root: Path) -> None:
    """One line per finished run. ``complete`` is the last line, and printed only when it is."""
    if not (root / "settings.json").exists():
        print("not prepared")
        return
    s = settings_of(root)
    st = quiet.status(root, s, timed_runs(s))
    for run_id, r in st["records"].items():
        if r is None:
            continue
        mark = "" if r["gate_ok"] else ", MARKED: a condition was broken"
        print(
            f"  {run_id}: {r['wall_s']:.0f} s, load {r['load_before'][0]:.2f} before, "
            f"{r['load_after'][0]:.2f} after, attempts {r['attempts']}, waited {r['waited_s']:.0f} "
            f"s, input {'yes' if r['machine']['input_during_run'] else 'no'}{mark}"
        )
    if st["current"] and st["running"]:
        c = st["current"]
        print(f"  now: {c['id']}, call {c['calls']} of {c['of']}")
    if st["last_stop"] and not st["running"]:
        print(f"last stop: {st['last_stop']}")
    print(
        f"runs done {st['done']} of {st['runs']}, job {'alive' if st['running'] else 'not alive'}"
    )
    if st["state"] == "complete":
        print("complete")


def run_job(root: Path) -> int:
    """The job in the foreground (``launch`` starts it detached)."""
    if os.nice(0) != 0:
        print(f"refused: running at nice {os.nice(0)}, use launch")
        return 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # lets the watchdog end the engine
    subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
    s, folder = settings_of(root), str(engine_dir(root))
    code = quiet.run_all(
        root,
        s,
        command=lambda run, prefix, progress: quiet.replay_command(
            run, s, root, prefix, progress, folder
        ),
        runs=timed_runs(s),
        machine=Machine(),
        echo=lambda text: print(text, flush=True),
    )
    if code == 0:  # macOS drops old lines of this log
        keep = re.compile(r"Using (AC|Batt)|lid(open|close)|\d{4} (Sleep|Wake|DarkWake) ", re.I)
        lines = [ln for ln in read_log().splitlines() if keep.search(ln)]
        (root / "power.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return code


# ---------------------------------------------------------------- the result


def _registered_numbers(timing: dict) -> dict:
    fit = timing["fits"]["cache_on"]
    return {
        "r2_heldout": fit["prefill"]["r2_heldout"],
        "mape_heldout": fit["prefill"]["mape_heldout"],
        "a_s": fit["prefill"]["a_s"],
        "b_s_per_token": fit["prefill"]["b_s_per_token"],
        "r2_baseline_prompt": fit["baseline_prompt"]["r2_heldout"],
        "saving_ratio_predicted_to_measured": timing["saving"]["ratio_predicted_to_measured"],
        "spread_median": {k: v["median"] for k, v in timing["spread"].items()},
        "power": timing.get("power"),
    }


def _ttft_ratio(timing: dict, registered: dict) -> dict:
    """Median over the calls after the warmup session of follow-up over registered TTFT."""
    new, old = timing["per_call"], registered["per_call"]
    use = ~np.array(new["warmup"], dtype=bool)
    return {
        name: float(np.median(np.array(new[key])[use] / np.array(old[key])[use]))
        for name, key in (("cache_off", "ttft_off_s"), ("cache_on", "ttft_on_s"))
    }


def build(root: Path, registered_result: Path) -> dict:
    """The body of ``e7_followup_timing.json`` from a finished run folder.

    ``problems`` names every departure from the design. Any of them makes the result provisional
    and leaves its outcome unstated; one in the engine, the trace or the token counts makes it
    invalid."""
    doc = json.loads(registered_result.read_text(encoding="utf-8"))
    s, split = settings_of(root), doc["split"]
    design = quiet.read_json(root / "design.json")
    trace = quiet.trace_path(root, "timing")
    lines = list(rf.read_jsonl(trace))
    commit = registered_commit(doc)
    plan = timed_runs(s)
    marks, invalid = [], []
    if s.__dict__ != doc["settings"]:
        invalid.append("settings differ from the registered run")
    if e7.sha256(trace) != doc["sets"]["timing"]["sha256"]:
        invalid.append("the trace is not the registered timing trace")
    records, rows = {}, {}
    for run in plan:
        k, folder = run["id"], root / "runs" / run["id"]
        rec = quiet.read_json(folder / "record.json")
        if rec is None:
            raise ValueError(f"run {k} has no record: the follow-up is not complete")
        records[k], rows[k] = rec, list(rf.read_jsonl(folder / "run.report.jsonl"))
        bad = e7.incomplete_calls(lines, rows[k])
        if bad:
            raise ValueError(f"{k}: {len(bad)} failed or incomplete call(s): {bad[0]}")
        if not rec["gate_ok"]:
            why = "; ".join(rec["history"][-1]["machine"]["problems"]) or "load"
            marks.append(f"{k}: broke a condition in its last attempt ({why})")
        if rec["nice"] != 0:
            marks.append(f"{k}: ran at nice {rec['nice']}")
        if rec["simulated"] or any(x["simulated"] for x in rows[k]):
            invalid.append(f"{k}: simulated times")
        if min(h["started"] for h in rec["history"]) <= design["committed_at"]:
            invalid.append(f"{k}: started before its design was committed")
        reg = doc["engines"][run["engine"]]
        summary = quiet.read_json(folder / "run.summary.json")
        for key in SAME_AS_REGISTERED:
            if key in reg["summary"] and summary.get(key) != reg["summary"][key]:
                invalid.append(f"{k}: {key} is {summary.get(key)!r}, not {reg['summary'][key]!r}")
        if run["engine"] == "slipstream" and summary["git_sha"] != commit:
            invalid.append(f"{k}: slipstream commit is {summary['git_sha']}, not {commit}")
        expected = reg["timing"]["per_call"]["prefill" if run["cache"] == "on" else "prompt"]
        n = sum(r["computed_tokens"] != p for r, p in zip(rows[k], expected, strict=True))
        if n:
            invalid.append(f"{k}: prefill tokens differ from the registered run on {n} call(s)")

    problems = invalid + marks
    provisional = split != "main" or bool(problems)
    engines = {}
    for e in quiet.ENGINES:
        reps = range(1, s.reps + 1)
        off, on = ([rows[f"{e}-timing-{c}-{k}"] for k in reps] for c in ("off", "on"))
        timing = e7.protocol_timing(lines, off, on)
        criterion = timing.pop("h5")
        met = criterion["r2_at_least_0.95"] and criterion["beats_baseline"]
        old = doc["engines"][e]["timing"]
        engines[e] = {
            "criterion": {**criterion, "met": None if provisional else met},
            "registered": _registered_numbers(old),
            "ttft_over_registered": _ttft_ratio(timing, old),
            "timing": timing,
        }
    met_by = [e for e, x in engines.items() if x["criterion"]["met"]]
    return {
        "experiment": "e7_followup_timing",
        "follow_up": True,
        "label": f"follow-up after the registered study ({DESIGN}); changes no registered verdict",
        "registered_verdict": VERDICT.format(
            **{e: x["registered"]["r2_heldout"] for e, x in engines.items()}
        ),
        "split": split,
        "design": design,
        "provisional": provisional,
        "simulated": any("simulated" in p for p in invalid),
        "valid": not invalid,
        "problems": problems,
        "criterion_met": None if provisional else len(met_by) == len(engines),
        "criterion_met_by": None if provisional else met_by,
        "settings": s.__dict__,
        "slipstream_commit": commit,
        "sets": {
            "timing": {**e7.trace_meta(quiet.read_json(rf.meta_path(trace)))}
            | {"sha256": e7.sha256(trace)}
        },
        "load": {
            "limit": s.max_load,
            "max_before_timed": max(r["load_before"][0] for r in records.values()),
            "max_after_timed": max(r["load_after"][0] for r in records.values()),
        },
        "engines": engines,
        "runs": [
            {**{k: r.get(k) for k in e7.RECORD_KEYS}, "history": r["history"]}
            for r in records.values()
        ],
    }


def print_result(doc: dict) -> None:
    print(doc["registered_verdict"])
    for r in doc["runs"]:
        m = r["history"][-1]["machine"]
        sources = "/".join(sorted({x["source"] for x in m["readings"]})) or "no reading"
        events = ", ".join(f"{e['kind']} {e['at']}" for e in m["events"]) or "none"
        print(
            f"  {r['id']}: power {sources} ({len(m['readings'])} log readings), sleep/lid events "
            f"{events}, input {'yes' if m['input_during_run'] else 'no'}, attempts {r['attempts']}"
        )
    for e, x in doc["engines"].items():
        fit, reg, ratio = (
            x["timing"]["fits"]["cache_on"],
            x["registered"],
            x["ttft_over_registered"],
        )
        print(
            f"{e} FOLLOW-UP: held-out R^2 {fit['prefill']['r2_heldout']:.4f} (registered "
            f"{reg['r2_heldout']:.4f}), MAPE {fit['prefill']['mape_heldout']:.4f} "
            f"({reg['mape_heldout']:.4f}), baseline R^2 {fit['baseline_prompt']['r2_heldout']:.4f} "
            f"({reg['r2_baseline_prompt']:.4f}); TTFT over registered: cache off "
            f"{ratio['cache_off']:.4f}, on {ratio['cache_on']:.4f}; criterion {x['criterion']}"
        )
    for p in doc["problems"]:
        print(f"problem: {p}")
    print(f"follow-up criterion met: {doc['criterion_met']}, by {doc['criterion_met_by']}")
    print(f"provisional: {str(doc['provisional']).lower()}, valid: {str(doc['valid']).lower()}")


# ---------------------------------------------------------------- commands


def main(argv: list[str] | None = None) -> int:
    from .. import cli

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("launch", "run", "status", "stop", "build"))
    ap.add_argument("--split", choices=("main", "dev"), default="main")
    ap.add_argument("--slipstream-dir", type=Path, help="slipstream's repository, only read")
    args = ap.parse_args(argv)
    root = root_of(cache_root(), args.split)
    result = RESULTS_DIR / args.split / "e7_replay.json"
    if args.command == "status":
        print_status(root)
    elif args.command == "stop":
        gone = quiet.stop(root)
        print("stopped" if gone else "still alive")
        return 0 if gone else 1
    elif args.command == "run":
        return run_job(root)
    elif args.command == "launch":
        if quiet.job_alive(quiet.read_json(root / "job.json") or {}):
            print("already running")
            return 1
        prepare(root, quiet.root_of(cache_root(), args.split), result, args.slipstream_dir)
        me = [sys.executable, "-m", "cachetrace.engines.followup", "run", "--split", args.split]
        pid = quiet.launch(root, me)
        print(f"started pid {pid} at {time.strftime('%H:%M:%S')}, log {root / 'job.log'}")
    else:
        doc = build(root, result)
        doc = {"freeze": cli.freeze_hash(), "commit": cli._git_commit(), "seed": 20261214, **doc}
        out = result.with_name("e7_followup_timing.json") if args.split == "main" else None
        out = out or root / "e7_followup_timing.json"
        cli.write_compact_json(out, doc)
        print_result(doc)
        print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
