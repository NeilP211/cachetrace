"""The detached quiet run: plan, load gate, watchdog, resume, status and the records that decide
whether a result may drop its provisional label. Engines are small scripts here."""

import json
import sys
from dataclasses import replace

import pytest

from cachetrace.engines import quiet
from cachetrace.engines import replay_format as rf

FAST = quiet.Settings(poll_s=30, max_wait_s=90, call_timeout_s=1.0, reps=2)


@pytest.fixture
def job(tmp_path):
    """A prepared run directory with one-call traces and a scripted engine and load average."""
    lines = [rf.make_line("a", 0, [1, 2, 3], [4])]
    fleet = [{**lines[0], "arrival_s": 0.0}]
    for name, ls in (("rs1", lines), ("timing", lines), ("rs2", fleet)):
        path = tmp_path / f"{name}.jsonl.gz"
        rf.write_trace(path, ls)
        rf.meta_path(path).write_text(
            json.dumps(
                {
                    "set": name,
                    "split": "dev",
                    "fleet": {"cache_limits_blocks": {"none": None, "0.5W": 4, "0.25W": 2}},
                }
            )
        )
    return Job(tmp_path)


class Job:
    def __init__(self, root):
        self.root = root
        self.loads = [1.0]  # consumed one per reading; the last value repeats
        self.slept = 0.0
        self.behaviour = {}  # run id -> list of python snippets, one per attempt
        self.calls = []

    def load(self):
        x = self.loads.pop(0) if len(self.loads) > 1 else self.loads[0]
        return (x, x, x)

    def sleep(self, s):
        self.slept += s

    def command(self, run, prefix, progress):
        self.calls.append(run["id"])
        snippets = self.behaviour.get(run["id"], [])
        body = snippets.pop(0) if snippets else ""
        code = f"""
import json, sys, time
{body}
row = dict(call_id="a:0", session_id="a", prompt_tokens=3, cached_tokens=0, computed_tokens=3,
           output_tokens=1, ttft_s=0.1, total_s=0.2, finish_reason="forced", error=None,
           simulated=False, preemptions=0)
open({str(progress)!r}, "a").write(json.dumps(dict(calls=1)) + "\\n")
open({str(prefix)!r} + ".report.jsonl", "w").write(json.dumps(row) + "\\n")
open({str(prefix)!r} + ".summary.json", "w").write(json.dumps(dict(config=dict())))
"""
        return [sys.executable, "-c", code]

    def run(self, settings=FAST, **kw):
        return quiet.run_all(
            self.root,
            settings,
            command=self.command,
            load=self.load,
            sleep=self.sleep,
            poll_s=0.01,
            echo=lambda s: None,
            **kw,
        )

    def record(self, run_id):
        return json.loads((self.root / "runs" / run_id / "record.json").read_text())


def test_plan_interleaves_off_and_on_and_puts_the_timed_runs_first():
    plan = quiet.plan(replace(FAST, reps=3), {"none": None, "0.5W": 40, "0.25W": 20})
    ids = [r["id"] for r in plan]
    assert ids[:6] == [f"mlx-timing-{c}-{k}" for k in (1, 2, 3) for c in ("off", "on")]
    assert ids[6:12] == [f"slipstream-timing-{c}-{k}" for k in (1, 2, 3) for c in ("off", "on")]
    assert ids[12:] == [
        "mlx-rs1",
        "slipstream-rs1",
        "slipstream-rs2-none",
        "slipstream-rs2-0.5W",
        "slipstream-rs2-0.25W",
    ]
    assert len(set(ids)) == 17
    assert [r["timed"] for r in plan] == [True] * 12 + [False] * 5
    assert [r["cache_blocks"] for r in plan[-3:]] == [None, 40, 20]


def test_command_line_of_every_kind_of_run(tmp_path):
    s = quiet.Settings()
    by = {r["id"]: r for r in quiet.plan(s, {"none": None, "0.5W": 40, "0.25W": 20})}

    def line(run_id):
        cmd = quiet.replay_command(by[run_id], s, tmp_path, tmp_path / "x", tmp_path / "p", "/ss")
        return " ".join(cmd[cmd.index("replay-run") :])

    off = line("mlx-timing-off-1")
    assert f"--trace {tmp_path / 'timing.jsonl.gz'}" in off and "--cache off" in off
    assert f"--max-bytes {s.mlx_max_bytes}" in off and "--engine mlx" in off
    on = line("slipstream-timing-on-2")
    assert "--runner mlx" in on and "--cache on" in on and "--cache-blocks" not in on
    assert f"--kv-blocks {s.pool_blocks}" in on and "--slipstream-dir /ss" in on
    assert "--cache-blocks 40" in line("slipstream-rs2-0.5W")
    assert f"--trace {tmp_path / 'rs1.jsonl.gz'}" in line("mlx-rs1")


def test_a_full_run_writes_a_record_per_run_and_status_says_complete(job):
    assert quiet.status(job.root, FAST)["state"] == "not complete"
    assert job.run() == 0
    st = quiet.status(job.root, FAST)
    assert st["state"] == "complete" and st["done"] == st["runs"] == 13
    rec = job.record("mlx-timing-off-1")
    assert rec["ok"] and rec["gate_ok"] and rec["load_before"][0] == 1.0
    assert rec["load_after"][0] == 1.0 and rec["attempts"] == 1
    assert rec["wall_s"] > 0 and rec["cpu_s"] >= 0
    # A second start has nothing to do.
    job.calls.clear()
    assert job.run() == 0 and job.calls == []


def test_the_gate_waits_for_the_load_and_records_the_wait(job):
    job.loads = [5.0, 2.6, 2.0, 1.0]
    assert job.run() == 0
    rec = job.record("mlx-timing-off-1")
    assert rec["load_before"][0] == 2.0 and rec["waited_s"] == 60 and job.slept == 60


def test_the_gate_gives_up_after_the_wait_limit_and_the_run_can_resume(job):
    job.loads = [1.0, 1.0, 9.0]  # the first run passes, the second never may start
    assert job.run() == quiet.EXIT_LOAD
    assert job.slept == FAST.max_wait_s
    st = quiet.status(job.root, FAST)
    assert st["state"] == "not complete" and st["done"] == 1 and "load" in st["last_stop"]
    job.loads = [1.0]
    assert job.run() == 0
    assert job.calls.count("mlx-timing-off-1") == 1
    assert quiet.status(job.root, FAST)["state"] == "complete"


def test_runs_that_only_count_tokens_do_not_wait_for_the_load(job):
    timed = [r for r in quiet.plan(FAST, {"none": None, "0.5W": 4, "0.25W": 2}) if r["timed"]]
    job.loads = [1.0] * (2 * len(timed)) + [9.0]
    assert job.run() == 0 and job.slept == 0
    assert job.record("mlx-rs1")["load_before"][0] == 9.0


def test_a_high_reading_after_a_run_repeats_it_at_most_twice(job):
    s = replace(FAST, after_gates=True)
    job.loads = [1.0, 3.0, 1.0, 3.0, 1.0, 1.5, 1.0]
    assert job.run(s) == 0
    assert job.record("mlx-timing-off-1")["attempts"] == 3
    assert job.record("mlx-timing-off-1")["gate_ok"] is True
    # Repeats end after two: the run is kept and marked.
    for p in (job.root / "runs").glob("*/record.json"):
        p.unlink()
    job.loads = [1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0]
    job.calls.clear()
    assert job.run(s) == 0
    rec = job.record("mlx-timing-off-1")
    assert job.calls.count("mlx-timing-off-1") == 3
    assert rec["attempts"] == 3 and rec["gate_ok"] is False and rec["ok"] is True


def test_with_a_reported_after_reading_nothing_is_repeated(job):
    job.loads = [1.0, 3.0, 1.0]
    assert job.run(replace(FAST, after_gates=False)) == 0
    rec = job.record("mlx-timing-off-1")
    assert rec["attempts"] == 1 and rec["load_after"][0] == 3.0 and rec["gate_ok"] is True


def test_a_hung_engine_is_killed_and_the_job_stops(job):
    job.behaviour["mlx-timing-on-1"] = ["time.sleep(60)"]
    assert job.run() == quiet.EXIT_ENGINE
    st = quiet.status(job.root, FAST)
    assert st["done"] == 1 and "no call finished" in st["last_stop"]
    assert not (job.root / "runs" / "mlx-timing-on-1" / "record.json").exists()
    assert job.run() == 0  # the relaunch runs it again


@pytest.mark.parametrize(
    "body, reason",
    [
        ("sys.exit(3)", "exit code 3"),
        (
            "json_dumps = json.dumps\n"
            "json.dumps = lambda d: json_dumps({**d, 'finish_reason': 'error'})",
            "failed or incomplete",
        ),
    ],
)
def test_a_failed_engine_leaves_no_record(job, body, reason):
    job.behaviour["mlx-timing-off-1"] = [body]
    assert job.run() == quiet.EXIT_ENGINE
    st = quiet.status(job.root, FAST)
    assert st["done"] == 0 and reason in st["last_stop"]


def test_settings_cannot_change_under_a_started_run(job):
    assert job.run() == 0
    with pytest.raises(ValueError, match="pool_blocks"):
        job.run(replace(FAST, pool_blocks=99))


def test_status_names_a_live_job_and_the_current_run(job):
    import os

    quiet.write_json(job.root / "job.json", {"pid": os.getpid()})
    quiet.write_json(job.root / "current.json", {"id": "mlx-rs1", "calls": 5})
    st = quiet.status(job.root, FAST)
    assert st["running"] is True and st["current"]["id"] == "mlx-rs1"
    quiet.write_json(job.root / "job.json", {"pid": 2**22 + 12345})
    assert quiet.status(job.root, FAST)["running"] is False


class Machine:
    """Scripted machine conditions; the last value of each list repeats."""

    def __init__(self, blocked=(None,), broken=((),)):
        self.why, self.after = list(blocked), [list(x) for x in broken]

    def blocked(self):
        return self.why.pop(0) if len(self.why) > 1 else self.why[0]

    def check(self, started, ended):
        assert started <= ended
        problems = self.after.pop(0) if len(self.after) > 1 else self.after[0]
        return {"ok": not problems, "problems": problems}


def timed_runs():
    limits = {"none": None, "0.5W": 4, "0.25W": 2}
    return [r for r in quiet.plan(FAST, limits) if r["timed"]]


def test_a_given_list_of_runs_replaces_the_plan(job):
    rf.meta_path(quiet.trace_path(job.root, "rs2")).unlink()  # only the full plan needs it
    runs = timed_runs()
    assert job.run(runs=runs) == 0
    assert job.calls == [r["id"] for r in runs]
    st = quiet.status(job.root, FAST, runs)
    assert st["state"] == "complete" and st["runs"] == st["done"] == 8


def test_machine_conditions_block_a_run_like_the_load_gate(job):
    machine = Machine(blocked=["on battery", "on battery", None])
    assert job.run(runs=timed_runs(), machine=machine) == 0
    rec = job.record("mlx-timing-off-1")
    assert rec["waited_s"] == 60 and rec["attempts"] == 1
    assert rec["history"][0]["machine"] == {"ok": True, "problems": []}


def test_machine_conditions_that_stay_broken_stop_the_job(job):
    assert job.run(runs=timed_runs(), machine=Machine(blocked=["on battery"])) == quiet.EXIT_LOAD
    assert "on battery" in quiet.status(job.root, FAST, timed_runs())["last_stop"]
    assert job.calls == []


def test_a_broken_condition_after_a_run_repeats_it_and_then_marks_it(job):
    machine = Machine(broken=[["sleep"], []])
    assert job.run(runs=timed_runs(), machine=machine) == 0
    rec = job.record("mlx-timing-off-1")
    assert rec["attempts"] == 2 and rec["gate_ok"] is True
    assert [h["machine"]["ok"] for h in rec["history"]] == [False, True]
    for p in (job.root / "runs").glob("*/record.json"):
        p.unlink()
    job.calls.clear()
    assert job.run(runs=timed_runs(), machine=Machine(broken=[["sleep"]])) == 0
    rec = job.record("mlx-timing-off-1")
    assert job.calls.count("mlx-timing-off-1") == rec["attempts"] == 3
    assert rec["gate_ok"] is False


def test_a_recycled_pid_is_not_taken_for_the_job(job):
    import subprocess

    argv = [sys.executable, "-c", "import time; time.sleep(30)  # job"]
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    mine = subprocess.Popen(argv)
    try:
        assert quiet.job_alive({"pid": mine.pid, "argv": argv})
        assert not quiet.job_alive({"pid": other.pid, "argv": argv})
        quiet.write_json(job.root / "job.json", {"pid": other.pid, "argv": argv})
        assert quiet.stop(job.root) is True and other.poll() is None
    finally:
        for p in (mine, other):
            p.kill()
            p.wait()


def exported(tmp_path, split="main", **change):
    """An RS1 trace with its meta file as replay-export writes them, and an RS2 drawn from it."""
    import hashlib

    lines = [
        rf.make_line(f"s{i}", k, [i] * (40 + 10 * k), [1, 2]) for i in range(12) for k in range(3)
    ]
    rs1, rs2 = tmp_path / "rs1_x.jsonl.gz", tmp_path / "rs2_x.jsonl.gz"
    rf.write_trace(rs1, lines)
    where = {f"s{i}": {"cell": "c", "dataset": "d", "traj_id": str(i)} for i in range(12)}
    meta = {"set": "rs1", "split": split, "seed": 20261214, "cut": 12_000}
    meta |= {"token_budget": 2_000_000, "session_trajectories": where, **change}
    rf.meta_path(rs1).write_text(json.dumps(meta))
    rf.write_trace(rs2, [{**lines[0], "arrival_s": 0.0}])
    sha = hashlib.sha256(rs1.read_bytes()).hexdigest()
    rf.meta_path(rs2).write_text(json.dumps({"set": "rs2", "cut": 4000, "source_sha256": sha}))
    return rs1, rs2, lines


def test_prepare_main_copies_the_exports_and_draws_the_timing_subset(tmp_path):
    rs1, rs2, lines = exported(tmp_path)
    s = replace(quiet.Settings(), timing_budget=300)
    root = tmp_path / "run"
    quiet.prepare(root, s, "main", rs1, rs2)
    assert quiet.trace_path(root, "rs1").read_bytes() == rs1.read_bytes()
    assert quiet.trace_path(root, "rs2").read_bytes() == rs2.read_bytes()
    timing = list(rf.read_jsonl(quiet.trace_path(root, "timing")))
    assert timing == rf.timing_subset(lines, 300, s.seed) and len(timing) == 6
    before = quiet.trace_path(root, "timing").stat().st_mtime_ns
    quiet.prepare(root, s, "main", rs1, rs2)  # a resume keeps the traces
    assert quiet.trace_path(root, "timing").stat().st_mtime_ns == before


@pytest.mark.parametrize("change", [{"cut": 6000}, {"token_budget": 5}, {"split": "dev"}])
def test_prepare_refuses_a_trace_with_other_settings(tmp_path, change):
    rs1, rs2, _ = exported(tmp_path, **change)
    with pytest.raises(ValueError, match="registered settings"):
        quiet.prepare(tmp_path / "run", quiet.Settings(), "main", rs1, rs2)


def test_prepare_refuses_an_rs2_of_another_rs1(tmp_path):
    rs1, rs2, lines = exported(tmp_path)
    rf.write_trace(rs1, lines[:-3])
    with pytest.raises(ValueError, match="was not drawn from"):
        quiet.prepare(tmp_path / "run", quiet.Settings(), "main", rs1, rs2)


PMSET = """\
2026-12-25 15:43:20 -0500 Assertions   \tSummary- [System: PrevIdle kDisp] Using Batt(Charge: 97)
2026-12-25 15:50:00 -0500 Notification        \tDisplay is turned off
2026-12-25 17:11:48 -0500 Assertions          \tSummary- [System: PrevIdle] Using AC(Charge: 40)
2026-12-25 18:57:35 -0500 Sleep               \tEntering Sleep state Using Batt (Charge:80%) 2 secs
"""


def test_power_readings_of_a_pmset_log_and_the_sources_of_a_run():
    readings = quiet.power_readings(PMSET)
    assert [(r["source"], r["charge"]) for r in readings] == [
        ("battery", 97),
        ("ac", 40),
        ("battery", 80),
    ]
    assert readings[1]["at"] == "2026-12-25 17:11:48 -0500"
    t = [r["t"] for r in readings]
    assert t[1] - t[0] == 5308
    assert quiet.power_window(readings, t[0] + 5, t[1] - 5) == readings[:2]
    assert quiet.power_window(readings, t[1], t[2] + 5) == readings[1:]
    # The last reading at or before the start counts, and every reading inside the run.
    assert quiet.power_during(readings, t[0] + 5, t[1] - 5) == ["battery"]
    assert quiet.power_during(readings, t[0] + 5, t[1] + 5) == ["ac", "battery"]
    assert quiet.power_during(readings, t[1], t[1] + 5) == ["ac"]
    assert quiet.power_during(readings, t[0] - 5, t[0] - 1) == []
