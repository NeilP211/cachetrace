"""The timing follow-up (docs/followup_timing.md): conditions read from the power log, frozen
settings, trace and engine, and a result that stands next to the registered one."""

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from test_e7_replay import protocol_lines, protocol_rows

from cachetrace.engines import followup, quiet
from cachetrace.engines import replay_format as rf
from cachetrace.experiments import e7_replay as e7

ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-27"
LOG = f"""\
{DAY} 01:00:00 -0500 Assertions          \tSummary- [System: PrevIdle] Using AC(Charge: 100)
{DAY} 01:05:00 -0500 Assertions          \tPID 9(app) Created NoDisplaySleep "Video Wake Lock" 00:00
{DAY} 01:06:00 -0500 Notification        \tDisplay is turned off
{DAY} 02:00:00 -0500 Assertions          \tSummary- [System: PrevIdle] Using Batt(Charge: 99)
{DAY} 03:00:00 -0500 Assertions          \tSummary- [System: PrevIdle] Using AC(Charge: 97)
{DAY} 04:00:00 -0500 Sleep               \tSleep due to 'Clamshell Sleep' Using AC(Charge: 98)
{DAY} 04:10:00 -0500 Wake Requests       \t[*process=dasd request=SleepService deltaSecs=1075]
{DAY} 04:20:00 -0500 DarkWake            \tDarkWake from Deep Idle Using AC (Charge:98%)
{DAY} 04:30:00 -0500 Wake                \tDarkWake to FullWake Using AC (Charge:98%)
{DAY} 04:30:00 -0500 Assertions          \tPID 1 Created UserIsActive "powermanagement.lidopen"
{DAY} 04:40:00 -0500 Assertions          \tPID 1 TimedOut UserIsActive "powermanagement.lidopen"
"""
GOOD = {"source": "ac", "charge": 100, "lid_closed": False, "low_power_mode": False, "idle_s": 9e3}


def at(clock):
    return datetime.strptime(f"{DAY} {clock} -0500", "%Y-%m-%d %H:%M:%S %z").timestamp()


def test_power_events_are_sleep_wake_and_lid_lines_only():
    assert [(e["kind"], e["at"][11:16]) for e in followup.power_events(LOG)] == [
        ("sleep", "04:00"),
        ("lid closed", "04:00"),
        ("darkwake", "04:20"),
        ("wake", "04:30"),
        ("lid open", "04:30"),
    ]


@pytest.mark.parametrize(
    "start, end, problem",
    [
        ("01:01:00", "01:20:00", None),
        ("01:50:00", "02:10:00", "power log: on battery at 02:00:00"),
        ("02:10:00", "02:20:00", "power log: on battery at 02:00:00"),  # last line before it
        ("03:00:00", "03:20:00", None),
        ("03:50:00", "04:05:00", "power log: sleep at 04:00:00"),
        ("04:15:00", "04:25:00", "power log: darkwake at 04:20:00"),
        ("04:25:00", "04:35:00", "power log: lid open at 04:30:00"),
        ("04:35:00", "04:45:00", None),
        ("00:10:00", "00:20:00", "power log: no reading at or before the run"),
    ],
)
def test_a_run_is_judged_on_the_lines_of_its_own_time(start, end, problem):
    m = followup.Machine(read=lambda: dict(GOOD), log=lambda: LOG)
    assert m.blocked() is None
    got = m.check(at(start), at(end))
    assert got["ok"] is (problem is None)
    assert problem is None or problem in got["problems"]


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"source": "battery"}, "on battery"),
        ({"lid_closed": True}, "lid closed"),
        ({"low_power_mode": True}, "Low Power Mode on"),
    ],
)
def test_the_direct_reading_blocks_a_run_before_it_and_breaks_it_after_it(change, problem):
    states = [{**GOOD, **change}, dict(GOOD), {**GOOD, **change}]
    m = followup.Machine(read=lambda: states.pop(0), log=lambda: LOG)
    assert problem in m.blocked()
    assert m.blocked() is None
    got = m.check(at("01:01:00"), at("01:20:00"))
    assert not got["ok"] and got["problems"] == [f"after the run: {problem}"]


def test_input_during_a_run_is_recorded_and_does_not_break_it():
    states = [dict(GOOD), {**GOOD, "idle_s": 30.0}, dict(GOOD), {**GOOD, "idle_s": 1201.0}]
    m = followup.Machine(read=lambda: states.pop(0), log=lambda: LOG)
    for expected in (True, False):
        m.blocked()
        got = m.check(at("01:00:00"), at("01:20:00"))
        assert got["ok"] and got["input_during_run"] is expected


def test_state_of_the_machine_from_the_macos_tools():
    batt = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t63%; discharging;\n"
    lid = '      "AppleClamshellState" = Yes\n'
    got = followup.parse_state(
        batt, " lowpowermode         1\n", lid, '  "HIDIdleTime" = 2500000000\n'
    )
    assert got == {
        "source": "battery",
        "charge": 63,
        "lid_closed": True,
        "low_power_mode": True,
        "idle_s": 2.5,
    }


def test_the_runs_are_the_12_timed_ones_of_the_registered_plan_in_its_order():
    doc = json.loads((ROOT / "results/main/e7_replay.json").read_text())
    s = quiet.Settings()
    assert followup.timed_runs(s) == [
        {k: r[k] for k in ("id", "engine", "trace", "cache", "cache_blocks", "timed")}
        for r in doc["runs"]
        if r["timed"]
    ]
    assert doc["settings"] == s.__dict__


# ---------------------------------------------------------------- a whole follow-up directory


def git(folder, *args):
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def world(tmp_path):
    """A registered run directory with its result, a small slipstream repository with a later
    commit, and a finished follow-up directory."""
    ss = tmp_path / "ss"
    (ss / "src").mkdir(parents=True)
    git(ss, "init", "-q")
    for name in ("src/engine.py", "pyproject.toml", "uv.lock", "models.toml"):
        (ss / name).write_text("1\n")
    git(ss, "add", ".")
    git(ss, "commit", "-qm", "one")
    commit = git(ss, "rev-parse", "HEAD")
    (ss / "src/engine.py").write_text("2\n")
    git(ss, "commit", "-qam", "two")

    s = quiet.Settings()
    lines = protocol_lines(sessions=12)
    reg = tmp_path / "quiet"
    reg.mkdir()
    trace = quiet.trace_path(reg, "timing")
    rf.write_trace(trace, lines)
    meta = {"set": "timing", "split": "main", "calls": len(lines), "session_trajectories": {}}
    rf.meta_path(trace).write_text(json.dumps(meta))
    quiet.check_settings(reg, s)

    cached = {e: e7.predict_profile(lines, e7.default_profile()) for e in quiet.ENGINES}
    versions = {"mlx_version": "1", "mlx_lm_version": "2"}
    engines = {}
    for e in quiet.ENGINES:
        off = [protocol_rows(lines, [0] * len(lines), 0.0, b=0.002)] * 3
        on = [protocol_rows(lines, cached[e], 0.0, b=0.002)] * 3
        timing = {**e7.protocol_timing(lines, off, on), "power": "battery"}
        engines[e] = {"timing": timing, "summary": dict(versions) if e == "mlx" else {}}
    runs = [{**r, "slipstream_commit": commit} for r in followup.timed_runs(s)]
    registered = {
        "split": "main",
        "settings": s.__dict__,
        "sets": {"timing": {"sha256": e7.sha256(trace)}},
        "engines": engines,
        "runs": runs,
        "slipstream_source": None,
    }
    result = tmp_path / "e7_replay.json"
    result.write_text(json.dumps(registered))

    root = tmp_path / "followup"
    design = {"file": "docs/x.md", "commit": "c", "committed_at": 1000.0}
    followup.prepare(root, reg, result, ss, sync=False, design=design)
    for r in followup.timed_runs(s):
        folder = root / "runs" / r["id"]
        folder.mkdir(parents=True)
        use = [0] * len(lines) if r["cache"] == "off" else cached[r["engine"]]
        rows = protocol_rows(lines, use, 0.0)
        (folder / "run.report.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        summary = dict(versions) if r["engine"] == "mlx" else {"git_sha": commit}
        (folder / "run.summary.json").write_text(json.dumps(summary))
        attempt = {
            "started": 2000.0,
            "wall_s": 9.0,
            "load_before": [1.2, 1, 1],
            "load_after": [1.9, 1, 1],
            "machine": {"ok": True, "problems": [], "input_during_run": False, "events": []},
        }
        rec = {**r, **attempt, "ok": True, "gate_ok": True, "attempts": 1, "waited_s": 0}
        rec |= {"nice": 0, "cpu_s": 1.0, "simulated": False, "history": [attempt]}
        (folder / "record.json").write_text(json.dumps(rec))
    return {"root": root, "reg": reg, "result": result, "ss": ss, "commit": commit}


def test_prepare_keeps_settings_and_trace_byte_for_byte_and_checks_out_the_registered_engine(world):
    root, reg = world["root"], world["reg"]
    for name in ("settings.json", "timing.jsonl.gz", "timing.jsonl.gz.meta.json"):
        assert (root / name).read_bytes() == (reg / name).read_bytes()
    engine = followup.engine_dir(root)
    assert git(engine, "rev-parse", "HEAD") == world["commit"]
    assert (engine / "src/engine.py").read_text() == "1\n"
    # A second start finds everything in place and changes nothing.
    before = (root / "timing.jsonl.gz").stat().st_mtime_ns
    followup.prepare(root, reg, world["result"], None, sync=False)
    assert (root / "timing.jsonl.gz").stat().st_mtime_ns == before


def test_prepare_refuses_an_engine_checkout_that_was_changed(world):
    (followup.engine_dir(world["root"]) / "src/engine.py").write_text("3\n")
    with pytest.raises(ValueError, match="changed files"):
        followup.prepare(world["root"], world["reg"], world["result"], None, sync=False)


def test_prepare_refuses_a_trace_that_is_not_the_registered_one(world):
    doc = json.loads(world["result"].read_text())
    doc["sets"]["timing"]["sha256"] = "0"
    world["result"].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="registered timing trace"):
        followup.prepare(world["root"], world["reg"], world["result"], None, sync=False)


def test_a_clean_run_gives_a_labelled_result_next_to_the_registered_numbers(world):
    before = world["result"].read_bytes()
    doc = followup.build(world["root"], world["result"])
    assert world["result"].read_bytes() == before
    assert doc["follow_up"] is True and doc["experiment"] == "e7_followup_timing"
    assert doc["problems"] == [] and doc["valid"] and not doc["provisional"]
    assert "stays failed" in doc["registered_verdict"]
    reg = json.loads(before)
    for e, body in doc["engines"].items():
        fits = body["timing"]["fits"]["cache_on"]
        assert fits["prefill"]["r2_heldout"] == pytest.approx(1.0)
        want = reg["engines"][e]["timing"]["fits"]["cache_on"]["prefill"]["r2_heldout"]
        assert body["registered"]["r2_heldout"] == want
        assert body["registered"]["power"] == "battery"
        assert body["ttft_over_registered"]["cache_off"] < 0.6  # slope 0.001 against 0.002
        assert "h5" not in body["timing"]
        assert body["criterion"] == {
            "r2_at_least_0.95": True,
            "beats_baseline": True,
            "r2_below_0.8": False,
            "met": True,
        }
    assert doc["criterion_met_by"] == ["mlx", "slipstream"] and doc["criterion_met"] is True
    assert len(doc["runs"]) == 12 and doc["runs"][0]["history"][0]["machine"]["ok"]


@pytest.mark.parametrize(
    "file, change, reason, valid",
    [
        ("record.json", {"gate_ok": False}, "broke a condition", True),
        ("record.json", {"nice": 5}, "nice 5", True),
        ("record.json", {"simulated": True}, "simulated", False),
        ("run.summary.json", {"git_sha": "other"}, "slipstream commit", False),
    ],
)
def test_a_marked_run_keeps_the_result_provisional(world, file, change, reason, valid):
    path = world["root"] / "runs" / "slipstream-timing-on-2" / file
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    doc = followup.build(world["root"], world["result"])
    assert doc["provisional"] and doc["valid"] is valid
    assert any("slipstream-timing-on-2" in p and reason in p for p in doc["problems"])
    assert doc["criterion_met"] is None  # nothing is stated on a marked result


def test_other_cached_tokens_or_library_versions_make_the_result_invalid(world):
    folder = world["root"] / "runs" / "mlx-timing-on-1"
    rows = [json.loads(x) for x in (folder / "run.report.jsonl").read_text().splitlines()]
    rows[3]["cached_tokens"] += 16
    rows[3]["computed_tokens"] -= 16
    (folder / "run.report.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (folder / "run.summary.json").write_text(json.dumps({"mlx_version": "9"}))
    doc = followup.build(world["root"], world["result"])
    assert not doc["valid"]
    assert any("prefill tokens differ from the registered run" in p for p in doc["problems"])
    assert any("mlx_version" in p for p in doc["problems"])


def test_a_run_before_its_design_was_committed_is_named(world):
    path = world["root"] / "design.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "committed_at": 5000.0}))
    doc = followup.build(world["root"], world["result"])
    assert any("before its design" in p for p in doc["problems"]) and not doc["valid"]


def test_an_unfinished_run_has_no_result(world):
    (world["root"] / "runs" / "mlx-timing-on-3" / "record.json").unlink()
    with pytest.raises(ValueError, match="mlx-timing-on-3 has no record"):
        followup.build(world["root"], world["result"])


def test_status_ends_with_complete_only_when_all_runs_are_done(world, capsys):
    followup.print_status(world["root"])
    assert capsys.readouterr().out.splitlines()[-1] == "complete"
    (world["root"] / "runs" / "mlx-timing-on-3" / "record.json").unlink()
    followup.print_status(world["root"])
    out = capsys.readouterr().out
    assert "complete" not in out and "11 of 12" in out


def test_the_design_must_be_committed_and_unchanged(tmp_path):
    git(tmp_path, "init", "-q")
    doc = tmp_path / "d.md"
    doc.write_text("a\n")
    with pytest.raises(ValueError, match="not committed"):
        followup.design_commit(tmp_path, "d.md")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "d")
    got = followup.design_commit(tmp_path, "d.md")
    assert got["commit"] == git(tmp_path, "rev-parse", "HEAD") and got["committed_at"] > 0
    doc.write_text("b\n")
    with pytest.raises(ValueError, match="uncommitted changes"):
        followup.design_commit(tmp_path, "d.md")


# ---------------------------------------------------------------- the committed result


def committed(name):
    return json.loads((ROOT / "results/main" / name).read_text(encoding="utf-8"))


def report_rows(doc):
    """The table rows of docs/engines.md, from the result file."""
    new = {e: followup._registered_numbers(x["timing"]) for e, x in doc["engines"].items()}
    old = {e: x["registered"] for e, x in doc["engines"].items()}

    def row(name, get, fmt=".4f"):
        cells = [f"{get(x[e]):{fmt}}" for e in quiet.ENGINES for x in (old, new)]
        return f"| {name} | " + " | ".join(cells) + " |"

    rows = [
        row("Held-out R^2, prefill tokens", lambda x: x["r2_heldout"]),
        row("Held-out MAPE", lambda x: x["mape_heldout"]),
        row("Baseline R^2, prompt tokens", lambda x: x["r2_baseline_prompt"]),
        row("Slope, ms per token", lambda x: 1000 * x["b_s_per_token"]),
        row("Predicted over measured saving", lambda x: x["saving_ratio_predicted_to_measured"]),
        row("Median spread of 3 repetitions, cache off", lambda x: x["spread_median"]["cache_off"]),
        row("Median spread of 3 repetitions, cache on", lambda x: x["spread_median"]["cache_on"]),
    ]
    for c in ("off", "on"):
        ratios = [
            f"1 | {x['ttft_over_registered'][f'cache_{c}']:.4f}" for x in doc["engines"].values()
        ]
        rows.append(f"| Median TTFT over registered, cache {c} | {' | '.join(ratios)} |")
    for r in doc["runs"]:
        m = r["history"][-1]["machine"]
        sources = [m["before"]["source"], *(x["source"] for x in m["readings"])]
        power = "AC" if {*sources, m["after"]["source"]} == {"ac"} else "NOT AC"
        lid = "closed" if m["before"]["lid_closed"] or m["after"]["lid_closed"] else "open"
        start = datetime.fromtimestamp(r["started"], timezone(timedelta(hours=-5)))
        rows.append(
            f"| {r['id'].replace('-timing-', ' ')} | {start:%H:%M} | {power} | {lid} | "
            f"{len(m['events']) or 'none'} | {r['load_before'][0]:.2f}, {r['load_after'][0]:.2f} | "
            f"{'yes' if m['input_during_run'] else 'no'} | {r['attempts']} |"
        )
    return rows


def test_the_committed_follow_up_leaves_the_registered_numbers_and_verdict_alone():
    doc, registered = committed("e7_followup_timing.json"), committed("e7_replay.json")
    assert doc["follow_up"] and doc["valid"] and not doc["provisional"] and not doc["problems"]
    assert "It stays failed" in doc["registered_verdict"]
    assert doc["settings"] == registered["settings"]
    assert doc["sets"]["timing"]["sha256"] == registered["sets"]["timing"]["sha256"]
    for e, x in doc["engines"].items():
        old, new = registered["engines"][e]["timing"], x["timing"]
        assert x["registered"] == followup._registered_numbers(old)
        for key in ("prompt", "prefill", "heldout", "warmup"):  # same calls, same held-out split
            assert new["per_call"][key] == old["per_call"][key]


def test_the_report_states_the_numbers_of_the_committed_follow_up():
    doc = committed("e7_followup_timing.json")
    report = (ROOT / "docs/engines.md").read_text(encoding="utf-8").splitlines()
    assert [r for r in report_rows(doc) if r not in report] == []
