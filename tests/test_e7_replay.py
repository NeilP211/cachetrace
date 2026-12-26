"""E7 comparison, negative controls (oracle 11), timing fit, and the replay commands end to end
on a handwritten store with the stub engine."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cachetrace import cli
from cachetrace.config import cache_root
from cachetrace.engines import replay_format as rf
from cachetrace.engines import stub
from cachetrace.engines.mlx_oracle import TrieConfig, predict
from cachetrace.experiments import e7_replay as e7
from cachetrace.schema import Call, Message, Trajectory
from cachetrace.store import PartWriter, part_path

runner = CliRunner()


def lines_by_hand():
    a0 = list(range(1000, 1041))  # 41 tokens
    a1 = a0 + list(range(5000, 5008)) + list(range(2000, 2030))  # extends a0 + output
    b0 = list(range(1000, 1020)) + list(range(3000, 3012))  # shares 20 tokens with a0
    b1 = list(b0)  # a retry: the same 32-token prompt again
    return [
        rf.make_line("a", 0, a0, range(5000, 5008)),
        rf.make_line("a", 1, a1, range(6000, 6008)),
        rf.make_line("b", 0, b0, range(7000, 7008)),
        rf.make_line("b", 1, b1, range(7000, 7008)),
    ]


def records(lines, cached):
    return [
        rf.ReplayRecord(
            ln["session_id"],
            ln["call_id"],
            len(ln["prompt_token_ids"]),
            c,
            len(ln["prompt_token_ids"]) - c,
            0.01 + 0.001 * (len(ln["prompt_token_ids"]) - c),
            0.1,
            0,
        )
        for ln, c in zip(lines, cached, strict=True)
    ]


def test_positions_and_compare_classes():
    lines = lines_by_hand()
    assert e7.positions(lines) == ["first", "extends", "first", "extends"]
    recs = records(lines, [0, 48, 16, 33])
    c = e7.compare(lines, recs, [0, 48, 16, 31])
    assert c["calls"] == 4 and c["exact_matches"] == 3 and c["mismatches"] == 1
    assert c["mismatch_classes"] == {"engine_above_prediction:extends": 1}
    with pytest.raises(ValueError):
        e7.compare(lines[::-1], recs, [0, 0, 0, 0])


def test_preempted_calls_are_left_out_and_counted():
    lines = lines_by_hand()
    recs = records(lines, [0, 48, 16, 16])
    recs[1] = rf.ReplayRecord("a", "a:1", 78, 5, 73, None, None, 2)
    c = e7.compare(lines, recs, [0, 48, 16, 16])
    assert c["excluded_preempted"] == 1 and c["calls"] == 3 and c["mismatches"] == 0


def test_profile_check_matches_the_stub_and_every_control_disagrees():
    lines = lines_by_hand()
    rows = stub.replay(lines, block_size=16)
    # a:1 hits a:0's prompt plus output without the last output token, which is never run: 48
    # tokens = 3 blocks; b:0 hits one block of a's prefix;
    # the retry b:1 (32 tokens) may use at most (32 - 1) // 16 = 1 block, with min_prefill 0 it
    # would use 2.
    assert [r["cached_tokens"] for r in rows] == [0, 48, 16, 16]
    body = e7.check_profile(lines, rf.records_from_report(rows), e7.default_profile(), True)
    assert body["token_check"]["mismatches"] == 0
    controls = body["negative_controls"]
    assert set(controls) == set(e7.CONTROLS)
    assert {k: v["mismatches"] for k, v in controls.items()} == {
        "block_size_32": 3,
        "cache_output_false": 1,
        "min_prefill_0": 1,
        "scope_session": 1,
    }


def test_mlx_check_and_controls_on_trie_predictions():
    lines = lines_by_hand()
    cfg = TrieConfig(alloc_step=4, bytes_per_token=8)
    pred = predict(lines, cfg)
    assert [p["cached"] for p in pred] == [0, 49, 20, 31]
    rows = [
        {
            "call_id": ln["call_id"],
            "session_id": ln["session_id"],
            "prompt_tokens": len(ln["prompt_token_ids"]),
            "cached_tokens": p["cached"],
            "computed_tokens": len(ln["prompt_token_ids"]) - p["cached"],
            "ttft_s": 0.1,
            "total_s": 0.2,
            "preemptions": 0,
            "entry_nbytes": p["nbytes"],
        }
        for ln, p in zip(lines, pred, strict=True)
    ]
    body = e7.check_mlx(lines, rows, rf.records_from_report(rows), cfg, True)
    assert body["token_check"]["mismatches"] == 0
    assert body["entry_bytes_check"]["mismatches"] == 0
    assert all(v["mismatches"] > 0 for v in body["negative_controls"].values())
    rows[0]["entry_nbytes"] += 1
    assert (
        e7.check_mlx(lines, rows, rf.records_from_report(rows), cfg, False)["entry_bytes_check"][
            "mismatches"
        ]
        == 1
    )


def test_timing_fit_recovers_a_line_and_beats_the_baseline():
    rng = np.random.default_rng(0)
    recs = []
    for s in range(40):
        for k in range(5):
            prompt = int(rng.integers(500, 6000))
            prefill = int(rng.integers(1, prompt))
            recs.append(
                rf.ReplayRecord(
                    f"s{s}",
                    f"s{s}:{k}",
                    prompt,
                    prompt - prefill,
                    prefill,
                    0.05 + 0.002 * prefill,
                    None,
                    0,
                )
            )
    fit = e7.timing_fit(recs)
    assert fit["available"] and fit["provisional"]
    assert fit["prefill"]["r2_heldout"] == pytest.approx(1.0)
    assert fit["prefill"]["b_s_per_token"] == pytest.approx(0.002)
    assert fit["baseline_prompt"]["r2_heldout"] < 0.9
    assert fit["warmup_session_excluded"] == "s0"
    assert fit["calls_fit"] + fit["calls_heldout"] == 195


# ---------------------------------------------------------------- commands end to end


@pytest.fixture
def replay_store(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    (home / "tok").symlink_to(cache_root() / "tok", target_is_directory=True)
    monkeypatch.setenv("CACHETRACE_HOME", str(home))
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")
    text = " ".join(f"word{i}" for i in range(60))
    specs = [("mini_v2", "mini", f"E{k}") for k in range(2)] + [
        ("sweagent", "sweagent", "20250511_sweagent_lm_32b")
    ]
    for ds, scaffold, entry in specs:
        with PartWriter(part_path(ds, entry)) as writer:
            for i in range(4):
                msgs = [
                    Message.make("system", "You fix bugs. " + text),
                    Message.make("user", f"Task {entry} {i} " + text),
                    Message.make("assistant", f"Looking at {i}. " + text),
                    Message.make("user", "observation " + text),
                    Message.make("assistant", "Done."),
                ]
                calls = [Call(0, [0, 1], 2), Call(1, [0, 1, 2, 3], 4), Call(2, [0, 1, 2, 3], 4)]
                t = Trajectory(
                    f"{entry}-{i}",
                    ds,
                    scaffold,
                    None,
                    "swe-bench",
                    f"t{i}",
                    "m",
                    "exact",
                    msgs,
                    calls,
                    flags={"entry": entry},
                )
                writer.write(t, "dev")
    return tmp_path


def test_replay_commands_end_to_end_with_the_stub(replay_store, monkeypatch):
    monkeypatch.setattr(rf, "ELISION_MIN_CALLS", 3)
    monkeypatch.setattr(rf, "ELISION_MIN_BREAKS", 0)
    trace = replay_store / "rs1.jsonl.gz"
    r = runner.invoke(
        cli.app,
        [
            "replay-export",
            "--split",
            "dev",
            "--cut",
            "6000",
            "--token-budget",
            "900",
            "--out",
            str(trace),
        ],
    )
    assert r.exit_code == 0, r.output
    meta = json.loads(rf.meta_path(trace).read_text())
    assert meta["calls"] == sum(meta["calls_per_cell"].values()) > 0
    assert set(meta["calls_per_cell"]) <= {
        "mini_v2/mini/E0",
        "mini_v2/mini/E1",
        "sweagent/sweagent/20250511_sweagent_lm_32b",
    }
    assert meta["new_prompt_tokens"] >= 900 and meta["elision_rule"]["met"]
    lines = list(rf.read_jsonl(trace))
    assert len(lines) == meta["calls"] and all(rf.validate_line(ln) == [] for ln in lines)
    assert "lines validated against slipstream.replay/v1" in r.output
    r = runner.invoke(cli.app, ["replay-run", "--engine", "stub", "--trace", str(trace)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli.app, ["replay-compare", "--engine", "stub", "--trace", str(trace)])
    assert r.exit_code == 0, r.output
    n = meta["calls"]
    assert f"calls: {n}, exact matches: {n}, mismatches: 0" in r.output
    doc = json.loads((replay_store / "results" / "dev" / "e7_replay_stub.json").read_text())
    assert doc["token_check"]["mismatches"] == 0 and doc["trace_meta"]["calls"] == n
    r = runner.invoke(
        cli.app,
        ["replay-compare", "--engine", "stub", "--trace", str(trace), "--negative-controls"],
    )
    doc = json.loads((replay_store / "results" / "dev" / "e7_replay_stub.json").read_text())
    counts = {k: v["mismatches"] for k, v in doc["negative_controls"].items()}
    assert set(counts) == set(e7.CONTROLS)
    assert r.exit_code == (1 if 0 in counts.values() else 0)
    for k in e7.CONTROLS:
        assert f"negative control {k}: mismatches" in r.output
    monkeypatch.setattr(sys, "argv", ["f8_engine.py", "--split", "dev", "--engine", "stub"])
    runpy.run_path(str(Path(__file__).parents[1] / "figures" / "f8_engine.py"), run_name="__main__")
    for ext in ("pdf", "png"):
        assert (replay_store / "results" / "dev" / "fig" / f"f8_engine.{ext}").stat().st_size > 1000


def test_replay_export_refuses_main_before_the_freeze(replay_store):
    r = runner.invoke(
        cli.app, ["replay-export", "--split", "main", "--out", str(replay_store / "x.jsonl.gz")]
    )
    assert r.exit_code == 2 and "FREEZE" in r.output


@pytest.fixture
def stub_replay(replay_store, monkeypatch):
    """An exported trace with its stub report: (trace, report path, summary path)."""
    monkeypatch.setattr(rf, "ELISION_MIN_CALLS", 3)
    monkeypatch.setattr(rf, "ELISION_MIN_BREAKS", 0)
    trace = replay_store / "rs1.jsonl.gz"
    for args in (
        ["replay-export", "--split", "dev", "--token-budget", "900", "--out", str(trace)],
        ["replay-run", "--engine", "stub", "--trace", str(trace)],
    ):
        r = runner.invoke(cli.app, args)
        assert r.exit_code == 0, r.output
    return trace, *cli._engine_paths(trace, "stub")


def _compare(trace):
    return runner.invoke(cli.app, ["replay-compare", "--engine", "stub", "--trace", str(trace)])


def test_compare_predicts_with_the_cache_limit_of_the_run(stub_replay):
    from cachetrace.engines import stub

    trace, report, summary = stub_replay
    lines = list(rf.read_jsonl(trace))
    unlimited = [r["cached_tokens"] for r in rf.read_jsonl(report)]
    rows = stub.replay(lines, cache_blocks=4)
    assert [r["cached_tokens"] for r in rows] != unlimited
    report.write_text("".join(json.dumps(r) + "\n" for r in rows))
    doc = json.loads(summary.read_text())
    doc["config"]["cache_blocks"] = 4
    summary.write_text(json.dumps(doc))
    r = _compare(trace)
    assert r.exit_code == 0 and "mismatches: 0" in r.output, r.output


@pytest.mark.parametrize(
    "change",
    [{"finish_reason": "error", "error": "out of memory"}, {"output_tokens": 0}, {"ttft_s": None}],
)
def test_compare_refuses_failed_or_short_calls(stub_replay, replay_store, change):
    trace, report, _ = stub_replay
    rows = list(rf.read_jsonl(report))
    rows[-1].update(change)
    report.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = _compare(trace)
    assert r.exit_code == 1 and "1 failed or incomplete call" in r.output, r.output
    assert not (replay_store / "results" / "dev" / "e7_replay_stub.json").exists()


def test_failed_rerun_leaves_no_old_report(stub_replay, monkeypatch):
    from cachetrace.engines import stub

    trace, report, summary = stub_replay

    def die(*a, **k):
        raise RuntimeError("engine died")

    monkeypatch.setattr(stub, "replay", die)
    r = runner.invoke(cli.app, ["replay-run", "--engine", "stub", "--trace", str(trace)])
    assert r.exit_code != 0
    assert not report.exists() and not summary.exists()


def test_simulated_times_are_labelled_in_the_fit(stub_replay, replay_store):
    trace, _, _ = stub_replay
    r = _compare(trace)
    assert r.exit_code == 0, r.output
    doc = json.loads((replay_store / "results" / "dev" / "e7_replay_stub.json").read_text())
    assert doc["timing_fit"]["simulated"] is True


# ---------------------------------------------------------------- timing protocol and result file


def protocol_lines(sessions=40, calls=5):
    out = []
    for s in range(sessions):
        prompt = list(range(1000 * s, 1000 * s + 100 + 7 * s))
        for k in range(calls):
            out.append(rf.make_line(f"s{s}", k, prompt, [1, 2, 3, 4, 5, 6, 7, 8]))
            prompt = prompt + [1, 2, 3, 4, 5, 6, 7, 8] + [9] * (20 + 13 * ((s * k) % 7))
    return out


def protocol_rows(lines, cached, noise, a=0.05, b=0.001, simulated=False):
    return [
        {
            "call_id": ln["call_id"],
            "session_id": ln["session_id"],
            "prompt_tokens": len(ln["prompt_token_ids"]),
            "cached_tokens": c,
            "computed_tokens": len(ln["prompt_token_ids"]) - c,
            "output_tokens": 8,
            "arrival_s": 0.0,
            "queue_s": 0.0,
            "ttft_s": a + b * (len(ln["prompt_token_ids"]) - c) + noise,
            "total_s": 1.0,
            "finish_reason": "forced",
            "preemptions": 0,
            "error": None,
            "simulated": simulated,
        }
        for ln, c in zip(lines, cached, strict=True)
    ]


def test_protocol_timing_uses_the_median_of_the_repetitions():
    lines = protocol_lines()
    cached = e7.predict_profile(lines, e7.default_profile())
    zero = [0] * len(lines)
    # One repetition is off by a constant that would move every intercept if it were averaged.
    on = [protocol_rows(lines, cached, n) for n in (0.0, 0.002, 5.0)]
    off = [protocol_rows(lines, zero, n) for n in (0.0, 0.002, 5.0)]
    t = e7.protocol_timing(lines, off, on)
    fit = t["fits"]["cache_on"]
    assert fit["prefill"]["r2_heldout"] == pytest.approx(1.0)
    assert fit["prefill"]["b_s_per_token"] == pytest.approx(0.001)
    assert fit["prefill"]["a_s"] == pytest.approx(0.052)
    assert fit["baseline_prompt"]["r2_heldout"] < fit["prefill"]["r2_heldout"]
    assert t["warmup_session_excluded"] == "s0" and t["repetitions"] == 3
    assert t["calls"] == len(lines) - 5
    sv = t["saving"]
    assert sv["calls"] > 0 and sv["ratio_predicted_to_measured"] == pytest.approx(1.0)
    assert t["spread"]["cache_on"]["max"] > 1 and t["cached_tokens_differ_between_reps"] == 0
    assert t["h5"] == {"r2_at_least_0.95": True, "beats_baseline": True, "r2_below_0.8": False}
    moved = [dict(r) for r in on[1]]
    moved[7]["cached_tokens"] += 16
    assert (
        e7.protocol_timing(lines, off, [on[0], moved, on[2]])["cached_tokens_differ_between_reps"]
        == 1
    )


def test_bracket_by_hand():
    p = list(range(40))
    lines = [
        {**rf.make_line("a", 0, p, [1, 2]), "arrival_s": 0.0},
        {**rf.make_line("b", 0, p, [1, 2]), "arrival_s": 1.0},  # a is still running
        {**rf.make_line("c", 0, p, [1, 2]), "arrival_s": 9.0},
    ]

    def rows(cached):
        out = protocol_rows(lines, cached, 0.0)
        for r, ln in zip(out, lines, strict=True):
            r.update(arrival_s=ln["arrival_s"], output_tokens=2, total_s=4.0)
        return out

    summary = {"config": {"block_size": 16, "cache_blocks": None, "kv_blocks": 100}}
    # done: 0, 0, 32. arrive: 0, 32, 32.
    b = e7.check_bracket(lines, rows([0, 16, 32]), summary)
    assert (b["inside"], b["below"], b["above"], b["exact_done"], b["exact_arrive"]) == (
        3,
        0,
        0,
        2,
        2,
    )
    b = e7.check_bracket(lines, rows([16, 0, 16]), summary)
    assert (b["inside"], b["below"], b["above"]) == (1, 1, 1)
    pre = rows([0, 0, 0])
    pre[2]["preemptions"] = 1
    b = e7.check_bracket(lines, pre, summary)
    assert b["calls"] == 2 and b["excluded_preempted"] == 1 and b["share_inside"] == 1.0
    assert "inside the publish bracket 2 of 2" in e7.bracket_line("none", None, b)
    bad = rows([0, 0, 32])
    bad[1]["finish_reason"] = "error"
    with pytest.raises(ValueError, match="failed or incomplete"):
        e7.check_bracket(lines, bad, summary)


@pytest.fixture
def quiet_dir(tmp_path):
    """A finished quiet-run directory with scripted reports; returns (root, settings)."""
    from cachetrace.engines import quiet

    s = quiet.Settings()
    lines = protocol_lines(sessions=12)
    fleet = [{**ln, "arrival_s": float(i)} for i, ln in enumerate(lines)]
    limits = {"none": None, "0.5W": 60, "0.25W": 30}
    for name, ls in (("rs1", lines), ("timing", lines), ("rs2", fleet)):
        path = quiet.trace_path(tmp_path, name)
        rf.write_trace(path, ls)
        meta = {"set": name, "split": "main", "seed": 1, "cut": 12000, "token_budget": 5}
        meta |= {"calls": len(ls), "fleet": {"cache_limits_blocks": limits}}
        rf.meta_path(path).write_text(json.dumps(meta))
    quiet.check_settings(tmp_path, s)
    for run in quiet.plan(s, limits):
        ls = fleet if run["trace"] == "rs2" else lines
        folder = tmp_path / "runs" / run["id"]
        folder.mkdir(parents=True)
        off = run["cache"] == "off"
        if run["engine"] == "mlx":
            cfg = {**TrieConfig(max_bytes=s.mlx_max_bytes).__dict__}
            pred = predict(ls, TrieConfig(**cfg))
            cached = [0 if off else p["cached"] for p in pred]
        else:
            cfg = {"block_size": 16, "kv_blocks": s.pool_blocks, "evict": "none" if off else "lru"}
            cfg["cache_blocks"] = run["cache_blocks"]
            prof = e7.default_profile(16, run["cache_blocks"], s.pool_blocks)
            cached = [0] * len(ls) if off else e7.predict_profile(ls, prof)
        rows = protocol_rows(ls, cached, 0.0)
        for i, r in enumerate(rows):
            r["arrival_s"], r["total_s"] = float(i), 0.5
            if run["engine"] == "mlx":
                r["entry_nbytes"] = 0 if off else pred[i]["nbytes"]
        summary = {"config": cfg, "cache": run["cache"], "git_sha": "abc"}
        (folder / "run.report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "run.summary.json").write_text(json.dumps(summary))
        rec = {**run, "ok": True, "gate_ok": True, "attempts": 1, "waited_s": 0, "nice": 0}
        rec |= {"load_before": [1.2, 1, 1], "load_after": [1.9, 1, 1], "wall_s": 9.0}
        rec |= {"simulated": False}
        (folder / "record.json").write_text(json.dumps(rec))
    return tmp_path, s


def edit(path, **change):
    doc = json.loads(path.read_text())
    doc.update(change)
    path.write_text(json.dumps(doc))


def test_a_clean_quiet_run_gives_a_result_that_is_not_provisional(quiet_dir):
    root, s = quiet_dir
    doc = e7.build_result(root, s, "main")
    assert doc["problems"] == [] and doc["valid"] is True
    assert doc["provisional"] is False and doc["simulated"] is False
    assert doc["load"]["max_before_timed"] == 1.2 and doc["load"]["max_after_timed"] == 1.9
    for engine in ("mlx", "slipstream"):
        e = doc["engines"][engine]
        assert e["token_check"]["mismatches"] == 0
        assert set(e["negative_controls"]) == set(e7.CONTROLS)
        assert e["timing"]["fits"]["cache_on"]["prefill"]["r2_heldout"] == pytest.approx(1.0)
    assert [x["limit"] for x in doc["rs2"]] == ["none", "0.5W", "0.25W"]
    assert all(x["share_inside"] == 1.0 for x in doc["rs2"])
    assert len(doc["runs"]) == 17
    # The same run on the dev split is a rehearsal and stays provisional.
    assert e7.build_result(root, s, "dev")["provisional"] is True


@pytest.mark.parametrize(
    "run_id, change, reason",
    [
        ("mlx-timing-on-2", {"gate_ok": False}, "load gate"),
        ("mlx-timing-on-2", {"load_before": [2.4, 1, 1]}, "load gate"),
        ("slipstream-rs1", {"simulated": True}, "simulated"),
        ("mlx-timing-off-1", {"nice": 5}, "nice 5"),
    ],
)
def test_a_bad_record_keeps_the_result_provisional(quiet_dir, run_id, change, reason):
    root, s = quiet_dir
    edit(root / "runs" / run_id / "record.json", **change)
    doc = e7.build_result(root, s, "main")
    assert doc["provisional"] is True and doc["valid"] is False
    assert any(reason in p and run_id in p for p in doc["problems"])


def test_a_missing_failed_or_mixed_run_is_refused_or_named(quiet_dir):
    root, s = quiet_dir
    edit(root / "runs" / "slipstream-rs1" / "run.summary.json", git_sha="other")
    assert any("slipstream commits" in p for p in e7.build_result(root, s, "main")["problems"])
    rep = root / "runs" / "mlx-timing-off-1" / "run.report.jsonl"
    rows = [json.loads(x) for x in rep.read_text().splitlines()]
    rows[3]["output_tokens"] = 1
    rep.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="mlx-timing-off-1: 1 failed or incomplete"):
        e7.build_result(root, s, "main")
    (root / "runs" / "mlx-timing-off-1" / "record.json").unlink()
    with pytest.raises(ValueError, match="mlx-timing-off-1 has no record"):
        e7.build_result(root, s, "main")


def test_token_runs_on_another_slipstream_commit_need_identical_engine_source(quiet_dir):
    root, s = quiet_dir
    edit(root / "runs" / "slipstream-rs1" / "run.summary.json", git_sha="other")
    source = {"abc": {"src": "1"}, "other": {"src": "1"}}
    doc = e7.build_result(root, s, "main", engine_source=source.get)
    assert doc["problems"] == [] and doc["provisional"] is False
    assert doc["slipstream_commit"] == ["abc", "other"] and doc["slipstream_source"] == source
    assert {r["id"]: r["slipstream_commit"] for r in doc["runs"]}["slipstream-rs1"] == "other"
    source["other"] = {"src": "2"}
    doc = e7.build_result(root, s, "main", engine_source=source.get)
    assert doc["provisional"] is True and any("slipstream commits" in p for p in doc["problems"])
    # The timed runs share one commit whatever the source says.
    source["other"] = source["abc"]
    edit(root / "runs" / "slipstream-timing-on-2" / "run.summary.json", git_sha="other")
    doc = e7.build_result(root, s, "main", engine_source=source.get)
    assert doc["provisional"] is True and any("timed runs" in p for p in doc["problems"])


def test_engine_source_reads_git_object_ids(tmp_path):
    import subprocess

    from cachetrace.engines import slipstream

    def git(*args):
        cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
        out = subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
        return out.stdout.strip()

    (tmp_path / "src").mkdir()
    for name in ("src/engine.py", "pyproject.toml", "uv.lock", "models.toml", "README.md"):
        (tmp_path / name).write_text(name)
    git("init", "-q")
    commits = []
    for change in ("README.md", "README.md", "src/engine.py"):
        (tmp_path / change).write_text(f"{change} {len(commits)}")
        git("add", "-A")
        git("commit", "-qm", "x")
        commits.append(git("rev-parse", "HEAD"))
    a, b, c = (slipstream.engine_source(tmp_path, x) for x in commits)
    assert set(a) == {"src", "pyproject.toml", "uv.lock", "models.toml"}
    assert a == b and a != c


def test_the_power_source_of_the_timed_runs_goes_into_the_result(quiet_dir):
    root, s = quiet_dir
    assert e7.build_result(root, s, "main")["engines"]["mlx"]["timing"]["power"] is None
    for i, rec in enumerate(sorted((root / "runs").glob("*/record.json"))):
        engine = rec.parent.name.split("-")[0]
        edit(rec, started=1_798_231_400.0 + 20 * i + (0 if engine == "mlx" else 7200))
    (root / "power.log").write_text(
        "2026-12-25 15:43:20 -0500 Assertions Summary Using Batt(Charge: 97)\n"
        "2026-12-25 17:11:48 -0500 Assertions Summary Using AC(Charge: 40)\n"
    )
    doc = e7.build_result(root, s, "main")
    assert doc["engines"]["mlx"]["timing"]["power"] == "battery"
    assert doc["engines"]["slipstream"]["timing"]["power"] == "ac"
    assert [r["charge"] for r in doc["power_readings"]] == [97, 40]


@pytest.fixture
def built(quiet_dir, tmp_path, monkeypatch):
    """The scripted quiet run as a dev result file; returns its path."""
    root, s = quiet_dir
    results = tmp_path / "results"
    (results / "dev").mkdir(parents=True)
    path = results / "dev" / "e7_replay.json"
    cli.write_compact_json(path, e7.build_result(root, s, "dev"))
    monkeypatch.setattr(cli, "RESULTS_DIR", results)
    return path


@pytest.mark.parametrize(
    "change, status",
    [
        ({"provisional": False}, "measured"),
        ({}, "provisional"),
        ({"valid": False, "problems": ["r1: did not pass the load gate"]}, "invalid provisional"),
        ({"simulated": True}, "simulated provisional"),
    ],
)
def test_t5_and_f8_carry_the_flags_of_the_result(built, monkeypatch, change, status):
    edit(built, **change)
    path = str(Path(__file__).parents[1] / "tools" / "make_tables.py")
    text = runpy.run_path(path)["t5"]("dev")
    engine_rows = [x for x in text.splitlines() if x.startswith(("mlx &", "slipstream &"))]
    assert len(engine_rows) == 2 and all(x.endswith(f"& {status} \\\\") for x in engine_rows)
    assert "mlx & 60 & 60 & 0 &" in text and "pool only & 60 & 60 & 0 & 0 & 0" in text
    assert ("% Problem: r1" in text) == ("problems" in change)
    doc = json.loads(built.read_text())
    f8 = runpy.run_path(str(Path(__file__).parents[1] / "figures" / "f8_engine.py"))
    note = f8["plot_quiet"](doc).texts[0].get_text()
    assert note.endswith("not recorded" if status == "measured" else status.upper().split()[-1])
    assert ("PROVISIONAL" in note) == ("provisional" in status)


def test_t5_and_f8_name_the_power_source_of_the_timed_runs(built):
    tools, figures = Path(__file__).parents[1] / "tools", Path(__file__).parents[1] / "figures"
    t5 = runpy.run_path(str(tools / "make_tables.py"))["t5"]
    plot_quiet = runpy.run_path(str(figures / "f8_engine.py"))["plot_quiet"]
    assert t5("dev").count("& not recorded &") == 2
    doc = json.loads(built.read_text())
    doc["engines"]["mlx"]["timing"]["power"] = "battery"
    doc["engines"]["slipstream"]["timing"]["power"] = "ac"
    cli.write_compact_json(built, doc)
    rows = [x for x in t5("dev").splitlines() if x.startswith(("mlx &", "slipstream &"))]
    assert "& battery &" in rows[0] and "& ac &" in rows[1]
    note = plot_quiet(doc).texts[0].get_text()
    assert "power during the timed runs: mlx battery, slipstream ac" in note


def test_f8_of_the_quiet_run_is_written(built, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["f8_engine.py", "--split", "dev"])
    runpy.run_path(str(Path(__file__).parents[1] / "figures" / "f8_engine.py"), run_name="__main__")
    assert (built.parent / "fig" / "f8_engine.pdf").stat().st_size > 1000
