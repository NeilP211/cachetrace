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
