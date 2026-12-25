"""Replay trace format, the stub engine (oracle 9) and the slipstream adapter."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from cachetrace.engines import replay_format as rf
from cachetrace.engines import slipstream as ss
from cachetrace.engines import stub
from cachetrace.sim import cache as fast
from cachetrace.sim.profile import SLIPSTREAM, Request


def line(session, idx, prompt, output):
    return rf.make_line(session, idx, prompt, output)


def handwritten():
    p0 = list(range(1, 21))
    p1 = p0 + [100, 101, 7, 7, 7, 7, 7, 7]
    return [
        line("a", 0, p0, [100, 101]),
        line("a", 1, p1, [9, 9, 9]),
        line("b", 0, list(range(1, 9)) + [50, 51, 52], [1]),
        line("b", 3, list(range(1, 9)) + [50, 51, 52, 1, 60], [2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ]


# ---------------------------------------------------------------- format


def test_make_line_writes_exactly_the_section_9_keys():
    ln = line("s-1", 4, np.array([3, 4, 5]), list(range(12)))
    assert ln == {
        "session_id": "s-1",
        "call_id": "s-1:4",
        "prompt_token_ids": [3, 4, 5],
        "max_new_tokens": 8,
        "tokenizer": "Qwen/Qwen3-0.6B",
        "output_token_ids": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    assert rf.validate_line(ln) == []
    assert json.loads(json.dumps(ln)) == ln


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda d: d.pop("session_id"), "missing session_id"),
        (lambda d: d.update(prompt_token_ids=[]), "prompt_token_ids is empty"),
        (lambda d: d.update(prompt_token_ids=[1, -2]), "nonnegative int"),
        (lambda d: d.update(prompt_token_ids=[1, True]), "nonnegative int"),
        (lambda d: d.update(max_new_tokens=16), "max_new_tokens is not 8"),
        (lambda d: d.update(tokenizer="Qwen/Qwen3-8B"), "tokenizer is not"),
        (lambda d: d.update(output_token_ids=[]), "output_token_ids missing or empty"),
        (lambda d: d.update(output_token_ids=list(range(9))), "1 to 8"),
        (lambda d: d.update(call_id="other:1"), "call_id is not <session_id>"),
        (lambda d: d.update(call_id="s:x"), "call_id is not <session_id>"),
        (lambda d: d.update(arrival_s=1.0), "arrival_s present"),
        (lambda d: d.update(generated_ids=[1]), "keys outside the schema"),
    ],
)
def test_validate_line_rejects_each_departure(change, problem):
    ln = line("s", 1, [1, 2], [3])
    change(ln)
    assert any(problem in p for p in rf.validate_line(ln))


def test_arrival_is_allowed_for_open_loop_sets():
    ln = line("s", 1, [1, 2], [3])
    ln["arrival_s"] = 0.5
    assert rf.validate_line(ln, closed=False) == []


def test_trace_round_trip_gzip_and_plain(tmp_path):
    lines = handwritten()
    for name in ("t.jsonl.gz", "t.jsonl"):
        p = tmp_path / name
        assert rf.write_trace(p, lines) == 4
        assert list(rf.read_jsonl(p)) == lines
    assert rf.meta_path(tmp_path / "t.jsonl.gz").name == "t.jsonl.gz.meta.json"


def session(prompts, outputs, cell="c", sid="s", cut=6):
    thunks = [
        (i, (lambda p=p: np.array(p)), (lambda o=o: None if o is None else np.array(o)))
        for i, (p, o) in enumerate(zip(prompts, outputs, strict=True))
    ]
    return rf.cut_session(sid, sid, "ds", cell, thunks, cut=cut)


def test_cut_stops_before_the_first_long_call_and_the_first_unknown_output():
    s = session([[1, 2], [1, 2, 9, 3], [1] * 7, [1]], [[9], [5, 5], [1], [1]])
    assert s.idx == [0, 1] and s.stop == "cut"
    s = session([[1, 2], [1, 2, 9], [1, 2, 9, 4]], [[9], None, [1]])
    assert s.idx == [0] and s.stop == "unknown_output"
    s = session([[1, 2]], [list(range(20))])
    assert s.stop == "end" and s.outputs[0].tolist() == list(range(8))


def test_new_tokens_and_breaks_by_hand():
    # Call 1 extends call 0 plus its output: 2 new. Call 2 drops a token: a break, and its
    # best reference is call 1 + output (lcp 2): 3 - 2 = 1 new.
    s = session([[1, 2], [1, 2, 9, 3], [1, 2, 4]], [[9], [5], [1]])
    assert s.new_tokens() == 2 + 1 + 1
    assert s.breaks() == 1


def test_draw_order_round_robins_datasets_then_cells_and_is_seeded():
    index = {
        "sweagent": {"x/1": ["a", "b"], "x/2": ["c"]},
        "mini_v2": {"m/1": ["d", "e", "f"]},
    }
    o = rf.draw_order(index, 7)
    assert [k[0] for k in o[:4]] == ["mini_v2", "sweagent", "mini_v2", "sweagent"]
    sw = [k[1] for k in o if k[0] == "sweagent"]
    assert sw[:2] == ["x/1", "x/2"]
    assert o == rf.draw_order(index, 7)
    assert sorted(k[2] for k in o) == list("abcdef")


def test_select_stops_at_the_budget_and_redraws_for_the_elision_cell(monkeypatch):
    monkeypatch.setattr(rf, "ELISION_MIN_CALLS", 3)
    monkeypatch.setattr(rf, "ELISION_MIN_BREAKS", 1)
    sessions = {
        ("d1", "t1"): session([[1, 2, 3]], [[9]], cell="d1/x", sid="t1"),
        ("d1", "t2"): session([[4, 5, 6]], [[9]], cell="d1/x", sid="t2"),
        ("d3", "e1"): session([[1, 2], [1, 3], [1, 3, 4]], [[9], [9], [9]], cell="el", sid="e1"),
        ("d1", "t3"): session([[7] * 7], [[9]], cell="d1/x", sid="t3"),  # empty after cut
    }
    order = [("d1", "d1/x", "t3"), ("d1", "d1/x", "t1"), ("d1", "d1/x", "t2"), ("d3", "el", "e1")]
    calls = []

    def load(keys):
        calls.append(len(keys))
        return {(k[0], k[2]): sessions[(k[0], k[2])] for k in keys}

    sel = rf.select(order, load, budget=6, elision_cell=None)
    assert [s.session_id for s in sel.sessions] == ["t1", "t2"]
    assert sel.empty == {"d1/x": 1} and sel.new_tokens == 6 and not sel.redrawn
    sel = rf.select(order, load, budget=6, elision_cell="el")
    assert sel.redrawn and sel.elision["met"]
    assert [s.session_id for s in sel.sessions] == ["e1", "t1"]
    assert sel.elision == {
        "cell": "el",
        "calls": 3,
        "breaks": 1,
        "min_calls": 3,
        "min_breaks": 1,
        "met": True,
    }
    summary = rf.cell_summary(sel)
    assert summary["el"]["calls"] == 3 and summary["el"]["prefix_breaks"] == 1


# ---------------------------------------------------------------- stub (oracle 9)


def requests_of(lines):
    return [
        Request(
            session=ln["session_id"],
            idx=i,
            t_arrive=float(i),
            t_done=i + 0.5,
            n_prompt=len(ln["prompt_token_ids"]),
            tokens=tuple(ln["prompt_token_ids"] + ln["output_token_ids"]),
        )
        for i, ln in enumerate(lines)
    ]


def test_stub_cached_tokens_by_hand():
    rows = stub.replay(handwritten(), block_size=4)
    # a:0 cold. a:1 (28 tokens, limit 6 blocks) finds the 5 full blocks of a:0's prompt plus
    # output (22 tokens). b:0 shares 8 tokens with a's prompt (2 blocks). b:3 (13 tokens, limit 3
    # blocks) extends b:0 plus its output (12 tokens), but the last output token is never run,
    # so b:0 stored 11 tokens: 2 blocks.
    assert [r["cached_tokens"] for r in rows] == [0, 20, 8, 8]
    assert [r["computed_tokens"] for r in rows] == [20, 8, 3, 5]
    assert [r["output_tokens"] for r in rows] == [2, 3, 1, 8]
    assert [r["call_id"] for r in rows] == ["a:0", "a:1", "b:0", "b:3"]
    assert all(r["simulated"] and r["preemptions"] == 0 for r in rows)
    assert [r["cached_tokens"] for r in stub.replay(handwritten(), evict="none")] == [0] * 4
    session_rows = stub.replay(handwritten(), block_size=4, scope="session")
    assert [r["cached_tokens"] for r in session_rows] == [0, 20, 0, 8]


@pytest.mark.parametrize("block_size, cache_blocks", [(1, None), (4, None), (16, None), (4, 3)])
def test_stub_equals_simulate_with_the_slipstream_profile(block_size, cache_blocks):
    rng = np.random.default_rng(block_size + (cache_blocks or 0))
    lines = handwritten()
    for k in range(30):
        base = lines[rng.integers(len(lines))]["prompt_token_ids"]
        cut = int(rng.integers(1, len(base) + 1))
        tail = rng.integers(0, 4, size=int(rng.integers(0, 12))).tolist()
        lines.append(line(f"r{k % 5}", k, base[:cut] + tail, rng.integers(0, 4, size=3).tolist()))
    prof = replace(SLIPSTREAM, block_size=block_size, capacity_blocks=cache_blocks)
    want = [o.cached_tokens for o in fast.simulate(requests_of(lines), prof)]
    got = [
        r["cached_tokens"]
        for r in stub.replay(lines, block_size=block_size, cache_blocks=cache_blocks)
    ]
    assert got == want
    assert any(want)


# ---------------------------------------------------------------- slipstream adapter


def test_command_line_follows_section_9(tmp_path):
    cmd = ss.command(
        tmp_path / "t.jsonl",
        tmp_path / "r.jsonl",
        tmp_path / "s.json",
        kv_blocks=4096,
        cache_blocks=100,
        evict="none",
    )
    assert cmd[:5] == ["uv", "run", "--no-sync", "slipstream", "replay"]
    joined = " ".join(cmd)
    for part in (
        "--runner fake",
        "--model qwen3-0.6b",
        "--block-size 16",
        "--kv-blocks 4096",
        "--cache-blocks 100",
        "--evict none",
        "--timing closed",
        "--concurrency 1",
    ):
        assert part in joined
    with pytest.raises(ValueError):
        ss.command(tmp_path / "t", tmp_path / "r", tmp_path / "s", evict="fifo2")


def test_adapter_runs_against_the_stub_and_maps_the_report(tmp_path, monkeypatch):
    trace = tmp_path / "rs.jsonl.gz"
    rf.write_trace(trace, handwritten())
    monkeypatch.setenv(ss.ENV_DIR, str(tmp_path))
    exe = (sys.executable, "-m", "cachetrace.engines.stub")
    records, summary, rows = ss.run(trace, tmp_path / "work", exe=exe, block_size=4)
    assert [r.cached for r in records] == [0, 20, 8, 8]
    assert [r.prefill for r in records] == [20, 8, 3, 5]
    assert [r.session for r in records] == ["a", "a", "b", "b"]
    assert records[1].call_id == "a:1" and records[1].prompt == 28
    assert summary["config"]["block_size"] == 4 and summary["provisional"] is True
    assert len(rows) == 4 and (tmp_path / "work" / "trace.jsonl").exists()
    off, _, _ = ss.run(trace, tmp_path / "work", exe=exe, evict="none")
    assert [r.cached for r in off] == [0, 0, 0, 0]


def test_adapter_needs_a_directory(tmp_path, monkeypatch):
    monkeypatch.delenv(ss.ENV_DIR, raising=False)
    with pytest.raises(ValueError, match="slipstream-dir"):
        ss.resolve_dir(None)
    with pytest.raises(ValueError, match="does not exist"):
        ss.resolve_dir(tmp_path / "nope")


def test_resends_by_hand_and_the_resend_rule_adds_sessions(monkeypatch):
    # Call 1 resends call 0's prompt; call 2 sends call 1's prompt plus the first output token.
    s = session([[1, 2, 3], [1, 2, 3], [1, 2, 3, 9], [1, 2, 4]], [[9], [9, 8], [5], [6]])
    assert s.resends() == 2
    monkeypatch.setattr(rf, "RESEND_MIN_CALLS", 2)
    monkeypatch.setattr(rf, "ALIGNED_MIN_CALLS", 0)
    sessions = {
        ("d1", "t1"): session([[1, 2, 3]], [[9]], cell="x", sid="t1"),
        ("d1", "t2"): session([[4, 5, 6]], [[9]], cell="x", sid="t2"),
        ("d1", "t3"): session([[7, 8]], [[9]], cell="x", sid="t3"),
        ("d2", "r1"): session([[1, 2], [1, 2]], [[9], [9]], cell="y", sid="r1"),
        ("d2", "r2"): session([[3, 4], [3], [3, 4]], [[9], [9], [1]], cell="y", sid="r2"),
    }
    order = [
        ("d1", "x", "t1"),
        ("d1", "x", "t2"),
        ("d1", "x", "t3"),
        ("d2", "y", "r1"),
        ("d2", "y", "r2"),
    ]

    def load(keys):
        return {(k[0], k[2]): sessions[(k[0], k[2])] for k in keys}

    sel = rf.select(order, load, budget=5, elision_cell=None)
    # The budget stops after t2; t3 has no resend and is passed over; r1 and r2 are added.
    assert [x.session_id for x in sel.sessions] == ["t1", "t2", "r1", "r2"]
    assert sel.resend == {"calls": 3, "min_calls": 2, "met": True, "sessions_added": 2}


# ---------------------------------------------------------------- timing subset and RS2


def many_sessions(n=30, calls=4):
    out = []
    for s in range(n):
        prompt = list(range(100 * s, 100 * s + 40))
        for k in range(calls):
            out.append(line(f"s{s}", k, prompt, [7, 8, 9]))
            prompt = prompt + [7, 8, 9] + list(range(5000 + 50 * k, 5000 + 50 * k + 40))
    return out


def test_timing_subset_takes_whole_sessions_up_to_the_budget_in_rs1_order():
    lines = many_sessions()
    per_session = sum(len(ln["prompt_token_ids"]) for ln in lines[:4])
    sub = rf.timing_subset(lines, budget=2 * per_session + 1, seed=5)
    ids = list(dict.fromkeys(ln["session_id"] for ln in sub))
    assert len(ids) == 3 and len(sub) == 12  # the session that crosses the budget is kept
    assert sub == [ln for ln in lines if ln["session_id"] in ids]
    assert set(ids) == set(rf.shuffled_sessions(lines, 5, "timing")[:3])
    assert ids != ["s0", "s1", "s2"]
    assert rf.timing_subset(lines, budget=10**9, seed=5) == lines


def test_rs2_cuts_schedules_and_measures_the_working_set():
    lines = many_sessions()
    gaps = np.array([0.5, 2.0, 1000.0])
    out, facts = rf.rs2_from_rs1(lines, cut=130, gaps=gaps, seed=3, sessions=20)
    assert all(rf.validate_line(ln, closed=False) == [] for ln in out)
    # Prompts of 40, 83, 126 and 169 tokens: the fourth call of every session is over the cut.
    assert facts["sessions"] == 20 and facts["calls"] == len(out) == 60
    assert facts["max_prompt_tokens"] == 126
    times = [ln["arrival_s"] for ln in out]
    assert times == sorted(times) and times[0] == 0.0
    by = {}
    for ln in out:
        by.setdefault(ln["session_id"], []).append(ln)
    for calls in by.values():  # a session keeps its call order and its gaps stay under the cap
        assert [c["call_id"].split(":")[1] for c in calls] == ["0", "1", "2"]
        gaps_s = np.diff([c["arrival_s"] for c in calls]) / facts["stretch"]
        assert (gaps_s < rf.RS2_GAP_CAP_S + 1).all()
    assert 0 < facts["w_tokens"] < 20 * 126
    assert facts["new_prompt_tokens"] == 20 * 126 - 20 * 6  # 40 + 40 + 40 new per session
    assert facts["new_prompt_tokens"] / 600 <= 0.5 * facts["span_s"] + 1e-9
    again, same = rf.rs2_from_rs1(lines, cut=130, gaps=gaps, seed=3, sessions=20)
    assert again == out and same == facts
    with pytest.raises(ValueError, match="RS2 cut"):
        rf.rs2_from_rs1(lines, cut=50, gaps=gaps, seed=3)


def test_rs2_stretches_a_schedule_the_engine_could_not_follow():
    lines = many_sessions(n=10)
    out, facts = rf.rs2_from_rs1(lines, cut=200, gaps=np.array([0.0]), seed=1)
    assert facts["sessions"] == 10 and facts["stretch"] > 1
    assert facts["new_prompt_tokens"] / 600 == pytest.approx(0.5 * facts["span_s"])


def test_rs2_cache_limits_in_blocks():
    assert rf.rs2_cache_limits(16_000, 16) == {"none": None, "0.5W": 500, "0.25W": 250}


# ---------------------------------------------------------------- slipstream driver


def test_driver_writes_a_heartbeat_per_finished_call(tmp_path, monkeypatch, capsys):
    import types

    from cachetrace.engines import slipstream_driver as driver

    class Engine:
        def step(self):
            return self.events.pop(0)

    ev = types.SimpleNamespace

    def cli_main(argv):
        e = Engine()
        e.events = [
            [ev(finish_reason=None)],
            [ev(finish_reason="forced")],
            [],
            [ev(finish_reason="forced"), ev(finish_reason="error")],
        ]
        while e.events:
            e.step()
        print(argv)
        return 3

    pkg = types.ModuleType("slipstream")
    pkg.cli = types.SimpleNamespace(main=cli_main)
    eng = types.ModuleType("slipstream.engine")
    eng.Engine = Engine
    monkeypatch.setitem(sys.modules, "slipstream", pkg)
    monkeypatch.setitem(sys.modules, "slipstream.engine", eng)
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    progress = tmp_path / "p.jsonl"
    assert driver.main([str(progress), "replay", "--trace", "x"]) == 3
    assert "['replay', '--trace', 'x']" in capsys.readouterr().out
    assert [json.loads(x)["calls"] for x in progress.read_text().splitlines()] == [1, 3]


def test_adapter_uses_the_driver_only_when_progress_is_asked_for(tmp_path, monkeypatch):
    trace = tmp_path / "rs.jsonl.gz"
    rf.write_trace(trace, handwritten())
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        raise RuntimeError("stop here")

    monkeypatch.setattr(ss.subprocess, "run", fake_run)
    monkeypatch.setattr(ss.shutil, "which", lambda x: x)
    for progress in (None, tmp_path / "p.jsonl"):
        with pytest.raises(RuntimeError, match="stop here"):
            ss.run(trace, tmp_path / "w", slipstream_dir=tmp_path, progress=progress)
    assert seen[0][:5] == ["uv", "run", "--no-sync", "slipstream", "replay"]
    assert seen[1][:5] == ["uv", "run", "--no-sync", "python", "-P"]
    assert seen[1][5].endswith("slipstream_driver.py")
    assert seen[1][6:8] == [str(tmp_path / "p.jsonl"), "replay"]


def test_aligned_resend_rule_adds_sessions_that_can_show_min_prefill(monkeypatch):
    monkeypatch.setattr(rf, "RESEND_MIN_CALLS", 1)
    monkeypatch.setattr(rf, "ALIGNED_MIN_CALLS", 1)
    odd, whole = list(range(20)), list(range(32))
    sessions = {
        ("d", "a"): session([odd, odd], [[9], [9]], cell="x", sid="a", cut=40),
        ("d", "b"): session([odd], [[9]], cell="x", sid="b", cut=40),
        ("d", "c"): session([odd, odd], [[9], [9]], cell="x", sid="c", cut=40),
        ("d", "e"): session([whole, whole], [[9], [9]], cell="x", sid="e", cut=40),
    }
    assert [s.resends() for s in sessions.values()] == [1, 0, 1, 1]
    assert [s.resends(16) for s in sessions.values()] == [0, 0, 0, 1]
    order = [("d", "x", t) for _, t in sessions]
    sel = rf.select(
        order, lambda keys: {(k[0], k[2]): sessions[k[0], k[2]] for k in keys}, 20, None
    )
    assert [s.session_id for s in sel.sessions] == ["a", "e"]
    assert sel.resend == {"calls": 1, "min_calls": 1, "met": True, "sessions_added": 0}
    assert sel.aligned == {"calls": 1, "min_calls": 1, "met": True, "sessions_added": 1}


def test_slipstream_settings_and_tokenizer_are_checked(tmp_path):
    echo = {"kv_blocks": 832, "evict": "lru", "cache_blocks": None}
    assert ss.echo_problems(echo, {"kv_blocks": 832, "evict": "lru", "cache_blocks": None}) == []
    assert ss.echo_problems(echo, {"kv_blocks": 100}) == ["kv_blocks is 832, asked for 100"]
    (tmp_path / "models.toml").write_text(
        '[[artifact]]\nname = "qwen3-0.6b"\nfiles = [{ path = "config.json", sha256 = "x" },\n'
        '  { path = "tokenizer.json", sha256 = "abc" }]\n'
    )
    assert ss.tokenizer_sha256(tmp_path) == "abc"
    with pytest.raises(ValueError, match="no other"):
        ss.tokenizer_sha256(tmp_path, "other")


def test_a_written_subset_has_its_own_meta_file(tmp_path):
    lines = many_sessions(n=3)
    src = tmp_path / "rs1.jsonl.gz"
    rf.write_trace(src, lines)
    where = {f"s{i}": {"cell": f"c{i % 2}", "dataset": "d", "traj_id": str(i)} for i in range(3)}
    rf.meta_path(src).write_text(
        json.dumps({"set": "rs1", "split": "dev", "cells": {}, "session_trajectories": where})
    )
    out = tmp_path / "timing.jsonl.gz"
    rf.write_subset(src, "timing", lines[4:], out, prompt_token_budget=9)
    meta = json.loads(rf.meta_path(out).read_text())
    assert (meta["set"], meta["split"], meta["calls"], meta["sessions"]) == ("timing", "dev", 8, 2)
    assert meta["calls_per_cell"] == {"c0": 4, "c1": 4} and meta["prompt_token_budget"] == 9
    assert list(meta["session_trajectories"]) == ["s1", "s2"]
    assert list(rf.read_jsonl(out)) == lines[4:]


def test_recut_drops_a_session_from_its_first_long_prompt():
    a = [line("a", i, [1] * n, [2]) for i, n in enumerate((3, 9, 4))]
    b = [line("b", 0, [1] * 5, [2])]
    assert rf.recut([a[0], b[0], *a[1:]], cut=6) == [a[0], b[0]]
