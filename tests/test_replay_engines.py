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


def session(prompts, outputs, cell="c", sid="s"):
    thunks = [
        (i, (lambda p=p: np.array(p)), (lambda o=o: None if o is None else np.array(o)))
        for i, (p, o) in enumerate(zip(prompts, outputs, strict=True))
    ]
    return rf.cut_session(sid, sid, "ds", cell, thunks, cut=6)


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
    # blocks) extends b:0 plus its output (12 tokens): 3 blocks.
    assert [r["cached_tokens"] for r in rows] == [0, 20, 8, 12]
    assert [r["computed_tokens"] for r in rows] == [20, 8, 3, 1]
    assert [r["output_tokens"] for r in rows] == [2, 3, 1, 8]
    assert [r["call_id"] for r in rows] == ["a:0", "a:1", "b:0", "b:3"]
    assert all(r["simulated"] and r["preemptions"] == 0 for r in rows)
    assert [r["cached_tokens"] for r in stub.replay(handwritten(), evict="none")] == [0] * 4
    session_rows = stub.replay(handwritten(), block_size=4, scope="session")
    assert [r["cached_tokens"] for r in session_rows] == [0, 20, 0, 12]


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
    assert cmd[:4] == ["uv", "run", "slipstream", "replay"]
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
    assert [r.cached for r in records] == [0, 20, 8, 12]
    assert [r.prefill for r in records] == [20, 8, 3, 1]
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
