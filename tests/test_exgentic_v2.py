import copy
import json
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from exgentic_row import TOOLS, row, span
from typer.testing import CliRunner

from cachetrace import ledger
from cachetrace.cli import app
from cachetrace.fetch import save_plan
from cachetrace.loaders import exgentic_v2 as ex
from cachetrace.schema import SWE_BENCH, Trajectory, split_key
from cachetrace.store import iter_dataset


def _msgs(t, call):
    return [t.msgs[i] for i in call.input]


def test_calls_sorted_failed_spans_skipped_and_usage_mapped():
    p = ex.parse_row(row())
    t = p.traj
    t.validate()
    assert t.exactness == "exact" and t.scaffold == "tool_calling" and t.model == "m-1"
    assert t.traj_id == "r0_c0ffee01" and t.task_id is None and t.benchmark == "tau2_retail"
    assert [c.idx for c in t.calls] == [0, 1, 2]
    assert [len(c.input) for c in t.calls] == [4, 7, 9]
    t0 = datetime(2026, 4, 20, 10, 0, 0, tzinfo=UTC).timestamp()
    assert [c.t_start - t0 for c in t.calls] == [0.0, 10.0, 20.0]
    assert t.calls[2].t_end - t0 == pytest.approx(21.5)
    assert [(c.usage.prompt, c.usage.completion) for c in t.calls] == [
        (100, 20),
        (200, None),
        (300, 5),
    ]
    assert all(c.usage.cached is None for c in t.calls)
    assert t.flags["chat_spans"] == 4
    assert t.flags["failed_spans"] == {"RateLimitError": 1}
    assert t.flags["benchmark_source"] == "tau2_retail" and t.flags["run_id"] == "r0"


def test_messages_dedup_and_prefix_structure():
    t = ex.parse_row(row()).traj
    c0, c1, c2 = t.calls
    assert c1.input[:4] == c0.input and c2.input[:7] == c1.input
    assert c1.input[4] == c0.output and c2.input[7] == c1.output
    assert len(t.msgs) == 10
    roles = [m.role for m in _msgs(t, c2)]
    assert roles == ["tools", "system", "user", "system", "assistant", "tool", "user"] + [
        "assistant",
        "tool",
    ]
    tools = t.msgs[c0.input[0]]
    assert tools.content == json.dumps(TOOLS, separators=(",", ":"), ensure_ascii=False)
    assert t.msgs[c0.input[1]].content == "You are a careful helper."
    assert t.msgs[c0.input[3]].content == "Be brief." and t.flags["developer_role"] is True
    a1 = t.msgs[c0.output]
    assert a1.content == "Looking it up." and a1.reasoning == "Use the lookup tool."
    assert a1.tool_calls == (("zeta_lookup", '{"w":"small dog"}'),)
    tool, keep = _msgs(t, c1)[5:7]
    assert (tool.role, tool.content, tool.tool_call_id) == ("tool", "puppy", "c1")
    assert (keep.role, keep.content) == ("user", "Keep going.")
    assert t.flags["user_tool_results"] is True
    assert t.msgs[c2.output].content == "Done: puppy."


def test_tool_definitions_may_change_between_calls():
    r = row()
    other = copy.deepcopy(TOOLS[::-1])
    r["spans"][0]["attributes"]["gen_ai.tool.definitions"] = json.dumps(other)
    t = ex.parse_row(r).traj
    t.validate()
    tools_ids = {c.input[0] for c in t.calls}
    assert len(tools_ids) == 2
    assert t.flags["tools_sets"] == 2
    r["spans"][1]["attributes"]["gen_ai.tool.definitions"] = None
    t = ex.parse_row(r).traj
    assert t.msgs[t.calls[0].input[0]].role == "system"


def test_nontext_parts_and_signatures():
    r = row()
    msgs = json.loads(r["spans"][1]["attributes"]["gen_ai.input.messages"])
    msgs[0]["parts"].append({"type": "image", "url": "x"})
    r["spans"][1]["attributes"]["gen_ai.input.messages"] = json.dumps(msgs)
    out = json.loads(r["spans"][1]["attributes"]["gen_ai.output.messages"])
    out[0]["parts"][0]["signature"] = "sig"
    r["spans"][1]["attributes"]["gen_ai.output.messages"] = json.dumps(out)
    t = ex.parse_row(r).traj
    u = t.msgs[t.calls[0].input[2]]
    assert u.content.startswith("Find the word") and "[nontext:" in u.content
    assert t.flags["nontext_parts"] == 1
    assert t.flags["thinking_signatures"] == 1
    # the signature is not text: the message equals the one without it
    plain = ex.parse_row(row()).traj
    assert t.msgs[t.calls[0].output].sha == plain.msgs[plain.calls[0].output].sha


def test_bad_input_raises_and_no_calls_is_a_drop_reason():
    r = row()
    m = json.loads(r["spans"][1]["attributes"]["gen_ai.input.messages"])
    m[0]["role"] = "narrator"
    r["spans"][1]["attributes"]["gen_ai.input.messages"] = json.dumps(m)
    with pytest.raises(ex.ParseError):
        ex.parse_row(r)
    r = row()
    r["spans"] = [s for s in r["spans"] if s["span_id"] in ("s2a", "x1")]
    p = ex.parse_row(r)
    assert p.traj.calls == [] and ex.drop_reason(p) == "no_calls"
    assert p.traj.flags["failed_spans"] == {"RateLimitError": 1}


def test_errored_span_with_usage_is_kept_as_call_without_output():
    r = row()
    r["spans"].append(span("s4", "25.000000", "26.000000", [], None, 2, (50, None), "Unknown"))
    t = ex.parse_row(r).traj
    assert len(t.calls) == 4 and t.calls[3].output is None and t.calls[3].usage.prompt == 50
    assert t.flags["errored_calls"] == 1


def test_swebench_uses_shared_benchmark_name_and_trajectory_key():
    t = ex.parse_row(row(benchmark="swebench")).traj
    assert t.benchmark == SWE_BENCH and t.flags["benchmark_source"] == "swebench"
    kind, key = split_key(t.benchmark, t.task_id, t.dataset, t.traj_id)
    assert kind == "trajectory" and key == "exgentic_v2:r0_c0ffee01"


def test_roundtrip():
    t = ex.parse_row(row()).traj
    back = Trajectory.loads(t.dumps())
    assert back.to_dict() == t.to_dict()


def _install(cache_home, files):
    items = []
    for name, rows in files.items():
        rel = f"raw/exgentic_v2/{name}"
        dst = cache_home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), dst, row_group_size=2)
        items.append(
            dict(entry="data/train", iid=name, url=f"https://h/{name}", size=0, etag="e", path=rel)
        )
    save_plan(
        {
            "dataset": "exgentic_v2",
            "entries": ["data/train"],
            "per_file_cap_bytes": 10**8,
            "selected": list(files),
            "missing": {},
            "over_cap_in_entry": {},
            "planned_bytes": 0,
            "items": items,
        }
    )


def test_normalize_cells_ledger_and_split_check(cache_home):
    empty = row("r1_00000003", harness="openai_solo")
    empty["spans"] = [s for s in empty["spans"] if s["span_id"] == "s2a"]
    _install(
        cache_home,
        {
            "0000.parquet": [row("r1_00000001"), row("r1_00000002", benchmark="swebench"), empty],
            "0001.parquet": [row("r1_00000001")],  # same session again: duplicate
        },
    )
    runner = CliRunner()
    r = runner.invoke(app, ["normalize", "exgentic_v2", "--split", "all"])
    assert r.exit_code == 0, r.output
    assert "tool_calling/tau2_retail/m-1: listed 2 kept 1" in r.output
    assert "sessions listed: 4" in r.output
    led = ledger.load("exgentic_v2")
    assert led.entries["tool_calling/tau2_retail/m-1"].dropped == {"duplicate": 1}
    assert led.entries["openai_solo/tau2_retail/m-1"].dropped == {"no_calls": 1}
    assert led.entries["tool_calling/swebench/m-1"].kept == 1
    assert led.entries["tool_calling/swebench/m-1"].calls == 3
    assert led.selection["sessions_listed"] == 4
    trajs = sorted(iter_dataset("exgentic_v2"), key=lambda t: t.traj_id)
    assert [t.traj_id for t in trajs] == ["r1_00000001", "r1_00000002"]
    r = runner.invoke(app, ["split-check"])
    assert r.exit_code == 0, r.output
    assert "exgentic_v2 benchmark=swe-bench: split key {'trajectory': 1}" in r.output
    assert "tasks in both splits: 0" in r.output
    r = runner.invoke(app, ["normalize", "exgentic_v2", "--split", "dev"])
    assert r.exit_code == 0 and "store and ledger not written" in r.output
