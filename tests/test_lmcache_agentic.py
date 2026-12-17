import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sweagent_docs import messages_doc, query_doc
from typer.testing import CliRunner

from cachetrace import ledger
from cachetrace.cli import app
from cachetrace.fetch import save_plan
from cachetrace.loaders import lmcache_agentic
from cachetrace.store import iter_dataset

SYS = {
    "role": "system",
    "content": "You are OpenHands agent, a test.",
    "tool_calls": None,
    "tool_call_id": None,
    "name": None,
}


def _m(role, content, **kw):
    return {
        "role": role,
        "content": content,
        "tool_calls": kw.get("tool_calls"),
        "tool_call_id": kw.get("tool_call_id"),
        "name": None,
    }


def _session(sid, n, gap=1.5):
    """n append-only requests: each input adds the previous answer and a new user turn."""
    rows, msgs = [], [SYS, _m("user", "task")]
    for k in range(n):
        rows.append(
            {
                "session_id": sid,
                "model": "mm-1",
                "input": list(msgs),
                "output_length": 10 + k,
                "pre_gap": 0.0 if k == 0 else gap,
            }
        )
        msgs = msgs + [_m("assistant", f"answer {k}"), _m("user", f"obs {k}")]
    return rows


def test_parse_session_calls_outputs_usage_and_task_id():
    rows = _session("swebench__pkg__pkg-7__mm", 3)
    t = lmcache_agentic.parse_session("swebench__pkg__pkg-7__mm", rows, "lmcache")
    assert t.exactness == "exact" and t.scaffold == "openhands" and t.model == "mm-1"
    assert t.task_id == "pkg__pkg-7" and t.benchmark == "swe-bench"
    assert [len(c.input) for c in t.calls] == [2, 4, 6]
    assert [t.msgs[c.output].content for c in t.calls[:2]] == ["answer 0", "answer 1"]
    assert t.calls[2].output is None
    assert [c.usage.completion for c in t.calls] == [10, 11, 12]
    assert t.flags["pre_gap_s"] == [0.0, 1.5, 1.5]
    assert t.flags["append_only_pairs"] == 2 and t.flags["final_kind"] == "derived"
    assert t.final_transcript is None


def test_parse_session_without_task_pattern_and_tool_calls():
    rows = _session("free-form-1", 2)
    rows[1]["input"][2] = _m(
        "assistant",
        "",
        tool_calls=[
            {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        ],
    )
    rows[1]["input"].append(_m("tool", "out", tool_call_id="a"))
    t = lmcache_agentic.parse_session("free-form-1", rows, "lmcache")
    assert t.task_id is None and t.benchmark is None
    assert t.msgs[t.calls[1].input[2]].tool_calls == (("bash", "{}"),)
    assert t.msgs[t.calls[1].input[-1]].tool_call_id == "a"
    with pytest.raises(lmcache_agentic.ParseError):
        bad = _session("x", 1)
        bad[0]["input"][1]["role"] = "narrator"
        lmcache_agentic.parse_session("x", bad, "lmcache")


def test_sessions_must_be_contiguous_and_last_one_is_marked():
    rows = _session("a", 2) + _session("b", 1)
    groups = list(lmcache_agentic.iter_sessions(iter(rows)))
    assert [(sid, len(r), last) for sid, r, last in groups] == [("a", 2, False), ("b", 1, True)]
    with pytest.raises(lmcache_agentic.ParseError, match="contiguous"):
        list(lmcache_agentic.iter_sessions(iter(rows + _session("a", 1))))


def _install(cache_home, shards):
    items = []
    for name, rows in shards.items():
        rel = f"raw/lmcache/{name}"
        dst = cache_home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), dst, row_group_size=2)
        items.append(
            dict(entry="data", iid=name, url=f"https://h/{name}", size=0, etag="e", path=rel)
        )
    save_plan(
        {
            "dataset": "lmcache",
            "entries": ["data"],
            "per_file_cap_bytes": 10**9,
            "selected": list(shards),
            "missing": {},
            "over_cap_in_entry": {},
            "planned_bytes": 0,
            "revision": "r",
            "items": items,
        }
    )


def test_normalize_drops_session_cut_at_the_last_shard(cache_home):
    a = _session("swebench__pkg__pkg-1__mm", 3)
    b = _session("swebench__pkg__pkg-2__mm", 4)
    c = _session("swebench__pkg__pkg-3__mm", 2)
    # Session b spans both shards; c is last in the last shard and may continue in the next.
    _install(
        cache_home,
        {"train-00000-of-00005.parquet": a + b[:2], "train-00001-of-00005.parquet": b[2:] + c},
    )
    r = CliRunner().invoke(app, ["normalize", "lmcache", "--split", "all"])
    assert r.exit_code == 0, r.output
    assert "sessions listed 3 complete 2 dropped 1 {'incomplete_session': 1}" in r.output
    led = ledger.load("lmcache")
    e = led.entries["openhands/mm-1"]
    assert (e.listed, e.kept, e.calls) == (3, 2, 7)
    assert e.dropped_ids == {"incomplete_session": ["swebench__pkg__pkg-3__mm"]}
    trajs = sorted(iter_dataset("lmcache"), key=lambda t: t.traj_id)
    assert [len(t.calls) for t in trajs] == [3, 4]


def _install_swe(cache_home, docs):
    items, selected = [], {}
    for entry, iid, doc in docs:
        rel = f"raw/sweagent/{entry}/{iid}.traj"
        dst = cache_home / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(doc))
        items.append(
            dict(entry=entry, iid=iid, url=f"https://s/{entry}/{iid}", size=0, etag="e", path=rel)
        )
        selected.setdefault(entry, []).append(iid)
    save_plan(
        {
            "dataset": "sweagent",
            "entries": list(selected),
            "per_file_cap_bytes": 10**8,
            "listed_files": {},
            "selected_by_entry": selected,
            "over_cap_in_entry": {e: (["big__big-1"] if e == "E_cc" else []) for e in selected},
            "missing": {},
            "planned_bytes": 0,
            "items": items,
        }
    )


def test_normalize_sweagent_reports_fields_and_processors(cache_home):
    _install_swe(
        cache_home,
        [("E_lm", "demo__demo-1", messages_doc()), ("E_cc", "demo__demo-2", query_doc())],
    )
    r = CliRunner().invoke(app, ["normalize", "sweagent", "--split", "all"])
    assert r.exit_code == 0, r.output
    assert "E_lm: listed 1 kept 1" in r.output
    assert "exact-input field {'messages': 1}" in r.output
    assert "history processors {'last_n_observations': 1}" in r.output
    assert "E_cc: listed 1 kept 1" in r.output and "dropped for size 1" in r.output
    assert ledger.load("sweagent").entries["E_cc"].calls == 2


def test_normalize_sweagent_fails_without_exact_field(cache_home):
    d = query_doc()
    for s in d["trajectory"]:
        del s["query"]
    _install_swe(cache_home, [("E_cc", "demo__demo-2", d)])
    r = CliRunner().invoke(app, ["normalize", "sweagent", "--split", "all"])
    assert r.exit_code == 1, r.output
    assert "E_cc: no file with messages or query" in r.output
