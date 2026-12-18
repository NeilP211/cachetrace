import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from oswt_rows import msg, row
from typer.testing import CliRunner

from cachetrace import fetch, ledger
from cachetrace.cli import app
from cachetrace.fetch import CapExceeded, save_plan
from cachetrace.loaders import open_swe_traces as oswt
from cachetrace.store import iter_dataset

COLS = ["instance_id", "trajectory_id", "messages", "tools", "resolved", "metadata.teacher_model"]


def _cfg(**kw):
    cfg = {
        "repo": "org/ds",
        "revision": "rev1",
        "harnesses": ["minisweagent", "sweagent"],
        "seed": 7,
        "columns": COLS,
        "per_file_cap_bytes": 1_000,
        "cap_bytes": 100_000,
        "teachers": {
            "t1": {"path_template": "data/{harness}/t1/bench", "row_groups": 3},
            "t2": {"path_template": "data/{harness}/t2/bench", "row_groups": 1},
        },
    }
    cfg.update(kw)
    return cfg


def _lister(repo, rev, path):
    assert (repo, rev) == ("org/ds", "rev1")
    files = [
        {"type": "file", "path": f"{path}/train-0000{i}-of-00002.parquet", "size": 500, "lfs": {}}
        for i in range(2)
    ]
    return files + [{"type": "directory", "path": f"{path}/thinking-low"}]


def _footer(url):
    # Two shards of 4 row groups; the patch column is large and must not count.
    return [
        {"rows": 10 + i, "columns": {"messages.list.element.content": 100, "metadata.patch": 900}}
        for i in range(4)
    ]


def test_plan_row_groups_is_seeded_and_counts_selected_columns_only():
    p1 = fetch.plan_row_groups("open_swe_traces", _cfg(), _lister, _footer)
    p2 = fetch.plan_row_groups("open_swe_traces", _cfg(), _lister, _footer)
    assert p1["items"] == p2["items"]
    by_entry = p1["selected_by_entry"]
    assert {e: len(v) for e, v in by_entry.items()} == {
        "minisweagent/t1": 3,
        "sweagent/t1": 3,
        "minisweagent/t2": 1,
        "sweagent/t2": 1,
    }
    assert p1["row_groups_listed"]["sweagent/t1"] == 8
    assert p1["skipped_directories"]["sweagent/t2"] == ["data/sweagent/t2/bench/thinking-low"]
    it = p1["items"][0]
    assert it["size"] == 100  # only the selected column chunk
    assert it["row_group"] is not None and it["rows"] in (10, 11, 12, 13)
    assert it["url"].startswith("https://huggingface.co/datasets/org/ds/resolve/rev1/data/")
    assert it["url"].endswith(f"#row_group={it['row_group']}")
    assert it["path"].startswith("raw/open_swe_traces/minisweagent/t1/")
    assert p1["planned_bytes"] == 100 * 8
    assert p1["columns"] == COLS
    other = fetch.plan_row_groups("open_swe_traces", _cfg(seed=8), _lister, _footer)
    assert [i["iid"] for i in other["items"]] != [i["iid"] for i in p1["items"]]


def test_plan_row_groups_continues_until_the_row_minimum():
    cfg = _cfg()
    cfg["teachers"]["t1"]["min_rows"] = 50  # 3 row groups hold at most 39 rows
    p = fetch.plan_row_groups("open_swe_traces", cfg, _lister, _footer)
    rows = sum(i["rows"] for i in p["items"] if i["entry"] == "sweagent/t1")
    n = len(p["selected_by_entry"]["sweagent/t1"])
    assert rows >= 50 and n in (4, 5)
    # Removing the last pick would fall under the minimum: the plan stops as soon as it holds.
    base = fetch.plan_row_groups("open_swe_traces", _cfg(), _lister, _footer)
    assert base["selected_by_entry"]["sweagent/t1"][0] in p["selected_by_entry"]["sweagent/t1"]
    cfg["teachers"]["t1"]["min_rows"] = 10_000
    with pytest.raises(RuntimeError, match="rows"):
        fetch.plan_row_groups("open_swe_traces", cfg, _lister, _footer)


def test_plan_row_groups_enforces_caps():
    with pytest.raises(CapExceeded):
        fetch.plan_row_groups("open_swe_traces", _cfg(cap_bytes=500), _lister, _footer)
    with pytest.raises(CapExceeded):
        fetch.plan_row_groups("open_swe_traces", _cfg(per_file_cap_bytes=50), _lister, _footer)
    too_many = _cfg()
    too_many["teachers"]["t1"]["row_groups"] = 9
    with pytest.raises(RuntimeError):
        fetch.plan_row_groups("open_swe_traces", too_many, _lister, _footer)


def test_download_row_groups_is_idempotent(cache_home):
    plan = fetch.plan_row_groups("open_swe_traces", _cfg(), _lister, _footer)
    calls = []

    def reader(url, rg, columns):
        calls.append((url, rg, tuple(columns)))
        n = next(i["rows"] for i in plan["items"] if i["url"] == f"{url}#row_group={rg}")
        return pa.table({"instance_id": [f"a_{k}" for k in range(n)]})

    r = fetch.download(plan, rg_reader=reader)
    assert r["downloaded"] == 8 and r["already_current"] == 0
    assert all("#" not in u and cols == tuple(COLS) for u, _, cols in calls)
    man = fetch.load_manifest()
    row0 = man[plan["items"][0]["url"]]
    assert row0["source_bytes"] == 100 and row0["rows"] == plan["items"][0]["rows"]
    path = cache_home / plan["items"][0]["path"]
    assert pq.ParquetFile(path).metadata.num_rows == plan["items"][0]["rows"]
    r2 = fetch.download(plan, rg_reader=reader)
    assert r2["downloaded"] == 0 and r2["already_current"] == 8
    path.write_bytes(b"changed")
    r3 = fetch.download(plan, rg_reader=reader)
    assert r3["downloaded"] == 1


def test_download_row_group_checks_row_count(cache_home):
    plan = fetch.plan_row_groups("open_swe_traces", _cfg(), _lister, _footer)
    with pytest.raises(RuntimeError, match="rows"):
        fetch.download(plan, rg_reader=lambda url, rg, cols: pa.table({"instance_id": ["x"]}))


def test_parse_row_reconstructs_calls_from_the_final_list():
    t = oswt.parse_row(row("pkg_a_pr1", "tid-1", steps=2), "sweagent", "t1", "open_swe_traces")
    assert t.exactness == "reconstructed"
    assert t.flags["reconstructed_by"] == "append_only"
    assert t.flags["final_kind"] == "published"
    assert (t.scaffold, t.model, t.task_id, t.benchmark) == (
        "sweagent",
        "Teacher-1",
        "pkg_a_pr1",
        "scale-swe",
    )
    assert t.traj_id == "sweagent/t1/tid-1"
    assert t.flags["entry"] == "sweagent/t1"
    final = [t.msgs[i] for i in t.final_transcript]
    assert [m.role for m in final] == [
        "tools",
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert json.loads(final[0].content)[0]["function"]["name"] == "bash"
    assert len(t.calls) == 3
    assert [len(c.input) for c in t.calls] == [3, 5, 7]
    assert all(c.input[0] == t.final_transcript[0] for c in t.calls)
    assert t.calls[0].output == t.final_transcript[3]
    a = final[3]
    assert a.reasoning == "think 0" and a.tool_calls == (("bash", '{"cmd":"ls"}'),)
    assert t.flags["resolved"] == 1
    assert t.flags["teacher_model"]["name"] == "Teacher-1"
    assert t.flags["elision_markers_seen"] == []
    assert t.flags["scaffold_config_in_metadata"] is False
    t.validate()


def test_parse_row_without_tools_and_bad_rows():
    t = oswt.parse_row(row("p_b_pr2", "t2", tools=False), "opencode", "t1", "open_swe_traces")
    assert t.msgs[t.final_transcript[0]].role == "system"
    assert t.flags["tools_recorded"] is False
    bad = row("p_c_pr3", "t3")
    bad["messages"][1]["role"] = "narrator"
    with pytest.raises(oswt.ParseError):
        oswt.parse_row(bad, "opencode", "t1", "open_swe_traces")
    bad = row("p_c_pr3", "t3")
    bad["tools"] = ["{not json"]
    with pytest.raises(oswt.ParseError):
        oswt.parse_row(bad, "opencode", "t1", "open_swe_traces")


def test_elision_and_truncation_markers():
    assert oswt.markers_in("Old environment output: (12 lines omitted)") == {
        "elision": ["sweagent_last_n"],
        "truncation": [],
    }
    assert oswt.markers_in("[Old tool result content cleared]")["elision"] == [
        "tool_result_cleared"
    ]
    assert oswt.markers_in("long text\n<response clipped>")["truncation"] == ["response_clipped"]
    assert oswt.markers_in("ordinary output with omitted words") == {
        "elision": [],
        "truncation": [],
    }
    r = row("p_d_pr4", "t4", observation="Old environment output: (3 lines omitted)")
    t = oswt.parse_row(r, "sweagent", "t1", "open_swe_traces")
    assert t.flags["elision_markers_seen"] == ["sweagent_last_n"]
    # A marker inside the system prompt or the task text is not a history marker.
    r = row("p_d_pr4", "t5")
    r["messages"][0]["content"] = "Old environment output: (3 lines omitted)"
    t = oswt.parse_row(r, "sweagent", "t1", "open_swe_traces")
    assert t.flags["elision_markers_seen"] == []


def _install(cache_home, groups):
    """groups: {entry: [rows of one row group, ...]} written as local row-group files."""
    items, selected = [], {}
    for entry, rgs in groups.items():
        for g, rows in enumerate(rgs):
            iid = f"train-00000-of-00001.rg{g:02d}"
            rel = f"raw/open_swe_traces/{entry}/{iid}.parquet"
            dst = cache_home / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), dst)
            items.append(
                dict(
                    entry=entry,
                    iid=iid,
                    url=f"https://h/{entry}/x.parquet#row_group={g}",
                    size=1,
                    etag="e",
                    path=rel,
                    row_group=g,
                    rows=len(rows),
                )
            )
            selected.setdefault(entry, []).append(iid)
    save_plan(
        {
            "dataset": "open_swe_traces",
            "entries": list(selected),
            "per_file_cap_bytes": 10**8,
            "listed_files": {},
            "selected_by_entry": selected,
            "over_cap_in_entry": {},
            "missing": {},
            "planned_bytes": 0,
            "revision": "rev1",
            "items": items,
        }
    )


def test_normalize_counts_pairs_markers_and_ledger(cache_home):
    mini = [row("p_a_pr1", "m1"), row("p_b_pr2", "m2"), row("p_c_pr3", "m3")]
    swe = [
        row("p_a_pr1", "s1", observation="Old environment output: (2 lines omitted)"),
        row("p_b_pr2", "s2"),
        row("p_b_pr2", "s2"),  # duplicate trajectory id
        row("p_x_pr9", "s3"),
    ]
    no_call = row("p_y_pr8", "s4", steps=0)
    no_call["messages"] = no_call["messages"][:2]
    swe.append(no_call)
    flash = [row("p_a_pr1", "f1")]
    _install(
        cache_home,
        {
            "minisweagent/qwen38_27b": [mini[:2], mini[2:]],
            "sweagent/qwen38_27b": [swe],
            "sweagent/qwen38_flash_next": [flash],
        },
    )
    r = CliRunner().invoke(app, ["normalize", "open_swe_traces", "--split", "all"])
    assert r.exit_code == 0, r.output
    out = r.output
    assert "sweagent/qwen38_27b: listed 5 kept 3 dropped 2" in out
    assert "{'duplicate': 1, 'no_calls': 1}" in out
    assert "exactness reconstructed 3/3" in out
    assert "sweagent/qwen38_27b: elision markers seen: yes {'sweagent_last_n': 1}" in out
    assert "minisweagent/qwen38_27b: elision markers seen: no" in out
    assert "task-matched vs minisweagent/qwen38_27b: sweagent/qwen38_27b common tasks 2" in out
    assert "qwen38_27b trajectories per harness: {'minisweagent': 3, 'sweagent': 3}" in out
    assert "qwen38_flash_next trajectories per harness: {'sweagent': 1}" in out
    assert "total: listed 9 kept 7 dropped 2 listed==kept+dropped True" in out
    led = ledger.load("open_swe_traces")
    assert led.entries["minisweagent/qwen38_27b"].kept == 3
    trajs = list(iter_dataset("open_swe_traces"))
    assert len(trajs) == 7
    assert {t.exactness for t in trajs} == {"reconstructed"}
    assert {t.dataset for t in trajs} == {"open_swe_traces"}


def test_normalize_refuses_a_row_count_change(cache_home):
    _install(cache_home, {"minisweagent/qwen38_27b": [[row("p_a_pr1", "m1")]]})
    plan = fetch.load_plan("open_swe_traces")
    plan["items"][0]["rows"] = 5
    save_plan(plan)
    r = CliRunner().invoke(app, ["normalize", "open_swe_traces", "--split", "all"])
    assert r.exit_code == 1
    assert "rows" in r.output


def test_marker_scan_ignores_assistant_text():
    r = row("p_e_pr5", "t6")
    r["messages"].append(msg("assistant", "Old environment output: (1 lines omitted)"))
    t = oswt.parse_row(r, "sweagent", "t1", "open_swe_traces")
    assert t.flags["elision_markers_seen"] == []


def test_verify_last_call_mode_covers_every_call():
    import dataclasses

    import numpy as np

    from cachetrace.cli import verify_trajectory
    from cachetrace.render import ChatMLGeneric
    from cachetrace.tokens import TokenStore

    t = oswt.parse_row(row("p_f_pr6", "t7", steps=4), "sweagent", "t1", "open_swe_traces")
    r, store = ChatMLGeneric(), TokenStore("qwen3")
    every = verify_trajectory(t, r, store, last_call=False)
    last = verify_trajectory(t, r, store, last_call=True)
    assert every[:2] == last[:2] == (len(t.calls), 0)
    assert every[3] == len(t.calls) and last[3] == 1
    assert last[2] < every[2]
    # A call that is not a chunk prefix of the last call is encoded whole as well.
    odd = dataclasses.replace(t.calls[1], input=list(reversed(t.calls[1].input)))
    t2 = dataclasses.replace(t, calls=[t.calls[0], odd, *t.calls[2:]])
    assert verify_trajectory(t2, r, store, last_call=True)[3] == 2
    # A mismatch on the last call counts every call it covers.
    real = store.chunkwise_ids

    def wrong(chunks):
        ids = real(chunks)
        return (
            np.concatenate([ids, ids[:1]]) if len(chunks) == len(r.chunks(t, t.calls[-1])) else ids
        )

    store.chunkwise_ids = wrong
    n, bad, _, _, idx = verify_trajectory(t, r, store, last_call=True)
    assert bad == n == len(t.calls) and idx == [c.idx for c in t.calls]
