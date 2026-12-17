import pytest
from sweagent_docs import messages_doc, query_doc

from cachetrace.loaders import sweagent_traj


def _roles(t, call):
    return [t.msgs[i].role for i in call.input]


def test_messages_layout_inputs_are_previous_step_histories():
    p = sweagent_traj.parse(messages_doc(), "E_lm", "demo__demo-1")
    t = p.traj
    assert p.exact_field == "messages"
    assert t.traj_id == "E_lm/demo__demo-1" and t.task_id == "demo__demo-1"
    assert t.benchmark == "swe-bench" and t.exactness == "exact"
    assert t.scaffold == "swe-agent" and t.scaffold_version == "1.0.1" and t.model == "m32"
    # Step 2 is an autosubmission: no model call. Call 0 sees system and task only; call 1 sees
    # the processed history stored after step 0.
    assert len(t.calls) == 2
    assert _roles(t, t.calls[0]) == ["system", "user"]
    assert [t.msgs[i].content for i in t.calls[1].input][-1] == "OBSERVATION:\nf"
    assert [t.msgs[c.output].content for c in t.calls] == ["t0\nls", "t1\ncat f"]
    f = t.flags
    assert f["history_processors"] == ["last_n_observations"]
    assert f["autosubmit_steps"] == 1 and f["api_calls"] == 3 and f["hidden_calls"] == 1
    assert f["tokens_sent"] == 90 and f["final_kind"] == "published"


def test_messages_layout_published_history_keeps_unelided_observation():
    t = sweagent_traj.parse(messages_doc(), "E_lm", "demo__demo-1").traj
    final = [t.msgs[i].content for i in t.final_transcript]
    assert len(final) == 8 and "OBSERVATION:\nf" in final
    assert "Old environment output: (1 lines omitted)" not in final
    assert t.final_transcript[:4] == t.calls[1].input


def test_query_layout_markers_stay_out_of_content():
    p = sweagent_traj.parse(query_doc(), "E_cc", "demo__demo-2")
    t = p.traj
    assert p.exact_field == "query"
    assert len(t.calls) == 2
    c0, c1 = t.calls
    # The marked and unmarked task message are one message once markers are removed.
    assert c1.input[:2] == c0.input
    assert t.final_transcript[:4] == c1.input
    assert _roles(t, c1) == ["system", "user", "assistant", "tool"]
    tool = t.msgs[c1.input[3]]
    assert tool.content == "f" and tool.tool_call_id == "c1"
    a0 = t.msgs[c1.input[2]]
    assert a0.tool_calls == (("bash", '{"command":"ls"}'),) and a0.content == "t0"
    assert t.msgs[c0.output].sha == a0.sha
    assert t.msgs[c1.output].tool_calls == (("submit", "{}"),)
    f = t.flags
    assert f["cache_control_positions"] == [[1], [1, 3]]
    assert f["history_processors"] == ["cache_control"]
    assert f["autosubmit_steps"] == 1 and f["hidden_calls"] == 0


def test_query_layout_is_append_only_after_marker_removal():
    t = sweagent_traj.parse(query_doc(), "E_cc", "demo__demo-2").traj
    prev = t.calls[0].input
    assert t.calls[1].input[: len(prev)] == prev


def test_missing_exact_field_and_unknown_keys_fail_loudly():
    d = messages_doc()
    for s in d["trajectory"]:
        del s["messages"]
    with pytest.raises(sweagent_traj.NoExactInput):
        sweagent_traj.parse(d, "E", "x__x-1")
    d = query_doc()
    d["trajectory"][0]["query"][0]["surprise"] = 1
    with pytest.raises(sweagent_traj.ParseError, match="surprise"):
        sweagent_traj.parse(d, "E", "x__x-1")
    d = query_doc()
    d["trajectory"][0]["query"][1]["content"] = [{"type": "image_url", "image_url": "u"}]
    t = sweagent_traj.parse(d, "E", "x__x-1").traj
    assert t.flags["nontext_parts"] == 1


def test_messages_layout_rejects_inconsistent_first_step():
    d = messages_doc()
    d["trajectory"][0]["messages"] = d["trajectory"][0]["messages"][:3]
    with pytest.raises(sweagent_traj.ParseError):
        sweagent_traj.parse(d, "E", "x__x-1")


def test_no_calls_is_a_drop_reason():
    d = query_doc()
    d["trajectory"] = d["trajectory"][2:]
    p = sweagent_traj.parse(d, "E", "x__x-1")
    assert sweagent_traj.drop_reason(p) == "no_calls"
    assert sweagent_traj.drop_reason(sweagent_traj.parse(query_doc(), "E", "x")) is None
