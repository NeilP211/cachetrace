import copy

import pytest

from cachetrace.loaders import mini_v2
from cachetrace.schema import Usage


def test_chat_layout_calls_and_inputs(chat_doc):
    p = mini_v2.parse(chat_doc, "E1")
    t = p.traj
    assert p.prefix_ok, p.prefix_failures
    assert t.traj_id == "E1/demo__demo-1"
    assert t.task_id == "demo__demo-1" and t.benchmark == "swe-bench"
    assert t.exactness == "append_only_by_design"
    assert t.model == "vendor/model-a" and t.scaffold_version == "2.1.0"
    assert [c.idx for c in t.calls] == [0, 1, 2]
    assert [len(c.input) for c in t.calls] == [2, 4, 7]
    roles = [t.msgs[i].role for i in t.calls[2].input]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "user"]
    assert t.msgs[1].content == "Fix bug."
    assert [t.msgs[c.output].role for c in t.calls] == ["assistant"] * 3
    assert t.final_transcript == t.calls[2].input + [t.calls[2].output]
    assert [c.t_end for c in t.calls] == [100.0, 101.0, 103.0]


def test_chat_layout_usage_mapping(chat_doc):
    t = mini_v2.parse(chat_doc, "E1").traj
    assert t.calls[0].usage == Usage(50, 7, 0, 48, "P1")
    assert t.calls[1].usage == Usage(70, 9, 48, None, "P2")
    # No cache_read field: cached comes from prompt_tokens_details.
    assert t.calls[2].usage == Usage(95, 4, 64, None, None)
    a0 = t.msgs[t.calls[0].output]
    assert a0.reasoning == "think" and a0.tool_calls == (("bash", '{"command":"ls"}'),)
    assert t.msgs[t.calls[2].output].reasoning == "ok"
    assert t.msgs[t.calls[1].output].content == ""


def test_chat_layout_flags(chat_doc):
    f = mini_v2.parse(chat_doc, "E1").traj.flags
    assert f["layout"] == "chat"
    assert f["api_calls"] == 4 and f["hidden_calls"] == 1
    assert f["format_error_msgs"] == 1
    assert f["set_cache_control"] == "default_end"
    assert f["tools_recorded"] is False
    assert f["calls_missing_usage"] == 0


def test_responses_layout(responses_doc):
    p = mini_v2.parse(responses_doc, "E2")
    t = p.traj
    assert p.prefix_ok, p.prefix_failures
    assert t.flags["layout"] == "responses" and t.flags["tools_recorded"]
    assert len(t.calls) == 2
    first = t.msgs[t.calls[0].input[0]]
    assert first.role == "tools" and first.content.startswith('[{"name":"bash"')
    assert [t.msgs[i].role for i in t.calls[1].input] == [
        "tools",
        "system",
        "user",
        "assistant",
        "tool",
    ]
    a = t.msgs[t.calls[0].output]
    assert (a.content, a.reasoning) == ("Listing.", "plan")
    assert a.tool_calls == (("bash", '{"command":"ls"}'),)
    tool = t.msgs[t.calls[1].input[-1]]
    assert tool.tool_call_id == "k1" and tool.content == "a.py"
    assert t.calls[0].usage == Usage(40, 5, 0, None, None)
    assert t.calls[1].usage == Usage(60, 3, 32, None, None)
    assert t.flags["hidden_calls"] == 0


@pytest.mark.parametrize("doc_name", ["chat_doc", "responses_doc"])
def test_each_call_input_extends_the_previous(doc_name, request):
    t = mini_v2.parse(request.getfixturevalue(doc_name), "E").traj
    for a, b in zip(t.calls, t.calls[1:], strict=False):
        assert b.input[: len(a.input)] == a.input
        assert b.input[len(a.input)] == a.output


def test_prefix_check_failures(chat_doc):
    orphan = copy.deepcopy(chat_doc)
    orphan["messages"][3]["tool_call_id"] = "nope"
    p = mini_v2.parse(orphan, "E")
    assert not p.prefix_ok and p.prefix_failures[0].startswith("orphan_tool_output")
    assert mini_v2.drop_reason(p) == "not_append_only"

    late_sys = copy.deepcopy(chat_doc)
    late_sys["messages"].insert(5, {"role": "system", "content": "summary"})
    assert any(f.startswith("late_system") for f in mini_v2.parse(late_sys, "E").prefix_failures)

    order = copy.deepcopy(chat_doc)
    order["messages"][4]["extra"]["timestamp"] = 99.0
    assert any(f.startswith("timestamp_order") for f in mini_v2.parse(order, "E").prefix_failures)

    exit_mid = copy.deepcopy(chat_doc)
    exit_mid["messages"].insert(4, {"role": "exit", "content": ""})
    assert any(f.startswith("exit_not_last") for f in mini_v2.parse(exit_mid, "E").prefix_failures)


def test_drop_reasons_no_calls_and_missing_usage(chat_doc):
    no_calls = copy.deepcopy(chat_doc)
    no_calls["messages"] = no_calls["messages"][:2]
    assert mini_v2.drop_reason(mini_v2.parse(no_calls, "E")) == "no_calls"
    no_usage = copy.deepcopy(chat_doc)
    for m in no_usage["messages"]:
        if m.get("role") == "assistant":
            del m["extra"]["response"]
    assert mini_v2.drop_reason(mini_v2.parse(no_usage, "E")) == "missing_usage"
    assert mini_v2.drop_reason(mini_v2.parse(chat_doc, "E")) is None


def test_unknown_shape_is_a_parse_error(chat_doc):
    bad = copy.deepcopy(chat_doc)
    bad["messages"].insert(2, {"role": "narrator", "content": "x"})
    with pytest.raises(mini_v2.ParseError):
        mini_v2.parse(bad, "E")


def test_nontext_parts_become_placeholders(chat_doc):
    d = copy.deepcopy(chat_doc)
    d["messages"][1]["content"].append({"type": "image_url", "image_url": {"url": "x"}})
    t = mini_v2.parse(d, "E").traj
    assert t.msgs[1].content.startswith("Fix bug.[nontext:")
    assert t.flags["nontext_parts"] == 1


def test_identical_messages_are_stored_once(chat_doc):
    d = copy.deepcopy(chat_doc)
    d["messages"][5]["content"] = "a.py"
    d["messages"][5]["tool_call_id"] = "c1"  # identical to message 3
    d["messages"][4]["tool_calls"][0]["id"] = "c1"
    t = mini_v2.parse(d, "E").traj
    inp = t.calls[2].input
    assert inp[3] == inp[5]
    assert len(t.msgs) == 7
    t.validate()


def test_null_cached_with_full_text_split_reads_as_zero():
    def resp(cached, text, prompt=100, read=None):
        return {
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": 5,
                "cache_read_input_tokens": read,
                "prompt_tokens_details": {"cached_tokens": cached, "text_tokens": text},
            }
        }

    assert mini_v2.chat_usage(resp(None, 100)).cached == 0
    assert mini_v2.cached_from_text_split(resp(None, 100))
    # Text split does not cover the prompt: the read count stays unknown.
    assert mini_v2.chat_usage(resp(None, 60)).cached is None
    assert not mini_v2.cached_from_text_split(resp(None, None))
    # A reported read count is never replaced.
    assert mini_v2.chat_usage(resp(40, 60)).cached == 40
    assert not mini_v2.cached_from_text_split(resp(40, 60))


def test_null_cached_text_split_is_counted(chat_doc):
    doc = copy.deepcopy(chat_doc)
    n = 0
    for m in doc["messages"]:
        r = (m.get("extra") or {}).get("response")
        if isinstance(r, dict) and n == 0:
            u = r["usage"]
            u.pop("cache_read_input_tokens", None)
            u["prompt_tokens_details"] = {"cached_tokens": None, "text_tokens": u["prompt_tokens"]}
            n += 1
    t = mini_v2.parse(doc, "E1").traj
    assert t.flags["cached_null_text_split"] == 1
    assert t.calls[0].usage.cached == 0
