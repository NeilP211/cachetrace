"""Counterfactual transforms and the append-only reconstruction (oracles 6 and 10)."""

import json
import math

import pytest

from cachetrace import reconstruct, transforms
from cachetrace.render import ChatMLGeneric
from cachetrace.schema import Call, Message, MessageTable, Trajectory
from cachetrace.tokens import TokenStore

MARK = "Old environment output: ({n} lines omitted)"


def obs_text(k: int, lines: int = 3) -> str:
    return "\n".join(f"observation {k} line {j}" for j in range(lines))


def append_only(n_steps: int, *, tools: bool = False, lines: int = 3, times=True) -> Trajectory:
    """system, task, then (assistant k, tool k) pairs; call k sends all before assistant k."""
    table = MessageTable()
    final = []
    if tools:
        final.append(table.add(Message.make("tools", json.dumps([{"a": 1}, {"b": 2}, {"c": 3}]))))
    final.append(table.add(Message.make("system", "You are a helpful agent.")))
    final.append(table.add(Message.make("user", "Fix the bug in module x.")))
    calls = []
    for k in range(n_steps):
        call = (("bash", f'{{"c":"ls {k}"}}'),)
        a = table.add(Message.make("assistant", f"step {k}", None, call))
        calls.append(Call(k, list(final), a, None, 1000.0 + 25.0 * k if times else None, None))
        final.append(a)
        final.append(table.add(Message.make("tool", obs_text(k, lines), tool_call_id=f"c{k}")))
    t = Trajectory(
        "t1",
        "mini_v2",
        "mini",
        None,
        "bench",
        "task-1",
        "m",
        "append_only_by_design",
        table.msgs,
        calls,
        final,
        {"entry": "E"},
    )
    t.validate()
    return t


def shas(t: Trajectory, call: Call) -> list[str]:
    return [t.msgs[i].sha for i in call.input]


def first_changed(a: Trajectory, b: Trajectory) -> int | None:
    for ca, cb in zip(a.calls, b.calls, strict=True):
        if shas(a, ca) != shas(b, cb):
            return ca.idx
    return None


def extends(t: Trajectory, prev: Call, cur: Call) -> bool:
    p, c = shas(t, prev), shas(t, cur)
    return c[: len(p)] == p


@pytest.fixture(scope="module")
def store():
    return TokenStore("qwen3")


@pytest.fixture(scope="module")
def renderer():
    return ChatMLGeneric()


# ---------------------------------------------------------------- reconstruction


def test_append_only_reconstruction_reproduces_exact_calls():
    t = append_only(6)
    msgs = [t.msgs[i] for i in t.final_transcript]
    calls = reconstruct.append_only(msgs)
    assert [c.input for c in calls] == [list(range(len(c.input))) for c in calls]
    r = reconstruct.append_only_trajectory(t)
    assert r.exactness == "reconstructed" and r.flags["reconstructed_by"] == "append_only"
    assert [shas(r, c) for c in r.calls] == [shas(t, c) for c in t.calls]
    assert [r.msgs[c.output].sha for c in r.calls] == [t.msgs[c.output].sha for c in t.calls]
    r.validate()


# ---------------------------------------------------------------- elision


def test_elide_keep_last_inf_is_identity():
    t = append_only(9)
    e = transforms.elide_observations(t, keep_last=math.inf)
    assert [shas(e, c) for c in e.calls] == [shas(t, c) for c in t.calls]
    assert e.exactness == t.exactness and e.flags["transform"]["name"] == "elide_observations"
    assert t.flags.get("transform") is None  # the input is not modified


def test_elide_first_changed_call_and_marker():
    t = append_only(9)
    e = transforms.elide_observations(t, keep_last=2)
    # Call k sends the task plus k observations; with n = 2 the first elision happens when
    # the observation count reaches n + 2 (task never elided), i.e. at call 3.
    assert first_changed(t, e) == 3
    c3 = e.calls[3]
    texts = [e.msgs[i].content for i in c3.input]
    assert texts[1] == "Fix the bug in module x."  # the instance template is never elided
    assert texts[3] == MARK.format(n=3)  # observation 0 elided, line count kept
    assert texts[5] == obs_text(1) and texts[7] == obs_text(2)
    elided = e.msgs[c3.input[3]]
    assert elided.role == "tool" and elided.tool_call_id == "c0"
    # Every call keeps exactly the last n observations after the template.
    for c in e.calls:
        obs = [e.msgs[i] for i in c.input if e.msgs[i].role == "tool"]
        assert sum(not m.content.startswith("Old environment") for m in obs) == min(len(obs), 2)
    e.validate()


def test_elide_batch_follows_polling():
    t = append_only(9)
    e = transforms.elide_observations(t, keep_last=2, batch=2)
    # last_removed = floor(n_obs / 2) * 2 - 2 must reach 2: n_obs = 4 at call 3.
    assert first_changed(t, e) == 3
    # Between boundary updates each call extends the previous one.
    assert extends(e, e.calls[3], e.calls[4])
    assert not extends(e, e.calls[4], e.calls[5])
    assert extends(e, e.calls[5], e.calls[6])
    with pytest.raises(ValueError):
        transforms.elide_observations(t, keep_last=0)


def test_elide_counts_lines_like_splitlines():
    t = append_only(4, lines=1)
    e = transforms.elide_observations(t, keep_last=1)
    assert first_changed(t, e) == 2
    assert e.msgs[e.calls[2].input[3]].content == MARK.format(n=1)


# ---------------------------------------------------------------- window and compaction


def call_tokens(t, c, store, renderer):
    return len(store.call_ids(renderer.chunks(t, c)))


def test_truncate_window_first_change_and_budget(store, renderer):
    t = append_only(10)
    sizes = [call_tokens(t, c, store, renderer) for c in t.calls]
    limit = sizes[5]
    w = transforms.truncate_window(t, limit, store, renderer)
    assert first_changed(t, w) == 6  # the first call over the limit
    for c in w.calls:
        assert call_tokens(w, c, store, renderer) <= limit
        texts = [w.msgs[i].content for i in c.input]
        assert texts[:2] == ["You are a helpful agent.", "Fix the bug in module x."]
        roles = [w.msgs[i].role for i in c.input[2:]]
        assert roles == ["assistant", "tool"] * (len(roles) // 2)  # whole turns only
    # The newest turn is never dropped.
    last = w.calls[-1]
    assert last.input[-2:] == t.calls[-1].input[-2:]


def test_compact_first_change_summary_length_and_append_only(store, renderer):
    t = append_only(12, lines=20)
    sizes = [call_tokens(t, c, store, renderer) for c in t.calls]
    trigger = sizes[6]
    c = transforms.compact(t, trigger, 0.2, store, renderer)
    assert first_changed(t, c) == 7  # the first call over the trigger
    info = c.flags["transform"]
    assert info["compactions"] and info["compactions"][0]["call"] == 7
    first = info["compactions"][0]
    assert first["summary_tokens"] == round(0.2 * first["replaced_tokens"])
    c7 = c.calls[7]
    roles = [c.msgs[i].role for i in c7.input]
    # head (system, task), the summary, then the newest turn
    assert roles == ["system", "user", "user", "assistant", "tool"]
    summary = c.msgs[c7.input[2]].content
    assert summary.count(" the") == first["summary_tokens"]
    for k in range(8, 12):
        if k in {x["call"] for x in info["compactions"]}:
            continue
        assert extends(c, c.calls[k - 1], c.calls[k])
    for call in c.calls:
        assert call_tokens(c, call, store, renderer) <= trigger or call.idx in {
            x["call"] for x in info["compactions"]
        }


def test_compact_requires_append_only(store, renderer):
    t = append_only(4)
    t.calls[2].input = t.calls[2].input[:2] + t.calls[2].input[4:]
    with pytest.raises(ValueError):
        transforms.compact(t, 10, 0.2, store, renderer)


# ---------------------------------------------------------------- dynamic system and tools


@pytest.mark.parametrize("where", ["start", "end", "last_user"])
def test_dynamic_system_positions(where):
    t = append_only(8)  # calls 25 s apart starting at t = 1000 s
    d = transforms.dynamic_system(t, where, period_s=60.0)
    assert first_changed(t, d) == 0  # every call carries the line
    for c in d.calls:
        texts = [d.msgs[i].content for i in c.input]
        if where == "start":
            assert texts[0].startswith("Current date and time: ")
        elif where == "end":
            assert texts[0].splitlines()[-1].startswith("Current date and time: ")
        else:
            assert texts[-1].splitlines()[-1].startswith("Current date and time: ")
    # 60 s buckets of the call times 1000, 1025, ..., 1175 start at 960, 1020, 1020, 1020,
    # 1080, 1080, 1140, 1140: the bucket changes at calls 1, 4 and 6.
    breaks = [k for k in range(1, 8) if not extends(d, d.calls[k - 1], d.calls[k])]
    if where == "last_user":
        # The line moves to the newest message on every call, so every call breaks at the tail.
        assert breaks == list(range(1, 8))
    else:
        assert breaks == [1, 4, 6]


def test_dynamic_system_needs_a_clock():
    t = append_only(3, times=False)
    with pytest.raises(ValueError):
        transforms.dynamic_system(t, "start")
    d = transforms.dynamic_system(t, "start", synthetic_gap_s=30.0)
    assert d.flags["transform"]["clock"] == "synthetic"


def test_reorder_tools_keeps_the_set_and_is_seeded():
    t = append_only(6, tools=True)
    a = transforms.reorder_tools(t, seed=1)
    b = transforms.reorder_tools(t, seed=1)
    assert [shas(a, c) for c in a.calls] == [shas(b, c) for c in b.calls]
    orders = set()
    for c in a.calls:
        tools = json.loads(a.msgs[c.input[0]].content)
        assert sorted(json.dumps(x) for x in tools) == sorted(
            json.dumps(x) for x in json.loads(t.msgs[t.calls[0].input[0]].content)
        )
        orders.add(json.dumps(tools))
        assert shas(a, c)[1:] == shas(t, t.calls[c.idx])[1:]  # only the tools message changes
    assert len(orders) > 1
    no_tools = transforms.reorder_tools(append_only(3), seed=1)
    assert first_changed(append_only(3), no_tools) is None


# ---------------------------------------------------------------- check against a scaffold


def sweagent_like(n_steps: int, n: int) -> Trajectory:
    """Exact calls written out with SWE-agent's last_n_observations rule by hand."""
    table = MessageTable()
    sys_i = table.add(Message.make("system", "sys"))
    task_i = table.add(Message.make("user", "task"))
    acts = [table.add(Message.make("assistant", f"a{k}")) for k in range(n_steps)]
    obs = [table.add(Message.make("user", f"o{k}\nline")) for k in range(n_steps)]
    marker = table.add(Message.make("user", MARK.format(n=2)))
    final = [sys_i, task_i]
    for k in range(n_steps):
        final += [acts[k], obs[k]]
    calls = []
    for k in range(n_steps):
        # call k sees the task plus observations 0..k-1; keep the task and the last n.
        inp = [sys_i, task_i]
        for j in range(k):
            inp += [acts[j], obs[j] if j >= k - n else marker]
        calls.append(Call(k, inp, acts[k]))
    flags = {
        "entry": "lm",
        "final_kind": "published",
        "history_processor_config": [{"type": "last_n_observations", "n": n, "polling": 1}],
    }
    t = Trajectory(
        "lm/x",
        "sweagent",
        "swe-agent",
        "1.0.1",
        "swe-bench",
        "x",
        "m",
        "exact",
        table.msgs,
        calls,
        final,
        flags,
    )
    t.validate()
    return t


def test_transform_check_matches_handwritten_scaffold_calls():
    t = sweagent_like(9, 3)
    r = transforms.check_against_exact(t)
    assert r["calls"] == 9 and r["message_exact"] == 9 and r["differences"] == {}


def test_transform_check_reports_difference_types():
    t = sweagent_like(6, 3)
    # Pretend the scaffold kept one more observation at call 5 and stopped one call early.
    t.calls[5].input = list(t.calls[4].input) + t.calls[5].input[len(t.calls[4].input) :]
    t.calls.append(Call(6, list(t.calls[5].input), None))
    r = transforms.check_against_exact(t)
    assert r["calls"] == 7 and r["message_exact"] == 5
    assert set(r["differences"]) == {"elision_differs", "no_reconstructed_call"}
