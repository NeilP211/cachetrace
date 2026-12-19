"""Break detection and the cause classifier (oracle 7: injection of known causes)."""

import json

import numpy as np
import pytest

from cachetrace import breaks
from cachetrace.experiments import e3_breaks as e3
from cachetrace.render import ChatMLGeneric
from cachetrace.reuse import CallRecord
from cachetrace.schema import Call, Message, MessageTable, Trajectory
from cachetrace.tokens import TokenStore

M = Message.make


def traj(inputs: list[list[Message]]) -> Trajectory:
    """A trajectory whose call k sends ``inputs[k]`` (messages deduplicated)."""
    table = MessageTable()
    calls = [Call(k, [table.add(m) for m in inp]) for k, inp in enumerate(inputs)]
    t = Trajectory("t", "d", "s", None, None, None, None, "exact", table.msgs, calls)
    t.validate()
    return t


def cause(prev: list[Message], cur: list[Message], *more: list[Message], tokens=None):
    t = traj([*more, prev, cur])
    return breaks.classify(t, len(more), len(more) + 1, tokens)


SYS = M("system", "You are an agent.")
TASK = M("user", "Fix the bug.")
A1 = M("assistant", "look", None, (("bash", '{"c":"ls"}'),))
O1 = M("tool", "a.py\nb.py\nc.py", tool_call_id="1")
A2 = M("assistant", "read", None, (("bash", '{"c":"cat a.py"}'),))
O2 = M("tool", "print(1)\nprint(2)", tool_call_id="2")
A3 = M("assistant", "edit", None, (("bash", '{"c":"sed"}'),))
O3 = M("tool", "done", tool_call_id="3")
BASE = [SYS, TASK, A1, O1, A2, O2]


def record(idx, thread, n, lcp_thread):
    return CallRecord(idx, thread, n, 0, lcp_thread, 0, None, None)


def test_detect_uses_the_previous_call_of_the_same_thread():
    recs = [
        record(0, 0, 100, 0),
        record(1, 0, 150, 100),  # extends call 0
        record(2, 1, 40, 0),  # new thread: not a break
        record(3, 0, 160, 120),  # 30 tokens of call 1 lost
        record(4, 1, 30, 20),  # 20 tokens of call 2 lost
    ]
    assert breaks.detect(recs) == [breaks.Break(3, 1, 30), breaks.Break(4, 2, 20)]
    assert breaks.thread_starts(recs) == [2]


def test_a_new_thread_with_the_same_task_is_compared_with_the_previous_call():
    recs = [
        CallRecord(0, 0, 100, 0, 0, 0, None, None),
        CallRecord(1, 1, 90, 5, 0, 5, 0, None),  # new thread, 95 tokens of call 0 lost
        CallRecord(2, 2, 50, 0, 0, 0, None, None),  # new thread, another task
    ]
    task = [False, True, False]
    assert breaks.detect(recs, task) == [breaks.Break(1, 0, 95)]
    assert breaks.thread_starts(recs, task) == [2]
    other = M("user", "Summarize the session in five words.")
    t = traj([[SYS, TASK, A1], [M("system", "new"), TASK, A1], [SYS, other]])
    assert breaks.same_task(t) == [False, True, False]


def test_tools_changed_and_reordered():
    t1 = M("tools", json.dumps([{"name": "a"}, {"name": "b"}]))
    t2 = M("tools", json.dumps([{"name": "b"}, {"name": "a"}]))
    t3 = M("tools", json.dumps([{"name": "a"}, {"name": "c"}]))
    assert cause([t1, *BASE], [t2, *BASE, A3]) == breaks.Cause("tools_changed", "reordered")
    assert cause([t1, *BASE], [t3, *BASE, A3]) == breaks.Cause("tools_changed", "changed")
    assert cause(BASE, [t1, *BASE]).name == "tools_changed"


@pytest.mark.parametrize(
    "old,new,sub",
    [
        ("Agent.\nDate: 2026-12-14 10:01", "Agent.\nDate: 2026-12-14 10:02", "timestamp"),
        ("Agent.\nOn branch main\nnothing", "Agent.\nOn branch fix\nnothing", "env_state"),
        ("cwd: /repo/a\nAgent.", "cwd: /repo/b\nAgent.", "env_state"),
        ("You are an agent.", "You are a careful agent.", "other"),
    ],
)
def test_system_dynamic_subcauses(old, new, sub):
    got = cause([M("system", old), *BASE[1:]], [M("system", new), *BASE[1:], A3])
    assert got == breaks.Cause("system_dynamic", sub)


def test_history_elided_with_and_without_marker():
    marker = M("tool", "Old environment output: (3 lines omitted)", tool_call_id="1")
    elided = [SYS, TASK, A1, marker, A2, O2, A3, O3]
    assert cause(BASE, elided) == breaks.Cause("history_elided", "marker")
    shorter = M("tool", "a.py", tool_call_id="1")
    assert cause(BASE, [SYS, TASK, A1, shorter, A2, O2, A3]) == breaks.Cause("history_elided")
    # A longer replacement is not an elision.
    longer = M("tool", O1.content + "\nd.py", tool_call_id="1")
    assert cause(BASE, [SYS, TASK, A1, longer, A2, O2, A3]).name == "unknown"


def test_history_truncated_needs_the_rest_to_align():
    assert cause(BASE, [SYS, TASK, A2, O2, A3, O3]) == breaks.Cause("history_truncated")
    # Nothing of the old input survives after the gap: not a truncation.
    assert cause(BASE, [SYS, TASK, A3, O3]).name == "unknown"


def test_compaction():
    s = M("user", "[summary of the work so far]")
    a4 = M("assistant", "test", None, (("bash", '{"c":"pytest"}'),))
    long = [SYS, TASK, A1, O1, A2, O2, A3, O3]
    assert cause(long, [SYS, TASK, s, a4]) == breaks.Cause("compaction")
    # A second compaction replaces the summary by a shorter one: still compaction.
    s2 = M("user", "[summary]")
    assert cause([SYS, TASK, s, *long[2:]], [SYS, TASK, s2, a4]) == breaks.Cause("compaction")
    # A drop of three messages is not enough.
    assert cause(long, [SYS, TASK, s, A3, O3]).name != "compaction"


def test_reasoning_dropped():
    r1 = M("assistant", "look", "I should list files.", A1.tool_calls)
    think = M("assistant", "<think>\nlist files\n</think>\n\nlook", None, A1.tool_calls)
    prev = [SYS, TASK, r1, O1]
    assert cause(prev, [SYS, TASK, A1, O1, A2, O2]) == breaks.Cause("reasoning_dropped")
    assert cause([SYS, TASK, think, O1], [SYS, TASK, A1, O1, A2]).name == "reasoning_dropped"


def test_retry_or_fork():
    assert cause(BASE, BASE[:4]) == breaks.Cause("retry_or_fork")  # strict prefix
    # Equal to an older call's input (not a prefix of the previous one).
    other = [SYS, TASK, A1, O1, A3]
    assert cause(BASE, other, other).name == "retry_or_fork"
    fork = M("assistant", "another try", None, (("bash", '{"c":"pwd"}'),))
    assert cause(BASE, [SYS, TASK, A1, O1, fork]).name == "unknown"


def test_metadata_only_needs_token_equality():
    o1b = M("tool", O1.content, tool_call_id="other id")  # tool_call_id is not rendered
    prev, cur = BASE, [SYS, TASK, A1, o1b, A2, O2, A3]
    assert cause(prev, cur).name == "unknown"  # without tokens it looks like a content change

    def tokens(m):
        return np.frombuffer((m.role + m.content).encode(), dtype=np.uint8)

    assert cause(prev, cur, tokens=tokens) == breaks.Cause("metadata_only")


def test_first_rule_wins():
    # The system message changes and an observation is elided: system_dynamic comes first.
    marker = M("tool", "Old environment output: (3 lines omitted)", tool_call_id="1")
    prev = [M("system", "Time 10:01"), TASK, A1, O1, A2, O2]
    cur = [M("system", "Time 10:02"), TASK, A1, marker, A2, O2, A3]
    assert cause(prev, cur) == breaks.Cause("system_dynamic", "timestamp")


def test_injection_helpers():
    r = [M("assistant", f"s{k}", f"why {k}", (("bash", f'{{"c":"{k}"}}'),)) for k in range(3)]
    o = [M("tool", f"out {k}", tool_call_id=str(k)) for k in range(3)]
    t = traj([[SYS, TASK], [SYS, TASK, r[0], o[0]], [SYS, TASK, r[0], o[0], r[1], o[1]]])
    d = breaks.drop_old_reasoning(t)
    newest = [d.msgs[i] for i in d.calls[2].input if d.msgs[i].role == "assistant"]
    assert [m.reasoning for m in newest] == [None, "why 1"]
    assert d.flags["transform"]["name"] == "drop_old_reasoning"
    retry = breaks.insert_retries(t, every=2)
    assert [c.idx for c in retry.calls] == [0, 1, 2, 3]
    assert retry.calls[3].input == retry.calls[1].input


# ---------------------------------------------------------------- injection test (oracle 7)


def synthetic(i: int, steps: int) -> Trajectory:
    """Append-only: tools, system, task, then (assistant with reasoning, tool output) pairs."""
    table = MessageTable()
    tools = json.dumps([{"name": n, "description": f"run {n}"} for n in ("bash", "edit", "view")])
    final = [
        table.add(M("tools", tools)),
        table.add(M("system", f"You are a coding agent working on repository {i}.")),
        table.add(M("user", f"Task {i}: the parser drops the last line of input files.")),
    ]
    calls = []
    for k in range(steps):
        a = M("assistant", f"Step {k}: inspect.", f"I need to look at part {k}.", (("bash", "{}"),))
        calls.append(Call(k, list(final), None, None, 1000.0 + 21.0 * k + i))
        calls[-1].output = table.add(a)
        final.append(calls[-1].output)
        lines = "\n".join(f"file_{k}_{j}.py: line {j} of output {k} for task {i}" for j in range(6))
        final.append(table.add(M("tool", lines, tool_call_id=f"c{k}")))
    t = Trajectory(
        f"syn-{i}", "mini_v2", "mini", None, "b", f"t{i}", "m", "append_only_by_design",
        table.msgs, calls, final, {"entry": "E"},
    )  # fmt: skip
    t.validate()
    return t


def test_injection_recall_and_precision_per_cause():
    store, renderer = TokenStore("qwen3"), ChatMLGeneric()
    settings = {
        "window_tokens": 700,
        "compaction_trigger_tokens": 900,
        "compaction_summary_ratio": 0.2,
        "clock_period_s": 60.0,
        "retry_every": 4,
        "keep_last": 5,
    }
    trajs = [synthetic(i, 10 + i % 5) for i in range(12)]
    result = e3.injection(trajs, store, renderer, settings)
    assert result["trajectories"] == 12 and result["skipped_baseline_breaks"] == 0
    per = result["per_cause"]
    print()
    for name, row in per.items():
        print(
            f"injection {name}: injected {row['injected']} predicted {row['predicted']} "
            f"precision {row['precision']} recall {row['recall']}"
        )
    injected = {c for c, row in per.items() if row["injected"]}
    assert injected == {
        "tools_changed",
        "system_dynamic",
        "history_elided",
        "history_truncated",
        "compaction",
        "reasoning_dropped",
        "retry_or_fork",
    }
    for inj in result["per_injection"].values():
        assert inj["breaks"] > 0, inj
    cfg = e3.load_config()
    merged, target = set(cfg["merged_into_unknown"]), cfg["recall_target"]
    for c in injected:
        if per[c]["recall"] < target:
            assert c in merged, f"{c}: recall {per[c]['recall']} under {target} and not merged"
    assert e3.merge_check(per, merged, target) == []


def test_merge_check_flags_unmerged_low_recall():
    per = {
        "compaction": {"injected": 10, "recall": 0.5},
        "metadata_only": {"injected": 0, "recall": None},
    }
    assert e3.merge_check(per, set(), 0.95) == ["compaction"]
    assert e3.merge_check(per, {"compaction"}, 0.95) == []
