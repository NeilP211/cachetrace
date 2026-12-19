"""Prefix breaks and their causes.

``detect`` works on token-level call records: a call breaks when its common prefix with the
previous call of its thread is shorter than that call (``lcp_thread < n_prev``). The lost tokens
of the break are ``n_prev - lcp_thread``. The thread rule (``reuse.assign_threads``) opens a new
thread whenever the inputs diverge in their first messages or before half of the earlier input,
so a changed tools or system message, a truncation or a compaction would never be a break. With
``same_task`` (``same_task(traj)``), a call that opens a new thread but sends the same first user
message (the task) as the call just before it continues that call's conversation and is compared
with it (``lcp_prev < n_prev``). Other thread starts are new conversations, never breaks;
``thread_starts`` lists them so their number is visible.

``classify`` works on the two message lists and returns the first cause whose rule matches:

- ``metadata_only``: messages differ by sha but render to the same tokens (needs ``tokens``).
- ``tools_changed``: the tools message differs; sub-cause ``reordered`` when the parsed tool
  lists hold the same items, else ``changed``.
- ``system_dynamic``: a system message differs; sub-cause from the changed lines: ``timestamp``
  (date or time), ``env_state`` (git status, working directory, file listing), else ``other``.
- ``history_elided``: the current input has at least as many messages as the previous one (a
  one-for-one replacement), and at the divergence both hold a user or tool message and the
  current one is shorter or matches a known elision template (sub-cause ``marker``; a short
  observation can be shorter than its marker).
- ``history_truncated``: a contiguous run of earlier messages is absent and at least one later
  message of the previous input follows in the same order.
- ``compaction``: the message count drops by at least 4 and a message that is not in the previous
  input appears at or after the divergence, before the last message.
- ``reasoning_dropped``: an assistant message loses its reasoning field or think block.
- ``retry_or_fork``: the input equals an earlier call's input or is a strict prefix of the
  previous input.
- ``unknown``: none of the above.

The divergence is the first position where the two inputs hold different messages; with
``tokens``, messages that render to the same tokens count as the same.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .loaders.open_swe_traces import ELISION_MARKERS
from .schema import Call, Message, MessageTable, Trajectory

CAUSES = (
    "metadata_only",
    "tools_changed",
    "system_dynamic",
    "history_elided",
    "history_truncated",
    "compaction",
    "reasoning_dropped",
    "retry_or_fork",
    "unknown",
)
COMPACTION_MIN_DROP = 4

TIMESTAMP_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}|\b\d{1,2}:\d{2}(?::\d{2})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b"
    r"|\b1[6-9]\d{8}\b"
)
ENV_RE = re.compile(
    r"git status|On branch|Changes (?:not staged|to be committed)|Untracked files"
    r"|working director|current director|\bcwd\b|\bpwd\b"
    r"|^\s*[d-][rwx-]{9}\s|^total \d+$",
    re.I | re.M,
)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


@dataclass(frozen=True)
class Cause:
    name: str
    sub: str | None = None

    @property
    def label(self) -> str:
        return self.name if self.sub is None else f"{self.name}/{self.sub}"


@dataclass(frozen=True)
class Break:
    cur: int  # position of the breaking call in the trajectory
    prev: int  # position of the previous call of its thread
    lost: int  # n_prev - lcp_thread


def _first_user(traj: Trajectory, call: Call) -> int | None:
    return next((i for i in call.input if traj.msgs[i].role == "user"), None)


def same_task(traj: Trajectory) -> list[bool]:
    """Per call: it sends the same first user message as the call just before it."""
    first = [_first_user(traj, c) for c in traj.calls]
    return [i > 0 and first[i] is not None and first[i] == first[i - 1] for i in range(len(first))]


def detect(records: Sequence, same_task: Sequence[bool] | None = None) -> list[Break]:
    last: dict[int, int] = {}
    out = []
    for i, r in enumerate(records):
        j = last.get(r.thread)
        if j is not None:
            if r.lcp_thread < records[j].n_tokens:
                out.append(Break(i, j, records[j].n_tokens - r.lcp_thread))
        elif i and same_task is not None and same_task[i]:
            n = records[i - 1].n_tokens
            if r.lcp_prev < n:
                out.append(Break(i, i - 1, n - r.lcp_prev))
        last[r.thread] = i
    return out


def thread_starts(records: Sequence, same_task: Sequence[bool] | None = None) -> list[int]:
    """Positions after the first call that open a new conversation (a new thread that does not
    continue the previous call's task)."""
    seen = set()
    out = []
    for i, r in enumerate(records):
        if r.thread not in seen and i and not (same_task is not None and same_task[i]):
            out.append(i)
        seen.add(r.thread)
    return out


# ---------------------------------------------------------------- classifier


def _changed_lines(old: str, new: str) -> tuple[str, str]:
    """The whole lines of each text that contain the changed span."""
    n = min(len(old), len(new))
    i = next((k for k in range(n) if old[k] != new[k]), n)
    j = 0
    while j < n - i and old[len(old) - 1 - j] == new[len(new) - 1 - j]:
        j += 1
    start = old.rfind("\n", 0, i) + 1

    def end(s: str) -> int:
        k = s.find("\n", len(s) - j)
        return len(s) if k < 0 else k

    return old[start : end(old)], new[start : end(new)]


def _system_sub(old: str, new: str) -> str:
    spans = _changed_lines(old, new)
    if any(TIMESTAMP_RE.search(s) for s in spans):
        return "timestamp"
    if any(ENV_RE.search(s) for s in spans):
        return "env_state"
    return "other"


def _tool_items(text: str) -> list[str] | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    items = data.items() if isinstance(data, dict) else data
    if not isinstance(items, list) and not isinstance(data, dict):
        return None
    return sorted(json.dumps(x, sort_keys=True) for x in items)


def _has_reasoning(m: Message) -> bool:
    return bool(m.reasoning) or bool(THINK_RE.search(m.content))


def classify(
    traj: Trajectory,
    prev: int,
    cur: int,
    tokens: Callable[[Message], np.ndarray] | None = None,
) -> Cause:
    """Cause of the break between calls at positions ``prev`` and ``cur`` (module docstring)."""
    msgs = traj.msgs
    a, b = traj.calls[prev].input, traj.calls[cur].input

    def same(i: int, j: int) -> bool:
        return i == j or (tokens is not None and np.array_equal(tokens(msgs[i]), tokens(msgs[j])))

    n = min(len(a), len(b))
    p = next((k for k in range(n) if not same(a[k], b[k])), n)
    if p == len(a) and any(a[k] != b[k] for k in range(p)):
        return Cause("metadata_only")

    ta = [i for i in a if msgs[i].role == "tools"]
    tb = [i for i in b if msgs[i].role == "tools"]
    if len(ta) != len(tb) or any(not same(x, y) for x, y in zip(ta, tb, strict=True)):
        if ta and tb:
            old, new = _tool_items(msgs[ta[0]].content), _tool_items(msgs[tb[0]].content)
            if old is not None and old == new:
                return Cause("tools_changed", "reordered")
        return Cause("tools_changed", "changed")

    sa = [i for i in a if msgs[i].role == "system"]
    sb = [i for i in b if msgs[i].role == "system"]
    if len(sa) != len(sb) or any(not same(x, y) for x, y in zip(sa, sb, strict=True)):
        pairs = [(x, y) for x, y in zip(sa, sb, strict=False) if not same(x, y)]
        if pairs:
            old, new = msgs[pairs[0][0]].content, msgs[pairs[0][1]].content
        else:
            old, new = "", "\n".join(msgs[i].content for i in (sb if len(sb) > len(sa) else sa))
        return Cause("system_dynamic", _system_sub(old, new))

    if p < n and len(b) >= len(a):
        ma, mb = msgs[a[p]], msgs[b[p]]
        if ma.role == mb.role and ma.role in ("user", "tool"):
            marked = any(rx.search(mb.content) for rx in ELISION_MARKERS.values())
            if marked or len(mb.content) < len(ma.content):
                return Cause("history_elided", "marker" if marked else None)

    if p < len(b):
        for j in range(p + 1, len(a)):
            rest = len(a) - j
            if p + rest <= len(b) and all(same(a[j + k], b[p + k]) for k in range(rest)):
                return Cause("history_truncated")

    if len(a) - len(b) >= COMPACTION_MIN_DROP:
        old = set(a)
        if any(b[k] not in old for k in range(p, len(b) - 1)):
            return Cause("compaction")

    if p < n:
        ma, mb = msgs[a[p]], msgs[b[p]]
        if (
            ma.role == mb.role == "assistant"
            and _has_reasoning(ma)
            and not _has_reasoning(mb)
            and ma.tool_calls == mb.tool_calls
            and THINK_RE.sub("", ma.content) == mb.content
        ):
            return Cause("reasoning_dropped")

    if (p == len(b) < len(a)) or any(c.input == b for c in traj.calls[:cur]):
        return Cause("retry_or_fork")
    return Cause("unknown")


# ---------------------------------------------------------------- injections without a transform


def _derive(traj: Trajectory, msgs: list[Message], calls: list[Call], info: dict) -> Trajectory:
    out = Trajectory(
        traj.traj_id,
        traj.dataset,
        traj.scaffold,
        traj.scaffold_version,
        traj.benchmark,
        traj.task_id,
        traj.model,
        traj.exactness,
        msgs,
        calls,
        None if traj.final_transcript is None else list(traj.final_transcript),
        {**traj.flags, "transform": info},
    )
    out.validate()
    return out


def drop_old_reasoning(traj: Trajectory) -> Trajectory:
    """Each call keeps the reasoning of its newest assistant message only (older assistant
    messages are sent without their reasoning field)."""
    table = MessageTable()
    for m in traj.msgs:
        table.add(m)
    stripped: dict[int, int] = {}
    calls = []
    for c in traj.calls:
        pos = [k for k, i in enumerate(c.input) if traj.msgs[i].role == "assistant"]
        inp = list(c.input)
        for k in pos[:-1]:
            m = traj.msgs[inp[k]]
            if m.reasoning:
                if inp[k] not in stripped:
                    new = Message.make(m.role, m.content, None, m.tool_calls, m.tool_call_id)
                    stripped[inp[k]] = table.add(new)
                inp[k] = stripped[inp[k]]
        calls.append(Call(c.idx, inp, c.output, c.t_start, c.t_end, None))
    return _derive(traj, table.msgs, calls, {"name": "drop_old_reasoning"})


def insert_retries(traj: Trajectory, every: int) -> Trajectory:
    """After every call at a position k >= 1 with ``k % every == 0``, one more call resends the
    input of call k - 1 (a retry of the previous request). Calls are renumbered in order."""
    if every < 1:
        raise ValueError("every must be positive")
    calls = []
    for k, c in enumerate(traj.calls):
        calls.append(Call(len(calls), list(c.input), c.output, c.t_start, c.t_end, None))
        if k and k % every == 0:
            p = traj.calls[k - 1]
            calls.append(Call(len(calls), list(p.input), None, c.t_end, c.t_end, None))
    return _derive(traj, list(traj.msgs), calls, {"name": "insert_retries", "every": every})
