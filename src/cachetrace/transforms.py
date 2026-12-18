"""Counterfactual context transforms with behavior held fixed.

Each transform rewrites the input of every call of a trajectory as a scaffold with a different
context policy would have sent it, keeping the assistant outputs as recorded. It returns a new
``Trajectory`` (the argument is not modified) with the same ``exactness``, ``flags["transform"]``
describing the setting, and ``usage`` cleared (provider counts belong to the original inputs).
New messages are appended to a copy of the message table, so old indices stay valid.

Observations are the ``user`` and ``tool`` messages of a call input. As in SWE-agent, the first
one (the task, or instance template) is never elided or dropped.
"""

from __future__ import annotations

import datetime
import json
import math
import random
import re
from collections import Counter
from typing import Literal

from . import reconstruct
from .render import ChatMLGeneric
from .schema import Call, Message, MessageTable, Trajectory
from .tokens import TokenStore

OBSERVATION_ROLES = ("user", "tool")
MARKER = "Old environment output: ({n} lines omitted)"
MARKER_RE = re.compile(r"^Old environment output: \(\d+ lines omitted\)$")
SUMMARY_WORD = " the"  # one token in both qwen3 and o200k


def _table(traj: Trajectory) -> MessageTable:
    table = MessageTable()
    for m in traj.msgs:
        table.add(m)
    if len(table.msgs) != len(traj.msgs):
        raise ValueError("messages are not deduplicated")
    return table


def _call(c: Call, inp: list[int]) -> Call:
    return Call(c.idx, inp, c.output, c.t_start, c.t_end, None)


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


def _replace(table: MessageTable, m: Message, content: str) -> int:
    return table.add(Message.make(m.role, content, m.reasoning, m.tool_calls, m.tool_call_id))


def identity(traj: Trajectory) -> Trajectory:
    calls = [_call(c, list(c.input)) for c in traj.calls]
    return _derive(traj, list(traj.msgs), calls, {"name": "identity"})


# ---------------------------------------------------------------- elision


def elide_observations(
    traj: Trajectory, keep_last: float, batch: int = 1, marker: str = MARKER
) -> Trajectory:
    """SWE-agent's ``last_n_observations`` processor (v1.0.1) applied to every call input.

    With ``obs`` the observation positions of the input, the content of ``obs[1:last_removed]``
    is replaced by the marker (with the original line count), where
    ``last_removed = max(0, floor(len(obs) / batch) * batch - keep_last)``. ``batch`` is the
    processor's ``polling``: the elision boundary only moves when the observation count crosses
    a multiple of ``batch``, so between moves each call extends the previous one.
    ``keep_last=math.inf`` is the identity.
    """
    info = {
        "name": "elide_observations",
        "keep_last": None if keep_last == math.inf else keep_last,
        "batch": batch,
        "marker": marker,
    }
    if keep_last == math.inf:
        return _derive(traj, list(traj.msgs), [_call(c, list(c.input)) for c in traj.calls], info)
    if keep_last != int(keep_last) or keep_last < 1 or batch < 1 or batch != int(batch):
        raise ValueError("keep_last and batch must be positive integers")
    keep_last, batch = int(keep_last), int(batch)
    table = _table(traj)
    elided: dict[int, int] = {}
    calls = []
    for c in traj.calls:
        obs = [k for k, i in enumerate(c.input) if traj.msgs[i].role in OBSERVATION_ROLES]
        last_removed = max(0, (len(obs) // batch) * batch - keep_last)
        omit = set(obs[1:last_removed])
        inp = []
        for k, i in enumerate(c.input):
            if k in omit:
                if i not in elided:
                    m = traj.msgs[i]
                    elided[i] = _replace(table, m, marker.format(n=len(m.content.splitlines())))
                i = elided[i]
            inp.append(i)
        calls.append(_call(c, inp))
    return _derive(traj, table.msgs, calls, info)


# ---------------------------------------------------------------- token-budget transforms


class _Sizer:
    """Rendered token count per message (chunk-wise) and of the generation prompt."""

    def __init__(self, traj: Trajectory, store: TokenStore, renderer: ChatMLGeneric) -> None:
        self.store, self.renderer = store, renderer
        self.memo: dict[str, int] = {}
        self.gen = len(store.call_ids(renderer.chunks(traj, Call(0, []))))

    def msg(self, m: Message) -> int:
        n = self.memo.get(m.sha)
        if n is None:
            n = self.memo[m.sha] = sum(
                len(self.store.ids(ch)) for ch in self.renderer.message_chunks(m)
            )
        return n

    def total(self, msgs: list[Message], inp: list[int]) -> int:
        return self.gen + sum(self.msg(msgs[i]) for i in inp)


def _head_len(msgs: list[Message], inp: list[int]) -> int:
    """Positions up to and including the first user message (tools, system, task)."""
    for k, i in enumerate(inp):
        if msgs[i].role == "user":
            return k + 1
        if msgs[i].role not in ("system", "tools"):
            return k
    return len(inp)


def _turn_starts(msgs: list[Message], inp: list[int], start: int) -> list[int]:
    """A turn is an assistant message and the observations after it."""
    starts = [k for k in range(start, len(inp)) if msgs[inp[k]].role == "assistant"]
    if start < len(inp) and (not starts or starts[0] != start):
        starts.insert(0, start)
    return starts


def truncate_window(
    traj: Trajectory, max_tokens: int, store: TokenStore, renderer: ChatMLGeneric
) -> Trajectory:
    """Per call, drop the oldest whole turns after the head until the call fits ``max_tokens``.

    The newest turn is never dropped, so a call can stay over the limit (counted in the flags).
    """
    sizer = _Sizer(traj, store, renderer)
    calls = []
    truncated = over = 0
    for c in traj.calls:
        total = sizer.total(traj.msgs, c.input)
        inp = list(c.input)
        if total > max_tokens:
            head = _head_len(traj.msgs, inp)
            starts = _turn_starts(traj.msgs, inp, head) + [len(inp)]
            drop = 0
            while total > max_tokens and drop < len(starts) - 2:
                total -= sum(sizer.msg(traj.msgs[i]) for i in inp[starts[drop] : starts[drop + 1]])
                drop += 1
            if drop:
                inp = inp[:head] + inp[starts[drop] :]
                truncated += 1
            over += total > max_tokens
        calls.append(_call(c, inp))
    info = {
        "name": "truncate_window",
        "max_tokens": max_tokens,
        "tokenizer": store.tokenizer_id,
        "calls_truncated": truncated,
        "calls_over_limit": over,
    }
    return _derive(traj, list(traj.msgs), calls, info)


def _require_append_only(traj: Trajectory) -> None:
    for a, b in zip(traj.calls, traj.calls[1:], strict=False):
        if b.input[: len(a.input)] != a.input:
            raise ValueError(f"{traj.traj_id}: call {b.idx} does not extend call {a.idx}")


def compact(
    traj: Trajectory,
    trigger_tokens: int,
    summary_ratio: float,
    store: TokenStore,
    renderer: ChatMLGeneric,
) -> Trajectory:
    """When a call would exceed ``trigger_tokens``, replace the history between the head and the
    newest turn by a placeholder summary of ``round(summary_ratio * tokens(replaced))`` filler
    tokens (a ``user`` message), then keep appending to the compacted history.

    Only the summary's length is modeled; no model is called. Needs message-level append-only
    inputs (each call extends the previous one).
    """
    if not 0 < summary_ratio < 1:
        raise ValueError("summary_ratio must be in (0, 1)")
    _require_append_only(traj)
    sizer = _Sizer(traj, store, renderer)
    table = _table(traj)
    summary: int | None = None
    cut = 0
    events = []
    calls = []
    for c in traj.calls:
        inp = c.input
        head = _head_len(traj.msgs, inp)
        cur = list(inp) if summary is None else inp[:head] + [summary] + inp[cut:]
        if sizer.total(table.msgs, cur) > trigger_tokens:
            starts = _turn_starts(traj.msgs, inp, max(head, cut))
            last = starts[-1] if starts else None
            if last is not None and last > max(head, cut):
                replaced = cur[head : len(cur) - (len(inp) - last)]
                tokens = sum(sizer.msg(table.msgs[i]) for i in replaced)
                k = round(summary_ratio * tokens)
                text = (
                    f"[Summary of earlier steps: compaction {len(events) + 1} before call "
                    f"{c.idx}]" + SUMMARY_WORD * k
                )
                summary = table.add(Message.make("user", text))
                cut = last
                cur = inp[:head] + [summary] + inp[cut:]
                events.append(
                    {
                        "call": c.idx,
                        "replaced_messages": len(replaced),
                        "replaced_tokens": tokens,
                        "summary_tokens": k,
                    }
                )
        calls.append(_call(c, cur))
    info = {
        "name": "compact",
        "trigger_tokens": trigger_tokens,
        "summary_ratio": summary_ratio,
        "tokenizer": store.tokenizer_id,
        "compactions": events,
    }
    return _derive(traj, table.msgs, calls, info)


# ---------------------------------------------------------------- dynamic content and tools


def _clock(traj: Trajectory, synthetic_gap_s: float | None) -> tuple[str, list[float]]:
    times = [c.t_start if c.t_start is not None else c.t_end for c in traj.calls]
    if all(t is not None for t in times):
        return "recorded", times
    if synthetic_gap_s is None:
        raise ValueError(f"{traj.traj_id}: calls without times need synthetic_gap_s")
    return "synthetic", [c.idx * synthetic_gap_s for c in traj.calls]


def time_line(t: float, period_s: float) -> str:
    bucket = math.floor(t / period_s) * period_s
    stamp = datetime.datetime.fromtimestamp(bucket, tz=datetime.UTC)
    return "Current date and time: " + stamp.strftime("%Y-%m-%d %H:%M:%S") + " UTC"


def dynamic_system(
    traj: Trajectory,
    where: Literal["start", "end", "last_user"],
    period_s: float = 60.0,
    synthetic_gap_s: float | None = None,
) -> Trajectory:
    """Add a clock line that changes every ``period_s`` seconds of the call clock.

    ``start`` and ``end`` put it at the start or end of the system message (a new system message
    is inserted when there is none); ``last_user`` appends it to the newest observation of each
    call, and it is not kept in later calls. The clock is each call's start time, else its end
    time; trajectories without times use ``idx * synthetic_gap_s``.
    """
    if where not in ("start", "end", "last_user"):
        raise ValueError(f"unknown position {where!r}")
    clock, times = _clock(traj, synthetic_gap_s)
    table = _table(traj)
    calls = []
    for c, t in zip(traj.calls, times, strict=True):
        line = time_line(t, period_s)
        inp = list(c.input)
        roles = [traj.msgs[i].role for i in inp]
        if where == "last_user":
            pos = max((k for k, r in enumerate(roles) if r in OBSERVATION_ROLES), default=None)
            if pos is None:
                raise ValueError(f"{traj.traj_id}: call {c.idx} has no observation")
            m = traj.msgs[inp[pos]]
            inp[pos] = _replace(table, m, m.content + "\n" + line)
        elif "system" in roles:
            pos = roles.index("system")
            m = traj.msgs[inp[pos]]
            text = line + "\n" + m.content if where == "start" else m.content + "\n" + line
            inp[pos] = _replace(table, m, text)
        else:
            at = int(bool(roles) and roles[0] == "tools")
            inp.insert(at, table.add(Message.make("system", line)))
        calls.append(_call(c, inp))
    info = {"name": "dynamic_system", "where": where, "period_s": period_s, "clock": clock}
    return _derive(traj, table.msgs, calls, info)


def reorder_tools(traj: Trajectory, seed: int) -> Trajectory:
    """Shuffle the tool definitions (list order, or key order of an object) at every call.

    The order of call ``idx`` is drawn from ``random.Random(f"{seed}:{idx}")``. Calls without a
    tools message are unchanged.
    """
    table = _table(traj)
    calls = []
    for c in traj.calls:
        inp = list(c.input)
        if inp and traj.msgs[inp[0]].role == "tools":
            data = json.loads(traj.msgs[inp[0]].content)
            rng = random.Random(f"{seed}:{c.idx}")
            if isinstance(data, list):
                data = list(data)
                rng.shuffle(data)
            elif isinstance(data, dict):
                items = list(data.items())
                rng.shuffle(items)
                data = dict(items)
            text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
            inp[0] = table.add(Message.make("tools", text))
        calls.append(_call(c, inp))
    return _derive(traj, table.msgs, calls, {"name": "reorder_tools", "seed": seed})


# ---------------------------------------------------------------- check against a real scaffold


def _difference(a_msgs, a_inp, b_msgs, b_inp) -> str:
    n = min(len(a_inp), len(b_inp))
    p = next((k for k in range(n) if a_msgs[a_inp[k]].sha != b_msgs[b_inp[k]].sha), n)
    if p == n:
        return "length_differs"
    a, b = a_msgs[a_inp[p]], b_msgs[b_inp[p]]
    if MARKER_RE.match(a.content) or MARKER_RE.match(b.content):
        return "elision_differs"
    if a.role != b.role:
        return "role_differs"
    return "content_differs"


def processor_config(traj: Trajectory) -> dict:
    procs = traj.flags.get("history_processor_config") or []
    found = [p for p in procs if isinstance(p, dict) and p.get("type") == "last_n_observations"]
    if len(found) != 1 or len(procs) != 1:
        raise ValueError(f"{traj.traj_id}: expected exactly one last_n_observations processor")
    return found[0]


def check_against_exact(traj: Trajectory) -> dict:
    """Apply the trajectory's own ``last_n_observations`` setting to the append-only
    reconstruction of its published history and compare each call with the exact input.

    Calls are paired by position. Exact calls beyond the reconstruction count as
    ``no_reconstructed_call``; extra reconstructed calls are counted separately.
    """
    cfg = processor_config(traj)
    recon = reconstruct.append_only_trajectory(traj)
    elided = elide_observations(recon, keep_last=cfg["n"], batch=cfg.get("polling", 1))
    diffs: Counter[str] = Counter()
    exact = 0
    first_bad = None
    for k, c in enumerate(traj.calls):
        if k >= len(elided.calls):
            diffs["no_reconstructed_call"] += 1
            continue
        e = elided.calls[k]
        if [traj.msgs[i].sha for i in c.input] == [elided.msgs[i].sha for i in e.input]:
            exact += 1
            continue
        diffs[_difference(traj.msgs, c.input, elided.msgs, e.input)] += 1
        first_bad = k if first_bad is None else first_bad
    return {
        "calls": len(traj.calls),
        "message_exact": exact,
        "differences": dict(diffs),
        "extra_reconstructed_calls": max(0, len(elided.calls) - len(traj.calls)),
        "first_differing_call": first_bad,
        "keep_last": cfg["n"],
        "polling": cfg.get("polling", 1),
    }
