"""Loader for LMCache Agentic Traces (D5).

Each parquet row is one model request: ``session_id, model, input, output_length, pre_gap``,
where ``input`` is the exact message list sent and ``pre_gap`` is the idle time in seconds
before the request (the dataset card: from the previous response's end to this request's start).
Rows of a session are contiguous and in issue order. A session id of the form
``swebench__<instance id>__<tag>`` names a SWE-bench task, which then decides the split like the
other SWE-bench datasets. The output of request k is the assistant message that request k+1
appends after request k's input; the last request's output text is not published (only its
length). The final transcript is derived later (reconstruction), so it is left empty here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from ..schema import SWE_BENCH, Call, Message, MessageTable, Trajectory, Usage

DATASET = "lmcache"
ROW_COLUMNS = ["session_id", "model", "input", "output_length", "pre_gap"]
SWE_SESSION = re.compile(r"^swebench__(?P<iid>.+)__(?P<tag>[^_]+)$")
ROLES = ("system", "user", "assistant", "tool")
SCAFFOLD_MARKERS = (("You are OpenHands agent", "openhands"),)


class ParseError(ValueError):
    pass


def convert_message(m: dict) -> Message:
    role = m.get("role")
    if role not in ROLES:
        raise ParseError(f"unknown role {role!r}")
    content = m.get("content")
    if content is not None and not isinstance(content, str):
        raise ParseError(f"unsupported content type {type(content).__name__}")
    calls = tuple(
        (
            str((tc.get("function") or {}).get("name")),
            str((tc.get("function") or {}).get("arguments")),
        )
        for tc in m.get("tool_calls") or []
    )
    return Message.make(role, content or "", None, calls, m.get("tool_call_id"))


def scaffold_of(first_system: str) -> str:
    for marker, name in SCAFFOLD_MARKERS:
        if first_system.startswith(marker):
            return name
    return "unknown"


def parse_session(session_id: str, rows: list[dict], dataset: str = DATASET) -> Trajectory:
    table = MessageTable()
    calls: list[Call] = []
    raw_inputs = []
    for k, row in enumerate(rows):
        if row.get("session_id") != session_id:
            raise ParseError("row of another session")
        inp = row.get("input")
        if not isinstance(inp, list):
            raise ParseError("input is not a message list")
        raw_inputs.append(inp)
        idx = [table.add(convert_message(m)) for m in inp]
        out = row.get("output_length")
        calls.append(
            Call(
                idx=k,
                input=idx,
                output=None,
                usage=Usage(completion=out) if out is not None else None,
            )
        )
    append_pairs = 0
    for k in range(len(calls) - 1):
        cur, nxt = calls[k].input, calls[k + 1].input
        if nxt[: len(cur)] == cur:
            append_pairs += 1
        if len(nxt) > len(cur) and raw_inputs[k + 1][len(cur)].get("role") == "assistant":
            calls[k].output = nxt[len(cur)]
    models = sorted({str(r.get("model")) for r in rows})
    first_system = (
        next((table.msgs[i].content for i in calls[0].input if table.msgs[i].role == "system"), "")
        if calls
        else ""
    )
    m = SWE_SESSION.match(session_id)
    flags = {
        "entry": None,
        "session_id": session_id,
        "models": models,
        "pre_gap_s": [r.get("pre_gap") for r in rows],
        "append_only_pairs": append_pairs,
        "outputs_unknown": sum(1 for c in calls if c.output is None),
        "scaffold_from": "system_prompt",
        "tools_recorded": False,
        "final_kind": "derived",
    }
    t = Trajectory(
        traj_id=session_id,
        dataset=dataset,
        scaffold=scaffold_of(first_system),
        scaffold_version=None,
        benchmark=SWE_BENCH if m else None,
        task_id=m.group("iid") if m else None,
        model=models[0] if len(models) == 1 else None,
        exactness="exact",
        msgs=table.msgs,
        calls=calls,
        final_transcript=None,
        flags=flags,
    )
    t.flags["entry"] = cell_of(t)
    t.validate()
    return t


def cell_of(t: Trajectory) -> str:
    return f"{t.scaffold}/{t.model or 'mixed'}"


def iter_sessions(rows: Iterable[dict]) -> Iterator[tuple[str, list[dict], bool]]:
    """Group a row stream into sessions: (session id, rows, is the last session of the stream).

    Fails if a session id comes back after another session started (rows not contiguous).
    """
    seen: set[str] = set()
    cur: str | None = None
    buf: list[dict] = []
    for row in rows:
        sid = str(row["session_id"])
        if sid != cur:
            if cur is not None:
                yield cur, buf, False
            if sid in seen:
                raise ParseError(f"session {sid} is not contiguous")
            seen.add(sid)
            cur, buf = sid, []
        buf.append(row)
    if cur is not None:
        yield cur, buf, True
