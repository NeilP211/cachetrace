"""Loader for SWE-agent ``.traj`` files with exact per-step inputs (SWE-bench Verified runs, D3).

Two layouts carry the exact model input:

- ``query``: step i stores the input of model call i as sent (after history processors). The
  ``cache_control`` processor marks the last messages with ``cache_control`` keys on the message
  and on its text parts; markers are removed from the content (so a moved marker is not a content
  change) and their message positions are recorded per call in ``flags.cache_control_positions``.
- ``messages`` (older SWE-agent): step i stores the processed history after step i, i.e. the input
  of call i+1 (it already holds step i's own action and observation). So call 0's input is the
  system and task messages, and call i's input is the list stored at step i-1.

Steps written by an autosubmission after an error (thought ``Exit due to ...``; in the ``query``
layout their input is ``[{}]``) are not model calls and are counted in ``flags.autosubmit_steps``.
``history`` is the unprocessed final message list the scaffold published: it becomes
``final_transcript`` with ``flags.final_kind = "published"``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ..schema import SWE_BENCH, Call, Message, MessageTable, Trajectory

DATASET = "sweagent"
SCAFFOLD = "swe-agent"
EXIT_PREFIX = "Exit due to"
KNOWN_KEYS = {
    "role",
    "content",
    "agent",
    "message_type",
    "thought",
    "action",
    "tool_calls",
    "tool_call_ids",
    "cache_control",
    "is_demo",
}
ROLE_MAP = {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}


class ParseError(ValueError):
    pass


class NoExactInput(ParseError):
    """The file has neither a per-step ``messages`` nor a ``query`` field."""


@dataclass
class Parsed:
    traj: Trajectory
    exact_field: str


def _text(content: Any, nontext: list[int]) -> tuple[str, bool]:
    """Joined text of a content field and whether any part carried a cache marker."""
    if content is None:
        return "", False
    if isinstance(content, str):
        return content, False
    if not isinstance(content, list):
        raise ParseError(f"unsupported content type {type(content).__name__}")
    out, marked = [], False
    for part in content:
        if isinstance(part, str):
            out.append(part)
            continue
        if not isinstance(part, dict):
            raise ParseError("content part is not an object")
        marked = marked or "cache_control" in part
        if part.get("type") == "text":
            out.append(part.get("text") or "")
        else:
            nontext[0] += 1
            blob = {k: v for k, v in part.items() if k != "cache_control"}
            digest = hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()
            out.append(f"[nontext:{digest[:8]}]")
    return "".join(out), marked


def _arguments(a: Any) -> str:
    if isinstance(a, str):
        return a
    return json.dumps(a, separators=(",", ":"), ensure_ascii=False)


def convert(m: dict, nontext: list[int]) -> tuple[Message, bool]:
    """One source message as a canonical message, plus whether it carried a cache marker."""
    if not isinstance(m, dict):
        raise ParseError("message is not an object")
    unknown = set(m) - KNOWN_KEYS
    if unknown:
        raise ParseError(f"unknown message keys {sorted(unknown)}")
    role = ROLE_MAP.get(m.get("role"))
    if role is None:
        raise ParseError(f"unknown role {m.get('role')!r}")
    text, marked = _text(m.get("content"), nontext)
    marked = marked or "cache_control" in m
    if role == "assistant":
        calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            calls.append((str(fn.get("name")), _arguments(fn.get("arguments"))))
        return Message.make("assistant", text, None, tuple(calls)), marked
    if role == "tool":
        ids = m.get("tool_call_ids")
        cid = ",".join(ids) if isinstance(ids, list) else ids
        return Message.make("tool", text, tool_call_id=cid), marked
    return Message.make(role, text), marked


def _is_autosubmit(step: dict, field: str) -> bool:
    if str(step.get("thought") or "").startswith(EXIT_PREFIX):
        return True
    inp = step.get(field)
    return field == "query" and isinstance(inp, list) and any(not m for m in inp)


def _replay_config(d: dict) -> dict:
    rc = d.get("replay_config")
    if isinstance(rc, str):
        rc = json.loads(rc)
    return rc if isinstance(rc, dict) else {}


def exact_field_of(tr: list[dict]) -> str | None:
    for name in ("query", "messages"):
        if tr and all(isinstance(s, dict) and isinstance(s.get(name), list) for s in tr):
            return name
    return None


def parse(d: dict, entry: str, iid: str, dataset: str = DATASET) -> Parsed:
    if not isinstance(d, dict) or not isinstance(d.get("trajectory"), list):
        raise ParseError("no trajectory list")
    tr = d["trajectory"]
    history = d.get("history")
    if not isinstance(history, list):
        raise ParseError("no history list")
    field = exact_field_of(tr) if tr else "none"
    if field is None:
        raise NoExactInput("steps have neither messages nor query")
    info = d.get("info") or {}
    agent = _replay_config(d).get("agent") or {}
    processors = agent.get("history_processors") or []

    table = MessageTable()
    nontext = [0]

    def add_all(msgs: list[dict]) -> tuple[list[int], list[int]]:
        idx, marks = [], []
        for pos, m in enumerate(msgs):
            msg, marked = convert(m, nontext)
            idx.append(table.add(msg))
            if marked:
                marks.append(pos)
        return idx, marks

    hist_idx, _ = add_all(history)
    calls: list[Call] = []
    positions: list[list[int]] = []
    autosubmit = 0
    outputs_unknown = 0
    for i, step in enumerate(tr):
        if _is_autosubmit(step, field):
            autosubmit += 1
            continue
        if field == "query":
            raw_input = step["query"]
        elif i == 0:
            first = step["messages"]
            if len(first) != 4 or [m.get("role") for m in first[:2]] != ["system", "user"]:
                raise ParseError("first messages step is not system, task, action, observation")
            raw_input = first[:2]
        else:
            raw_input = tr[i - 1]["messages"]
        idx, marks = add_all(raw_input)
        out = _output(step, len(raw_input), tr, i, field, history, nontext, table)
        outputs_unknown += out is None
        calls.append(Call(idx=len(calls), input=idx, output=out))
        positions.append(marks)

    stats = info.get("model_stats") or {}
    api_calls = stats.get("api_calls")
    flags = {
        "entry": entry,
        "exact_field": field,
        "history_processors": [p.get("type") for p in processors if isinstance(p, dict)],
        "history_processor_config": processors,
        "swe_agent_version": info.get("swe_agent_version"),
        "exit_status": info.get("exit_status"),
        "tokens_sent": stats.get("tokens_sent"),
        "tokens_received": stats.get("tokens_received"),
        "api_calls": api_calls,
        "hidden_calls": (api_calls - len(calls)) if isinstance(api_calls, int) else None,
        "steps": len(tr),
        "autosubmit_steps": autosubmit,
        "outputs_unknown": outputs_unknown,
        "cache_control_positions": positions,
        "nontext_parts": nontext[0],
        "tools_recorded": False,
        "final_kind": "published",
    }
    traj = Trajectory(
        traj_id=f"{entry}/{iid}",
        dataset=dataset,
        scaffold=SCAFFOLD,
        scaffold_version=info.get("swe_agent_version"),
        benchmark=SWE_BENCH,
        task_id=iid,
        model=(agent.get("model") or {}).get("name"),
        exactness="exact",
        msgs=table.msgs,
        calls=calls,
        final_transcript=hist_idx,
        flags=flags,
    )
    traj.validate()
    return Parsed(traj, field)


def _output(
    step: dict,
    n_input: int,
    tr: list[dict],
    i: int,
    field: str,
    history: list[dict],
    nontext: list[int],
    table: MessageTable,
) -> int | None:
    """The assistant message call i produced: the message right after its input in the next
    stored list or in the published history, if its thought and action match the step."""
    candidates = []
    if field == "messages":
        candidates.append(tr[i]["messages"])
    elif i + 1 < len(tr):
        candidates.append(tr[i + 1]["query"])
    candidates.append(history)
    for lst in candidates:
        if len(lst) > n_input:
            m = lst[n_input]
            if (
                isinstance(m, dict)
                and m.get("role") == "assistant"
                and m.get("thought") == step.get("thought")
                and m.get("action") == step.get("action")
            ):
                return table.add(convert(m, nontext)[0])
    if field == "messages" and isinstance(step.get("response"), str):
        # The step's response was not appended to the history (for example a call whose
        # output was discarded at the context limit); its content is the raw response.
        return table.add(Message.make("assistant", step["response"]))
    return None


def drop_reason(p: Parsed) -> str | None:
    if not p.traj.calls:
        return "no_calls"
    return None
