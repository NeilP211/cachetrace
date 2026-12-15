"""Loader for mini-swe-agent v2 trajectories (SWE-bench bash-only leaderboard runs, D1).

A file holds the final message list of one run. mini-swe-agent appends to that list and sends
it whole on every step, so the input of model call k is every message before the k-th model
response. Two layouts exist:

- chat completions: roles system, user, assistant, tool, exit; usage under
  ``extra.response.usage`` of each assistant message;
- Responses API (GPT entries): model turns are items with ``object == "response"`` and their own
  ``usage``; observations are ``type == "function_call_output"`` items.

The message-prefix check verifies that a file is consistent with that append-only loop before
the trajectory is labeled ``append_only_by_design``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from ..schema import SWE_BENCH, Call, Message, MessageTable, Trajectory, Usage, tools_message

DATASET = "mini_v2"
SCAFFOLD = "mini-swe-agent"
TEXT_PART_TYPES = ("text", "input_text", "output_text")
FORMAT_ERROR_PREFIX = "Tool call error:"


class ParseError(ValueError):
    pass


@dataclass
class Parsed:
    traj: Trajectory
    prefix_ok: bool
    prefix_failures: list[str] = field(default_factory=list)


def _text(content: Any, counter: list[int]) -> str:
    """Text of a content field; list parts are joined, non-text parts become placeholders."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in TEXT_PART_TYPES:
                out.append(part.get("text") or "")
            else:
                counter[0] += 1
                blob = json.dumps(part, sort_keys=True, ensure_ascii=False).encode()
                out.append(f"[nontext:{hashlib.sha256(blob).hexdigest()[:8]}]")
        return "".join(out)
    raise ParseError(f"unsupported content type {type(content).__name__}")


def _int(x: Any) -> int | None:
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def cached_from_text_split(resp: dict) -> bool:
    """True when the read count is null but the provider's own split puts every prompt token in
    uncached text, so the read count is 0 (provider-reported, not inferred).

    Some layouts (Gemini through the chat-completions adapter) write ``cached_tokens`` as null
    when nothing was read, together with ``text_tokens == prompt_tokens``.
    """
    u = resp.get("usage")
    if not isinstance(u, dict):
        return False
    ptd = u.get("prompt_tokens_details")
    if not isinstance(ptd, dict):
        return False
    if u.get("cache_read_input_tokens") is not None or ptd.get("cached_tokens") is not None:
        return False
    text, prompt = _int(ptd.get("text_tokens")), _int(u.get("prompt_tokens"))
    return text is not None and prompt is not None and text == prompt


def chat_usage(resp: dict) -> Usage | None:
    u = resp.get("usage")
    if not isinstance(u, dict):
        return None
    ptd = u.get("prompt_tokens_details") or {}
    cached = _int(u.get("cache_read_input_tokens"))
    if cached is None and isinstance(ptd, dict):
        cached = _int(ptd.get("cached_tokens"))
    if cached is None and cached_from_text_split(resp):
        cached = 0
    write = _int(u.get("cache_creation_input_tokens"))
    if write is None and isinstance(ptd, dict):
        write = _int(ptd.get("cache_creation_tokens"))
    return Usage(
        prompt=_int(u.get("prompt_tokens")),
        completion=_int(u.get("completion_tokens")),
        cached=cached,
        cache_write=write,
        route=resp.get("provider"),
    )


def responses_usage(item: dict) -> Usage | None:
    u = item.get("usage")
    if not isinstance(u, dict):
        return None
    itd = u.get("input_tokens_details") or {}
    return Usage(
        prompt=_int(u.get("input_tokens")),
        completion=_int(u.get("output_tokens")),
        cached=_int(itd.get("cached_tokens")) if isinstance(itd, dict) else None,
        cache_write=None,
        route=None,
    )


def _chat_tool_calls(m: dict) -> tuple[tuple[tuple[str, str], ...], list[str]]:
    calls, ids = [], []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        calls.append((str(fn.get("name")), str(fn.get("arguments"))))
        if tc.get("id"):
            ids.append(tc["id"])
    return tuple(calls), ids


def _responses_turn(item: dict, nontext: list[int]) -> tuple[Message, list[str]]:
    texts, reasoning, calls, ids = [], [], [], []
    for o in item.get("output") or []:
        t = o.get("type")
        if t == "reasoning":
            for s in o.get("summary") or []:
                reasoning.append(s.get("text") or "")
            if o.get("content"):
                reasoning.append(_text(o["content"], nontext))
        elif t == "message":
            texts.append(_text(o.get("content"), nontext))
        elif t == "function_call":
            calls.append((str(o.get("name")), str(o.get("arguments"))))
            if o.get("call_id"):
                ids.append(o["call_id"])
        else:
            raise ParseError(f"unknown Responses output item type {t!r}")
    r = "".join(reasoning)
    return Message.make("assistant", "".join(texts), r or None, tuple(calls)), ids


def _config_sha(info: dict) -> str | None:
    cfg = info.get("config")
    if not isinstance(cfg, dict):
        return None
    c = {k: v for k, v in cfg.items() if k != "environment"}
    blob = json.dumps(c, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def parse(d: dict, entry: str, dataset: str = DATASET) -> Parsed:
    if not isinstance(d, dict) or not isinstance(d.get("messages"), list):
        raise ParseError("no messages list")
    info = d.get("info") or {}
    cfg = info.get("config") or {}
    model_cfg = cfg.get("model") or {}
    iid = d.get("instance_id")
    if not iid:
        raise ParseError("no instance_id")

    table = MessageTable()
    seq: list[int] = []  # message indices in list order (exit excluded)
    calls: list[Call] = []
    failures: list[str] = []
    issued_ids: set[str] = set()
    timestamps: list[float] = []
    nontext = [0]
    tools_json = None
    tools_changed = False
    format_errors = 0
    cached_text_split = 0
    raw = d["messages"]

    for pos, m in enumerate(raw):
        if not isinstance(m, dict):
            raise ParseError(f"message {pos} is not an object")
        role = m.get("role")
        ex = m.get("extra") or {}
        ts = ex.get("timestamp")
        if m.get("object") == "response":
            msg, ids = _responses_turn(m, nontext)
            usage = responses_usage(m)
            if m.get("tools") is not None:
                if tools_json is None:
                    tools_json = m["tools"]
                elif m["tools"] != tools_json:
                    tools_changed = True
            is_call = True
        elif m.get("type") == "function_call_output":
            msg = Message.make(
                "tool", _text(m.get("output"), nontext), tool_call_id=m.get("call_id")
            )
            if m.get("call_id") not in issued_ids:
                failures.append(f"orphan_tool_output@{pos}")
            ids, usage, is_call = [], None, False
        elif role == "assistant":
            tcs, ids = _chat_tool_calls(m)
            reasoning = m.get("reasoning_content") or m.get("reasoning")
            if reasoning is not None and not isinstance(reasoning, str):
                reasoning = _text(reasoning, nontext)
            msg = Message.make(
                "assistant", _text(m.get("content"), nontext), reasoning or None, tcs
            )
            resp = ex.get("response")
            usage = chat_usage(resp) if isinstance(resp, dict) else None
            if isinstance(resp, dict) and cached_from_text_split(resp):
                cached_text_split += 1
            is_call = True
        elif role == "tool":
            msg = Message.make(
                "tool", _text(m.get("content"), nontext), tool_call_id=m.get("tool_call_id")
            )
            if m.get("tool_call_id") not in issued_ids:
                failures.append(f"orphan_tool_output@{pos}")
            ids, usage, is_call = [], None, False
        elif role in ("system", "user"):
            msg = Message.make(role, _text(m.get("content"), nontext))
            if role == "system" and pos != 0:
                failures.append(f"late_system@{pos}")
            if role == "user" and msg.content.startswith(FORMAT_ERROR_PREFIX):
                format_errors += 1
            ids, usage, is_call = [], None, False
        elif role == "exit":
            if pos != len(raw) - 1:
                failures.append(f"exit_not_last@{pos}")
            continue
        else:
            raise ParseError(f"unknown message shape at {pos}: role={role!r}")

        if isinstance(ts, (int, float)):
            if timestamps and ts < timestamps[-1]:
                failures.append(f"timestamp_order@{pos}")
            timestamps.append(float(ts))
        if is_call:
            calls.append(
                Call(
                    idx=len(calls),
                    input=list(seq),
                    output=None,
                    t_start=None,
                    t_end=float(ts) if isinstance(ts, (int, float)) else None,
                    usage=usage,
                )
            )
        idx = table.add(msg)
        if is_call:
            calls[-1].output = idx
            issued_ids.update(ids)
        seq.append(idx)

    if len(seq) < 2 or table.msgs[seq[0]].role != "system" or table.msgs[seq[1]].role != "user":
        failures.append("does_not_start_with_system_user")

    if tools_json is not None:
        t_idx = table.add(tools_message(tools_json))
        for c in calls:
            c.input.insert(0, t_idx)

    api_calls = _int((info.get("model_stats") or {}).get("api_calls"))
    flags = {
        "entry": entry,
        "layout": "responses" if any(m.get("object") == "response" for m in raw) else "chat",
        "mini_version": info.get("mini_version"),
        "trajectory_format": d.get("trajectory_format"),
        "exit_status": info.get("exit_status"),
        "set_cache_control": model_cfg.get("set_cache_control"),
        "config_sha": _config_sha(info),
        "api_calls": api_calls,
        "hidden_calls": (api_calls - len(calls)) if api_calls is not None else None,
        "format_error_msgs": format_errors,
        "cached_null_text_split": cached_text_split,
        "nontext_parts": nontext[0],
        "tools_recorded": tools_json is not None,
        "tools_changed": tools_changed,
        "calls_missing_usage": sum(1 for c in calls if c.usage is None or c.usage.prompt is None),
        "prefix_failures": failures[:20],
    }
    traj = Trajectory(
        traj_id=f"{entry}/{iid}",
        dataset=dataset,
        scaffold=SCAFFOLD,
        scaffold_version=info.get("mini_version"),
        benchmark=SWE_BENCH,
        task_id=iid,
        model=model_cfg.get("model_name"),
        exactness="append_only_by_design",
        msgs=table.msgs,
        calls=calls,
        final_transcript=list(seq),
        flags=flags,
    )
    traj.validate()
    return Parsed(traj, prefix_ok=not failures, prefix_failures=failures)


def drop_reason(p: Parsed) -> str | None:
    """Ledger drop reason for a parsed trajectory, or None to keep it."""
    if not p.traj.calls:
        return "no_calls"
    if p.traj.flags["calls_missing_usage"] == len(p.traj.calls):
        return "missing_usage"
    if not p.prefix_ok:
        return "not_append_only"
    return None
