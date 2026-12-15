"""Loader for Exgentic agent LLM traces v2 (D2): OpenTelemetry chat spans per session.

One parquet row is one session (``session_id, harness, benchmark, models, spans[]``). Every span
with ``gen_ai.operation.name == "chat"`` is one model request and carries the exact request:

- ``gen_ai.tool.definitions``: JSON list of tool definitions (becomes the ``tools`` message);
- ``gen_ai.system_instructions``: JSON list of text parts (becomes a ``system`` message);
- ``gen_ai.input.messages``: JSON list of ``{role, parts}`` messages;
- ``gen_ai.output.messages``: the assistant message the request produced;
- ``gen_ai.usage.input_tokens`` / ``output_tokens``: provider counts (no cached split).

Message mapping. Text parts are joined. Assistant ``thinking`` parts become ``reasoning`` (their
signatures are not text and are only counted); ``tool_call`` parts become ``(name, arguments)``
with dict arguments re-serialized compactly in source key order. A ``tool_call_response`` part
becomes its own ``tool`` message with the call id, also when the source puts it inside a ``user``
message (Anthropic-style); text parts around it stay ``user`` text in part order. The
``developer`` role is stored as ``system``. Any other part type becomes ``[nontext:<sha8>]``.

A chat span that has neither an output message nor input-token usage is a request that failed
before the model ran (rate limits, gateway errors); it is not a call and is counted in
``flags.failed_spans`` by error type. A span with usage but an error status is kept as a call with
no output (``flags.errored_calls``).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..schema import SWE_BENCH, Call, Message, MessageTable, Trajectory, Usage, tools_message

DATASET = "exgentic_v2"
ROW_COLUMNS = [
    "session_id",
    "run_id",
    "config_path",
    "harness",
    "benchmark",
    "benchmark_subset",
    "models",
    "score",
    "success",
    "status",
    "spans",
]
ROLE_MAP = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
}
BENCHMARK_MAP = {"swebench": SWE_BENCH}
STATUS_ERROR = 2


class ParseError(ValueError):
    pass


@dataclass
class Parsed:
    traj: Trajectory


def _canon(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _ts(s: Any) -> float | None:
    if s is None:
        return None
    if not isinstance(s, str):
        raise ParseError(f"timestamp is not a string: {type(s).__name__}")
    return datetime.fromisoformat(s).timestamp()


def _int(x: Any) -> int | None:
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _json(text: Any, what: str) -> Any:
    if text is None:
        return None
    if not isinstance(text, str):
        raise ParseError(f"{what} is not JSON text")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ParseError(f"{what}: {exc}") from exc


class _Counts:
    def __init__(self) -> None:
        self.c: Counter = Counter()


def _nontext(part: Any, counts: _Counts) -> str:
    counts.c["nontext_parts"] += 1
    blob = json.dumps(part, sort_keys=True, ensure_ascii=False).encode()
    return f"[nontext:{hashlib.sha256(blob).hexdigest()[:8]}]"


def _text_of(value: Any) -> str:
    return value if isinstance(value, str) else _canon(value)


def convert_message(m: Any, counts: _Counts) -> list[Message]:
    """One source message to one or more canonical messages (tool results split out)."""
    if not isinstance(m, dict) or not isinstance(m.get("parts"), list):
        raise ParseError("message without a parts list")
    src_role = m.get("role")
    role = ROLE_MAP.get(src_role)
    if role is None:
        raise ParseError(f"unknown role {src_role!r}")
    if src_role == "developer":
        counts.c["developer_role"] += 1
    parts = m["parts"]
    if role == "assistant":
        text, thinking, calls = [], [], []
        for p in parts:
            kind = p.get("type") if isinstance(p, dict) else None
            if kind == "text":
                text.append(_text_of(p.get("content") or ""))
            elif kind == "thinking":
                thinking.append(_text_of(p.get("thinking") or ""))
                if p.get("signature"):
                    counts.c["thinking_signatures"] += 1
            elif kind == "tool_call":
                calls.append((str(p.get("name")), _text_of(p.get("arguments"))))
            else:
                text.append(_nontext(p, counts))
        reasoning = "".join(thinking) if thinking else None
        return [Message.make("assistant", "".join(text), reasoning, tuple(calls))]
    out: list[Message] = []
    buf: list[str] = []
    emitted_text = False
    for p in parts:
        kind = p.get("type") if isinstance(p, dict) else None
        if kind == "text":
            buf.append(_text_of(p.get("content") or ""))
        elif kind == "tool_call_response":
            if buf:
                out.append(Message.make(role, "".join(buf)))
                buf, emitted_text = [], True
            if role == "user":
                counts.c["user_tool_results"] += 1
            out.append(
                Message.make("tool", _text_of(p.get("result") or ""), tool_call_id=p.get("id"))
            )
        else:
            buf.append(_nontext(p, counts))
    if buf or (not out and not emitted_text):
        out.append(Message.make(role, "".join(buf)))
    return out


def _system_text(si: Any) -> str:
    if isinstance(si, str):
        return si
    if isinstance(si, list):
        return "".join(
            _text_of(p.get("content") or "") if isinstance(p, dict) else _text_of(p) for p in si
        )
    raise ParseError("system instructions are neither text nor a list of parts")


def parse_row(row: dict, dataset: str = DATASET) -> Parsed:
    """Parse one session row into a Trajectory with exact per-call inputs."""
    counts = _Counts()
    table = MessageTable()
    failed: Counter = Counter()
    pending: list[tuple[float | None, int, Call]] = []
    tool_sets: set[str] = set()
    conv_ids: set[str] = set()
    errored = 0
    n_chat = 0
    spans = row.get("spans")
    if not isinstance(spans, list):
        raise ParseError("row has no span list")
    for pos, sp in enumerate(spans):
        a = sp.get("attributes") or {}
        if a.get("gen_ai.operation.name") != "chat":
            continue
        n_chat += 1
        out_msgs = _json(a.get("gen_ai.output.messages"), "output messages") or []
        in_tok = _int(a.get("gen_ai.usage.input_tokens"))
        status = (sp.get("status") or {}).get("code")
        if not out_msgs and in_tok is None:
            failed[a.get("error.type") or "none"] += 1
            continue
        if a.get("gen_ai.conversation.id"):
            conv_ids.add(a["gen_ai.conversation.id"])
        inp: list[int] = []
        tools = _json(a.get("gen_ai.tool.definitions"), "tool definitions")
        if tools is not None:
            tm = tools_message(tools)
            tool_sets.add(tm.sha)
            inp.append(table.add(tm))
        si = _json(a.get("gen_ai.system_instructions"), "system instructions")
        if si is not None:
            inp.append(table.add(Message.make("system", _system_text(si))))
        msgs = _json(a.get("gen_ai.input.messages"), "input messages")
        if not isinstance(msgs, list):
            raise ParseError("input messages are not a list")
        for m in msgs:
            for cm in convert_message(m, counts):
                inp.append(table.add(cm))
        output = None
        if out_msgs:
            if len(out_msgs) > 1:
                counts.c["multi_output_spans"] += 1
            conv = convert_message(out_msgs[0], counts)
            if len(conv) != 1 or conv[0].role != "assistant":
                raise ParseError("output is not one assistant message")
            output = table.add(conv[0])
        if status == STATUS_ERROR:
            errored += 1
        usage = Usage(prompt=in_tok, completion=_int(a.get("gen_ai.usage.output_tokens")))
        call = Call(0, inp, output, _ts(sp.get("start_time")), _ts(sp.get("end_time")), usage)
        pending.append((call.t_start, pos, call))
    pending.sort(key=lambda x: (x[0] if x[0] is not None else float("inf"), x[1]))
    calls = []
    for i, (_, _, c) in enumerate(pending):
        c.idx = i
        calls.append(c)
    bench_src = row.get("benchmark")
    models = row.get("models") or []
    flags = {
        "run_id": row.get("run_id"),
        "config_path": row.get("config_path"),
        "benchmark_source": bench_src,
        "benchmark_subset": row.get("benchmark_subset"),
        "status": row.get("status"),
        "success": row.get("success"),
        "score": row.get("score"),
        "chat_spans": n_chat,
        "failed_spans": dict(failed),
        "errored_calls": errored,
        "tools_recorded": bool(tool_sets),
        "tools_sets": len(tool_sets),
        "conversation_ids": len(conv_ids),
        "developer_role": counts.c["developer_role"] > 0,
        "user_tool_results": counts.c["user_tool_results"] > 0,
        "nontext_parts": counts.c["nontext_parts"],
        "thinking_signatures": counts.c["thinking_signatures"],
        "multi_output_spans": counts.c["multi_output_spans"],
    }
    traj = Trajectory(
        traj_id=str(row["session_id"]),
        dataset=dataset,
        scaffold=str(row.get("harness")),
        scaffold_version=None,
        benchmark=BENCHMARK_MAP.get(bench_src, bench_src),
        task_id=None,  # the dataset publishes no task id (see docs/datasets.md)
        model="+".join(models) if models else None,
        exactness="exact",
        msgs=table.msgs,
        calls=calls,
        final_transcript=None,
        flags=flags,
    )
    traj.validate()
    return Parsed(traj)


def cell_of(row: dict) -> str:
    models = row.get("models") or []
    return f"{row.get('harness')}/{row.get('benchmark')}/{'+'.join(models) or 'none'}"


def drop_reason(p: Parsed) -> str | None:
    if not p.traj.calls:
        return "no_calls"
    return None
