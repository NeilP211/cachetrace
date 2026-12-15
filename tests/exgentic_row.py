"""Handwritten Exgentic v2 span row (the layout of one parquet row, as ``to_pylist`` gives it).

Built in code because every chat span repeats its whole input, which would make a literal file
mostly duplication.
"""

import json

TOOLS = [
    {
        "type": "function",
        "name": "zeta_lookup",
        "description": "Look up a word.",
        "parameters": {"type": "object", "properties": {"w": {"type": "string"}}},
    },
    {"type": "function", "name": "alpha_done", "description": "Finish.", "parameters": {}},
]
SYS = [{"type": "text", "content": "You are a careful helper."}]
U1 = {"role": "user", "parts": [{"type": "text", "content": "Find the word for a small dog."}]}
DEV = {"role": "developer", "parts": [{"type": "text", "content": "Be brief."}]}
A1 = {
    "role": "assistant",
    "parts": [
        {"type": "thinking", "thinking": "Use the lookup tool."},
        {"type": "text", "content": "Looking it up."},
        {"type": "tool_call", "id": "c1", "name": "zeta_lookup", "arguments": {"w": "small dog"}},
    ],
}
# Tool results inside a user message, followed by user text (Anthropic-style layout).
U2 = {
    "role": "user",
    "parts": [
        {"type": "tool_call_response", "id": "c1", "result": "puppy"},
        {"type": "text", "content": "Keep going."},
    ],
}
A2 = {
    "role": "assistant",
    "parts": [{"type": "tool_call", "id": "c2", "name": "alpha_done", "arguments": {}}],
    "finish_reason": "tool_calls",
}
T2 = {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c2", "result": "ok"}]}
A3 = {"role": "assistant", "parts": [{"type": "text", "content": "Done: puppy."}]}


def span(sid, start, end, inp, out, code=1, usage=(100, 10), err=None, op="chat", tools=TOOLS):
    a = {
        "gen_ai.operation.name": op,
        "gen_ai.conversation.id": "c0ffee01",
        "gen_ai.input.messages": json.dumps(inp) if inp is not None else None,
        "gen_ai.output.messages": json.dumps(out) if out is not None else None,
        "gen_ai.system_instructions": json.dumps(SYS) if op == "chat" else None,
        "gen_ai.tool.definitions": json.dumps(tools) if tools is not None else None,
        "gen_ai.usage.input_tokens": usage[0] if usage else None,
        "gen_ai.usage.output_tokens": usage[1] if usage else None,
        "error.type": err,
    }
    return {
        "span_id": sid,
        "name": f"{op} m-1",
        "start_time": f"2026-04-20T10:00:{start}+00:00",
        "end_time": f"2026-04-20T10:00:{end}+00:00",
        "status": {"code": code, "message": ""},
        "attributes": a,
    }


def row(session_id="r0_c0ffee01", harness="tool_calling", benchmark="tau2_retail"):
    spans = [
        # Listed out of start order on purpose: the loader sorts by start time.
        span("s3", "20.000000", "21.500000", [U1, DEV, A1, U2, A2, T2], [A3], usage=(300, 5)),
        span("s1", "00.000000", "02.000000", [U1, DEV], [A1], usage=(100, 20)),
        # A rate-limited request: no output and no usage, so not a call.
        span("s2a", "05.000000", "05.100000", [U1, DEV, A1, U2], None, 2, None, "RateLimitError"),
        span("s2", "10.000000", "12.000000", [U1, DEV, A1, U2], [A2], code=0, usage=(200, None)),
        span("x1", "00.000000", "30.000000", None, None, usage=None, op="invoke_agent", tools=None),
    ]
    return {
        "schema_version": "1.2",
        "config_path": "experiments/b/h/m/config.json",
        "run_id": session_id.split("_")[0],
        "session_id": session_id,
        "harness": harness,
        "benchmark": benchmark,
        "benchmark_subset": "test",
        "models": ["m-1"],
        "score": 1.0,
        "success": True,
        "status": "successful",
        "spans": spans,
    }
