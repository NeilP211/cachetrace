"""Handwritten SWE-agent .traj documents in the two exact-input layouts (D3).

Built in code instead of stored as files because each step repeats its whole input, which would
put a literal file over the 2 KB fixture limit.

- ``messages`` layout (older SWE-agent, history processor ``last_n_observations``): step i stores
  the processed history after step i, so it ends with step i's own action and observation.
- ``query`` layout (``cache_control`` processor): step i stores the exact input of call i, with
  cache markers on message parts and on messages.

Both end with an autosubmission step that made no model call.
"""

from __future__ import annotations

import json

EXIT = "Exit due to cost limit"


def _sys() -> dict:
    return {
        "role": "system",
        "content": "You are an agent.",
        "agent": "main",
        "message_type": "system_prompt",
    }


def _obs(text: str) -> dict:
    return {"role": "user", "content": text, "agent": "main", "message_type": "observation"}


def _act(thought: str, action: str) -> dict:
    return {
        "role": "assistant",
        "content": thought + "\n" + action,
        "thought": thought,
        "action": action,
        "agent": "main",
        "tool_calls": None,
        "message_type": "action",
    }


def messages_doc() -> dict:
    s, i = _sys(), _obs("Fix bug.")
    a0, a1, a2 = _act("t0", "ls"), _act("t1", "cat f"), _act(EXIT, "")
    o0, o1, o2 = _obs("OBSERVATION:\nf"), _obs("OBSERVATION:\nx"), _obs("OBSERVATION:\ndone")
    elided = _obs("Old environment output: (1 lines omitted)")

    def step(thought, action, msgs):
        return {
            "thought": thought,
            "action": action,
            "response": thought + "\n" + action,
            "observation": "",
            "messages": msgs,
        }

    return {
        "trajectory": [
            step("t0", "ls", [s, i, a0, o0]),
            step("t1", "cat f", [s, i, a0, elided, a1, o1]),
            step(EXIT, "", [s, i, a0, elided, a1, o1, a2, o2]),
        ],
        "history": [s, i, a0, o0, a1, o1, a2, o2],
        "info": {
            "swe_agent_version": "1.0.1",
            "exit_status": "submitted (exit_cost)",
            "model_stats": {"tokens_sent": 90, "tokens_received": 9, "api_calls": 3},
        },
        "replay_config": json.dumps(
            {
                "agent": {
                    "model": {"name": "m32"},
                    "history_processors": [{"type": "last_n_observations", "n": 1}],
                }
            }
        ),
    }


def _marked_user(text: str, marked: bool) -> dict:
    part = {"type": "text", "text": text}
    if marked:
        part["cache_control"] = {"type": "ephemeral"}
    return {"role": "user", "content": [part], "agent": "main", "message_type": "observation"}


def _tool_call(thought: str, action: str, cid: str, name: str, args: str) -> dict:
    return {
        "role": "assistant",
        "content": thought,
        "thought": thought,
        "action": action,
        "agent": "main",
        "message_type": "action",
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
        ],
    }


def _tool(text: str, cid: str, marked: bool) -> dict:
    part = {"type": "text", "text": text}
    m = {
        "role": "tool",
        "content": [part],
        "agent": "main",
        "message_type": "observation",
        "tool_call_ids": [cid],
    }
    if marked:
        part["cache_control"] = {"type": "ephemeral"}
        m["cache_control"] = {"type": "ephemeral"}
    return m


def query_doc() -> dict:
    s = _sys()
    a0 = _tool_call("t0", "ls", "c1", "bash", '{"command":"ls"}')
    a1 = _tool_call("t1", "submit", "c2", "submit", "{}")

    def step(thought, action, query):
        return {
            "thought": thought,
            "action": action,
            "response": thought,
            "observation": "",
            "query": query,
        }

    return {
        "trajectory": [
            step("t0", "ls", [s, _marked_user("Fix bug.", True)]),
            step("t1", "submit", [s, _marked_user("Fix bug.", True), a0, _tool("f", "c1", True)]),
            step(EXIT, "", [{}]),
        ],
        "history": [
            s,
            _marked_user("Fix bug.", False),
            a0,
            _tool("f", "c1", False),
            a1,
            _tool("diff", "c2", False),
        ],
        "info": {
            "swe_agent_version": "1.1.0",
            "exit_status": "submitted (exit_cost)",
            "model_stats": {"tokens_sent": 40, "tokens_received": 5, "api_calls": 2},
        },
        "replay_config": {
            "agent": {
                "model": {"name": "c4"},
                "history_processors": [{"type": "cache_control", "last_n_messages": 2}],
            }
        },
    }
