"""Handwritten Open-SWE-Traces rows (D4 layout): final message lists plus tool definitions.

Built in code instead of a literal file to stay under the fixture size rule.
"""

import json


def msg(role, content, reasoning=None, calls=None):
    return {
        "role": role,
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": (
            [
                {"function": {"arguments": a, "name": n}, "id": f"call_{k}", "type": "function"}
                for k, (n, a) in enumerate(calls)
            ]
            if calls
            else None
        ),
    }


TOOL_DEF = {
    "type": "function",
    "function": {"name": "bash", "description": "run a command", "parameters": {"type": "object"}},
}


def row(iid, tid, *, steps=2, resolved=1, observation="file list", extra_msgs=None, tools=True):
    """A trajectory with `steps` assistant tool calls, each answered by a tool message."""
    msgs = [msg("system", "You are a coding agent."), msg("user", f"Fix the bug in {iid}.")]
    for k in range(steps):
        msgs.append(msg("assistant", "", reasoning=f"think {k}", calls=[("bash", '{"cmd":"ls"}')]))
        msgs.append(msg("tool", f"{observation} {k}"))
    msgs.append(msg("assistant", "Done."))
    msgs += extra_msgs or []
    return {
        "instance_id": iid,
        "repo": "org/" + iid.split("_")[0],
        "license": "MIT",
        "language": "python",
        "trajectory_id": tid,
        "messages": msgs,
        "tools": [json.dumps(TOOL_DEF)] if tools else [],
        "resolved": resolved,
        "metadata": {
            "category": "bug",
            "teacher_model": {
                "name": "Teacher-1",
                "enable_thinking": True,
                "reasoning_effort": "x",
            },
        },
        "hf_dataset_name": "example/tasks",
    }
