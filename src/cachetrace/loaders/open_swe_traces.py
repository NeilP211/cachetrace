"""Loader for nvidia/Open-SWE-Traces (D4): final message lists of five coding harnesses.

Each parquet row is one finished trajectory: ``instance_id, trajectory_id, messages, tools,
resolved, metadata, ...``. ``messages`` is the final list (role, content, reasoning_content,
tool_calls); ``tools`` is a list of JSON tool definitions. There are no per-call inputs, no
timestamps and no token counts, so every call comes from the append-only reconstruction and the
trajectory is labeled ``reconstructed``. The published list is the final transcript
(``final_kind = published``).

The loader also records which known context-management markers appear in observation messages
(tool and user turns after the task), because a marker there means the published list already
went through a history processor.
"""

from __future__ import annotations

import json
import re

from ..reconstruct import append_only_trajectory
from ..schema import Message, MessageTable, Trajectory, tools_message

DATASET = "open_swe_traces"
ROLES = ("system", "user", "assistant", "tool")
# Metadata fields seen in the dataset; anything else could be a scaffold configuration.
KNOWN_METADATA = frozenset({"category", "teacher_model", "reference_patch", "model_patch"})

# History elision: an earlier observation replaced by a placeholder.
ELISION_MARKERS = {
    # SWE-agent last_n_observations (v1.0.1 source).
    "sweagent_last_n": re.compile(r"^Old environment output: \(\d+ lines omitted\)", re.M),
    # Placeholder text that replaces a cleared tool result.
    "tool_result_cleared": re.compile(r"tool result(?: content)? (?:has been |was )?cleared", re.I),
    "earlier_output_omitted": re.compile(
        r"(?:earlier|previous|old) (?:tool )?(?:output|observation)s? (?:omitted|removed|elided)",
        re.I,
    ),
}
# Truncation of one long observation when it was produced (append-only safe).
TRUNCATION_MARKERS = {
    "response_clipped": re.compile(r"<response clipped>"),
    "output_truncated": re.compile(
        r"(?:output|observation|result)[^\n]{0,40}(?:was |has been |been )?truncated", re.I
    ),
    "n_omitted": re.compile(
        r"\d+ (?:lines|characters|chars|tokens|bytes) (?:omitted|elided)", re.I
    ),
}


class ParseError(ValueError):
    pass


def markers_in(text: str) -> dict[str, list[str]]:
    return {
        "elision": [k for k, p in ELISION_MARKERS.items() if p.search(text)],
        "truncation": [
            k
            for k, p in TRUNCATION_MARKERS.items()
            if p.search(text) and not ELISION_MARKERS["sweagent_last_n"].search(text)
        ],
    }


def convert_message(m: dict) -> Message:
    role = m.get("role")
    if role not in ROLES:
        raise ParseError(f"unknown role {role!r}")
    content = m.get("content")
    if content is not None and not isinstance(content, str):
        raise ParseError(f"unsupported content type {type(content).__name__}")
    reasoning = m.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ParseError("unsupported reasoning type")
    calls = tuple(
        (
            str((tc.get("function") or {}).get("name")),
            str((tc.get("function") or {}).get("arguments")),
        )
        for tc in m.get("tool_calls") or []
    )
    return Message.make(role, content or "", reasoning, calls, m.get("tool_call_id"))


def parse_tools(tools) -> list | None:
    if not tools:
        return None
    out = []
    for s in tools:
        try:
            out.append(json.loads(s) if isinstance(s, str) else s)
        except json.JSONDecodeError as exc:
            raise ParseError(f"tool definition is not JSON: {exc}") from exc
    return out


def parse_row(
    row: dict, harness: str, teacher: str, dataset: str = DATASET, benchmark: str = "scale-swe"
) -> Trajectory:
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        raise ParseError("messages is not a list")
    table = MessageTable()
    final: list[int] = []
    tools = parse_tools(row.get("tools"))
    if tools is not None:
        final.append(table.add(tools_message(tools)))
    elision: set[str] = set()
    truncation: set[str] = set()
    seen_task = False
    for m in msgs:
        msg = convert_message(m)
        final.append(table.add(msg))
        if msg.role in ("tool", "user"):
            if msg.role == "user" and not seen_task:
                seen_task = True  # the task statement is not an observation
                continue
            found = markers_in(msg.content)
            elision.update(found["elision"])
            truncation.update(found["truncation"])
    meta = row.get("metadata") or {}
    teacher_model = dict(meta.get("teacher_model") or {})
    entry = f"{harness}/{teacher}"
    tid = row.get("trajectory_id")
    if not tid:
        raise ParseError("missing trajectory_id")
    flags = {
        "entry": entry,
        "harness": harness,
        "teacher": teacher,
        "trajectory_id": tid,
        "teacher_model": teacher_model,
        "category": meta.get("category"),
        "resolved": row.get("resolved"),
        "repo": row.get("repo"),
        "hf_dataset_name": row.get("hf_dataset_name"),
        "tools_recorded": tools is not None,
        "final_kind": "published",
        "elision_markers_seen": sorted(elision),
        "truncation_markers_seen": sorted(truncation),
        "metadata_keys": sorted(meta),
        "scaffold_config_in_metadata": any(k not in KNOWN_METADATA for k in meta),
    }
    t = Trajectory(
        traj_id=f"{entry}/{tid}",
        dataset=dataset,
        scaffold=harness,
        scaffold_version=None,
        benchmark=benchmark,
        task_id=row.get("instance_id") or None,
        model=teacher_model.get("name") or teacher,
        exactness="reconstructed",
        msgs=table.msgs,
        calls=[],
        final_transcript=final,
        flags=flags,
    )
    return append_only_trajectory(t)
