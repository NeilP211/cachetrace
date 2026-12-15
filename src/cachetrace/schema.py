"""Canonical trajectory schema shared by every loader and analysis.

A trajectory stores each distinct message once (deduplicated by content hash) and describes
every model call as a list of indices into that message table, so storage stays linear in the
number of messages even when each call resends the whole history.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

ROLES = ("system", "user", "assistant", "tool", "tools")
EXACTNESS = ("exact", "append_only_by_design", "reconstructed")
Exactness = Literal["exact", "append_only_by_design", "reconstructed"]

# One benchmark name for SWE-bench ids in every dataset, so a task lands in the same split
# no matter which dataset it comes from.
SWE_BENCH = "swe-bench"

# A task is in the dev split when the first byte of its key hash is below this value
# (26 / 256 is about 10.2%).
DEV_BYTE_LIMIT = 26


def _canon(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def message_sha(
    role: str,
    content: str,
    reasoning: str | None,
    tool_calls: tuple[tuple[str, str], ...],
    tool_call_id: str | None,
) -> str:
    """blake2b-128 hex over a canonical encoding of every message field."""
    payload = _canon([role, content, reasoning, [list(tc) for tc in tool_calls], tool_call_id])
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    reasoning: str | None
    tool_calls: tuple[tuple[str, str], ...]
    tool_call_id: str | None
    sha: str

    @classmethod
    def make(
        cls,
        role: str,
        content: str,
        reasoning: str | None = None,
        tool_calls: tuple[tuple[str, str], ...] = (),
        tool_call_id: str | None = None,
    ) -> Message:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        tc = tuple((str(n), str(a)) for n, a in tool_calls)
        return cls(
            role,
            content,
            reasoning,
            tc,
            tool_call_id,
            message_sha(role, content, reasoning, tc, tool_call_id),
        )

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "reasoning": self.reasoning,
            "tool_calls": [list(tc) for tc in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "sha": self.sha,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Message:
        m = cls.make(
            d["role"],
            d["content"],
            d.get("reasoning"),
            tuple(tuple(tc) for tc in d.get("tool_calls") or ()),
            d.get("tool_call_id"),
        )
        if "sha" in d and d["sha"] != m.sha:
            raise ValueError("message sha does not match its fields")
        return m


@dataclass(frozen=True)
class Usage:
    """Provider-reported counts in provider tokens. Any field may be None."""

    prompt: int | None = None
    completion: int | None = None
    cached: int | None = None
    cache_write: int | None = None
    route: str | None = None

    def to_dict(self) -> dict:
        return {
            "prompt": self.prompt,
            "completion": self.completion,
            "cached": self.cached,
            "cache_write": self.cache_write,
            "route": self.route,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> Usage | None:
        if d is None:
            return None
        return cls(
            d.get("prompt"),
            d.get("completion"),
            d.get("cached"),
            d.get("cache_write"),
            d.get("route"),
        )


@dataclass
class Call:
    idx: int
    input: list[int]
    output: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    usage: Usage | None = None

    def to_dict(self) -> dict:
        return {
            "idx": self.idx,
            "input": self.input,
            "output": self.output,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "usage": self.usage.to_dict() if self.usage else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Call:
        return cls(
            d["idx"],
            list(d["input"]),
            d.get("output"),
            d.get("t_start"),
            d.get("t_end"),
            Usage.from_dict(d.get("usage")),
        )


class MessageTable:
    """Builds the deduplicated message list of a trajectory."""

    def __init__(self) -> None:
        self.msgs: list[Message] = []
        self._index: dict[str, int] = {}

    def add(self, m: Message) -> int:
        i = self._index.get(m.sha)
        if i is None:
            i = len(self.msgs)
            self.msgs.append(m)
            self._index[m.sha] = i
        return i


@dataclass
class Trajectory:
    traj_id: str
    dataset: str
    scaffold: str
    scaffold_version: str | None
    benchmark: str | None
    task_id: str | None
    model: str | None
    exactness: Exactness
    msgs: list[Message]
    calls: list[Call]
    final_transcript: list[int] | None = None
    flags: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.exactness not in EXACTNESS:
            raise ValueError(f"bad exactness {self.exactness!r}")
        n = len(self.msgs)
        shas = [m.sha for m in self.msgs]
        if len(set(shas)) != n:
            raise ValueError("messages are not deduplicated")
        # A scaffold may change its tool list between calls, so a trajectory can hold several
        # tools messages; each call sends at most one, and it comes first.
        tools_idx = {i for i, m in enumerate(self.msgs) if m.role == "tools"}
        for m in self.msgs:
            if m.role == "tools":
                json.loads(m.content)  # must be JSON text
        prev = None
        for c in self.calls:
            if prev is not None and c.idx <= prev:
                raise ValueError("calls not sorted by idx")
            prev = c.idx
            for i in c.input:
                if not 0 <= i < n:
                    raise ValueError(f"call {c.idx} input index {i} out of range")
            if c.output is not None and not 0 <= c.output < n:
                raise ValueError(f"call {c.idx} output index out of range")
            in_tools = [k for k, i in enumerate(c.input) if i in tools_idx]
            if len(in_tools) > 1:
                raise ValueError(f"call {c.idx} sends more than one tools message")
            if in_tools and in_tools[0] != 0:
                raise ValueError("tools message must come first in a call input")
        if self.final_transcript is not None:
            for i in self.final_transcript:
                if not 0 <= i < n:
                    raise ValueError("final_transcript index out of range")
        if self.exactness == "reconstructed" and not self.flags.get("reconstructed_by"):
            raise ValueError("reconstructed trajectories must name their reconstruction")

    def to_dict(self) -> dict:
        return {
            "traj_id": self.traj_id,
            "dataset": self.dataset,
            "scaffold": self.scaffold,
            "scaffold_version": self.scaffold_version,
            "benchmark": self.benchmark,
            "task_id": self.task_id,
            "model": self.model,
            "exactness": self.exactness,
            "msgs": [m.to_dict() for m in self.msgs],
            "calls": [c.to_dict() for c in self.calls],
            "final_transcript": self.final_transcript,
            "flags": self.flags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Trajectory:
        t = cls(
            d["traj_id"],
            d["dataset"],
            d["scaffold"],
            d.get("scaffold_version"),
            d.get("benchmark"),
            d.get("task_id"),
            d.get("model"),
            d["exactness"],
            [Message.from_dict(m) for m in d["msgs"]],
            [Call.from_dict(c) for c in d["calls"]],
            d.get("final_transcript"),
            dict(d.get("flags") or {}),
        )
        return t

    def dumps(self) -> str:
        return _canon(self.to_dict())

    @classmethod
    def loads(cls, s: str) -> Trajectory:
        return cls.from_dict(json.loads(s))


def tools_message(tools: Any) -> Message:
    """Tool definitions as one pseudo-message; source key order is preserved."""
    return Message.make("tools", _canon(tools))


# ---------------------------------------------------------------- split


def split_key(
    benchmark: str | None, task_id: str | None, dataset: str, traj_id: str
) -> tuple[str, str]:
    """Return (kind, key) where kind is "task" or "trajectory"."""
    if task_id:
        return "task", f"{benchmark}:{task_id}"
    return "trajectory", f"{dataset}:{traj_id}"


def split_of_key(
    key: str, forced_dev: frozenset[str] | set[str] = frozenset(), task_id: str | None = None
) -> str:
    if task_id is not None and task_id in forced_dev:
        return "dev"
    first = hashlib.sha1(key.encode("utf-8")).digest()[0]
    return "dev" if first < DEV_BYTE_LIMIT else "main"


def split_of(traj: Trajectory, forced_dev: frozenset[str] | set[str] = frozenset()) -> str:
    _, key = split_key(traj.benchmark, traj.task_id, traj.dataset, traj.traj_id)
    return split_of_key(key, forced_dev, traj.task_id)
