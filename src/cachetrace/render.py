"""Rendering a model call into chunks.

A renderer maps one call of a trajectory to a list of chunks. A chunk is either a text piece or a
framing token (``<|im_start|>``, ``<|im_end|>``). Each chunk is tokenized on its own and memoized
by key (see ``tokens.TokenStore``); the call's token sequence is the concatenation of its chunk
tokens. Text chunks are always separated by framing tokens, so for tokenizers that treat those as
special tokens chunk-wise tokenization equals whole-string tokenization (checked by
``cachetrace verify-tokens``).

``chatml_generic`` (every dataset):

- each message is ``<|im_start|>`` + ``role\\n`` + body + ``<|im_end|>`` + ``\\n``;
- the tool definitions message is rendered as role ``system`` with body ``# Tools\\n`` + content;
- assistant reasoning becomes ``<think>\\n`` + reasoning + ``\\n</think>\\n\\n`` before the content
  when ``keep_reasoning`` is set (the default);
- each assistant tool call appends ``<tool_call>\\n{"name": <name>, "arguments": <arguments>}``
  + ``\\n</tool_call>``, with the arguments JSON text inserted as stored, preceded by ``\\n``
  unless it is the first call of a message with empty content (the Qwen3 template rule; without
  it the generation prompt's newline and the next turn's newline merge into one token, so a
  call that only adds an empty-content tool call would not extend the previous prompt);
- a ``tool`` message is rendered as role ``user`` with body ``<tool_response>\\n`` + content +
  ``\\n</tool_response>``, one turn per tool message;
- the generation prompt ``<|im_start|>assistant\\n`` ends the call.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

from .schema import Call, Message, Trajectory

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
FRAMING = (IM_START, IM_END)


@dataclass(frozen=True)
class Chunk:
    """A text piece, or a framing token when ``special`` is set (then ``text`` is empty)."""

    text: str = ""
    special: str | None = None
    key: str = ""  # memo key; empty means "hash of the text"

    def memo_key(self) -> str:
        if self.special is not None:
            return "special:" + self.special
        if self.key:
            return self.key
        return "text:" + hashlib.blake2b(self.text.encode("utf-8"), digest_size=16).hexdigest()

    def as_text(self) -> str:
        """The chunk as it appears in the whole rendered string."""
        return self.special if self.special is not None else self.text


def special(name: str) -> Chunk:
    if name not in FRAMING:
        raise ValueError(f"unknown framing token {name!r}")
    return Chunk(special=name)


def render_text(chunks: list[Chunk]) -> str:
    return "".join(c.as_text() for c in chunks)


class Renderer(Protocol):
    id: str

    def chunks(
        self, traj: Trajectory, call: Call, *, generation_prompt: bool = True
    ) -> list[Chunk]: ...


def tool_call_text(name: str, arguments: str, *, lead: bool = True) -> str:
    return (
        ("\n" if lead else "")
        + "<tool_call>\n"
        + '{"name": '
        + json.dumps(name, ensure_ascii=False)
        + ', "arguments": '
        + arguments
        + "}\n</tool_call>"
    )


class ChatMLGeneric:
    """The generic ChatML renderer used for every dataset (see the module docstring)."""

    def __init__(
        self, *, keep_reasoning: bool = True, include_tools: bool = True, memo: int = 50_000
    ) -> None:
        self.keep_reasoning = keep_reasoning
        self.include_tools = include_tools
        self.id = "chatml_generic"
        # The variant names every option that changes the rendered text; memo keys carry it.
        self.variant = f"chatml_generic:r{int(keep_reasoning)}:t{int(include_tools)}:q3sep"
        self._memo: OrderedDict[str, tuple[Chunk, ...]] = OrderedDict()
        self._memo_max = memo

    def describe(self) -> dict:
        return {
            "renderer": self.id,
            "keep_reasoning": self.keep_reasoning,
            "include_tools": self.include_tools,
            "tool_call_separator": "qwen3",
        }

    def role_and_body(self, m: Message) -> tuple[str, str] | None:
        if m.role == "tools":
            if not self.include_tools:
                return None
            return "system", "# Tools\n" + m.content
        if m.role == "tool":
            return "user", "<tool_response>\n" + m.content + "\n</tool_response>"
        body = m.content
        if m.role == "assistant":
            if self.keep_reasoning and m.reasoning is not None:
                body = "<think>\n" + m.reasoning + "\n</think>\n\n" + body
            for k, (name, args) in enumerate(m.tool_calls):
                body += tool_call_text(name, args, lead=bool(k or m.content))
        return m.role, body

    def message_chunks(self, m: Message) -> tuple[Chunk, ...]:
        hit = self._memo.get(m.sha)
        if hit is not None:
            self._memo.move_to_end(m.sha)
            return hit
        rb = self.role_and_body(m)
        if rb is None:
            out: tuple[Chunk, ...] = ()
        else:
            role, body = rb
            out = (
                special(IM_START),
                Chunk(text=role + "\n" + body, key=f"{self.variant}:{m.sha}"),
                special(IM_END),
                Chunk(text="\n", key="lit:nl"),
            )
        self._memo[m.sha] = out
        if len(self._memo) > self._memo_max:
            self._memo.popitem(last=False)
        return out

    def chunks(
        self, traj: Trajectory, call: Call, *, generation_prompt: bool = True
    ) -> list[Chunk]:
        out: list[Chunk] = []
        for i in call.input:
            out.extend(self.message_chunks(traj.msgs[i]))
        if generation_prompt:
            out.append(special(IM_START))
            out.append(Chunk(text="assistant\n", key="lit:assistant_nl"))
        return out


RENDERERS = {"chatml_generic": ChatMLGeneric}


def renderer_for(name: str, dataset_cfg: dict | None = None) -> ChatMLGeneric:
    """Build a renderer with the per-dataset options from ``config/datasets.toml``.

    ``render_tools = false`` drops tool definitions (D1: only two of the twelve entries record
    them, so renders stay comparable across entries).
    """
    if name not in RENDERERS:
        raise KeyError(f"unknown renderer {name!r}; known: {sorted(RENDERERS)}")
    cfg = dataset_cfg or {}
    return RENDERERS[name](include_tools=bool(cfg.get("render_tools", True)))
