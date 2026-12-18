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

``native_jinja`` (datasets with ``native_template``, D4 only): runs the model's own
``chat_template.jinja`` (pinned by sha256 with its tokenizer) for each call in a Jinja sandbox and
cuts the rendered string at framing tokens into chunks (see ``NativeJinja``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from jinja2 import nodes
from jinja2.exceptions import SecurityError, TemplateError
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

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


class _GenerationTag(Extension):
    """``{% generation %}`` ... ``{% endgeneration %}`` (a Hugging Face chat template tag that
    marks assistant text for training masks): the body is rendered unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


class _Sandbox(ImmutableSandboxedEnvironment):
    """Raises at the first unsafe attribute access instead of returning an undefined value."""

    def unsafe_undefined(self, obj, attribute):
        raise SecurityError(
            f"access to attribute {attribute!r} of {type(obj).__name__!r} object is unsafe"
        )


def _raise_exception(message):
    raise TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # Same signature and defaults as the transformers override: no HTML escaping.
    return json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


_FRAMING_SPLIT = re.compile("(" + "|".join(re.escape(f) for f in FRAMING) + ")")


def split_framing(text: str) -> list[Chunk]:
    """Cut a rendered string at framing tokens: maximal text pieces and framing chunks."""
    out: list[Chunk] = []
    for k, piece in enumerate(_FRAMING_SPLIT.split(text)):
        if k % 2:
            out.append(special(piece))
        elif piece:
            out.append(Chunk(text=piece))
    return out


def _arguments(name: str, text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"tool call {name!r}: arguments are not JSON: {e}") from e
    if not isinstance(value, dict):
        raise ValueError(f"tool call {name!r}: arguments are not a JSON object")
    return value


class NativeJinja:
    """A model's own chat template, rendered per call and cut at framing tokens.

    The template is data: it runs in a sandbox that refuses every unsafe attribute access, and
    only the names the Hugging Face renderer provides are defined (``raise_exception``, the
    non-escaping ``tojson``, the ``generation`` tag, loop controls). ``strftime_now`` is left out
    so renders never depend on the clock. Messages are passed as the template expects: tool
    definitions as ``tools`` (parsed from the ``tools`` message), reasoning as
    ``reasoning_content``, tool calls as ``{"type": "function", "function": {"name",
    "arguments"}}`` with the arguments parsed into an object. ``template_kwargs`` are passed to
    the template (for example ``enable_thinking``); the default passes none, so the template's
    own defaults apply.
    """

    id = "native_jinja"

    def __init__(
        self,
        template_text: str,
        *,
        sha256: str,
        name: str,
        include_tools: bool = True,
        template_kwargs: dict | None = None,
        memo: int = 50_000,
    ) -> None:
        env = _Sandbox(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[_GenerationTag, "jinja2.ext.loopcontrols"],
        )
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise_exception
        self._template = env.from_string(template_text)
        self.template_name = name
        self.template_sha256 = sha256
        self.include_tools = include_tools
        self.template_kwargs = dict(template_kwargs or {})
        kw = json.dumps(self.template_kwargs, sort_keys=True)
        self.variant = f"native_jinja:{sha256[:12]}:t{int(include_tools)}:{kw}"
        self._memo: OrderedDict[str, object] = OrderedDict()
        self._memo_max = memo

    @classmethod
    def from_file(cls, path: Path, *, sha256: str, name: str, **kw) -> NativeJinja:
        data = Path(path).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != sha256:
            raise ValueError(f"{path}: sha256 {got} differs from the pinned {sha256}")
        return cls(data.decode("utf-8"), sha256=sha256, name=name, **kw)

    def describe(self) -> dict:
        return {
            "renderer": self.id,
            "template": self.template_name,
            "template_sha256": self.template_sha256,
            "include_tools": self.include_tools,
            "template_kwargs": self.template_kwargs,
        }

    def _cached(self, key: str, make):
        hit = self._memo.get(key)
        if hit is not None:
            self._memo.move_to_end(key)
            return hit
        value = make()
        self._memo[key] = value
        if len(self._memo) > self._memo_max:
            self._memo.popitem(last=False)
        return value

    def message_dict(self, m: Message) -> dict:
        def make() -> dict:
            d: dict = {"role": m.role, "content": m.content}
            if m.reasoning is not None:
                d["reasoning_content"] = m.reasoning
            if m.tool_calls:
                d["tool_calls"] = [
                    {"type": "function", "function": {"name": n, "arguments": _arguments(n, a)}}
                    for n, a in m.tool_calls
                ]
            if m.tool_call_id is not None:
                d["tool_call_id"] = m.tool_call_id
            return d

        return self._cached("msg:" + m.sha, make)

    def _tools(self, m: Message) -> list:
        def make() -> list:
            value = json.loads(m.content)
            if not isinstance(value, list):
                raise ValueError("tool definitions are not a JSON list")
            return value

        return self._cached("tools:" + m.sha, make)

    def render(self, msgs: list[Message], *, generation_prompt: bool = True) -> str:
        tools = None
        messages = []
        for m in msgs:
            if m.role == "tools":
                if self.include_tools:
                    tools = self._tools(m)
            else:
                messages.append(self.message_dict(m))
        return self._template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=generation_prompt,
            **self.template_kwargs,
        )

    def chunks(
        self, traj: Trajectory, call: Call, *, generation_prompt: bool = True
    ) -> list[Chunk]:
        msgs = [traj.msgs[i] for i in call.input]
        return split_framing(self.render(msgs, generation_prompt=generation_prompt))

    def role_and_body(self, m: Message) -> tuple[str, str]:
        """The assistant turn as generated: the text after the generation prompt, without the
        closing ``<|im_end|>`` (the input-plus-output reference mode appends it)."""

        def make() -> tuple[str, str]:
            if m.role != "assistant":
                raise ValueError(f"only assistant turns are generated, not {m.role!r}")
            probe = Message.make("user", "probe")
            prompt = self.render([probe], generation_prompt=True)
            full = self.render([probe, m], generation_prompt=False)
            turn = full[len(prompt) :]
            if not full.startswith(prompt) or not turn.endswith(IM_END + "\n"):
                raise ValueError("the rendered turn does not extend the generation prompt")
            return "assistant", turn[: -len(IM_END + "\n")]

        return self._cached("out:" + m.sha, make)


RENDERERS = {"chatml_generic": ChatMLGeneric, "native_jinja": NativeJinja}


def renderer_for(
    name: str, dataset_cfg: dict | None = None, **options
) -> ChatMLGeneric | NativeJinja:
    """Build a renderer with the per-dataset options from ``config/datasets.toml``.

    ``render_tools = false`` drops tool definitions (D1: only two of the twelve entries record
    them, so renders stay comparable across entries). ``native_jinja`` needs the dataset's
    ``native_template`` (a tokenizer name whose pinned files include ``chat_template.jinja``);
    ``options`` go to the renderer (``template_kwargs`` for ``native_jinja``).
    """
    if name not in RENDERERS:
        raise KeyError(f"unknown renderer {name!r}; known: {sorted(RENDERERS)}")
    cfg = dataset_cfg or {}
    include_tools = bool(cfg.get("render_tools", True))
    if name == "chatml_generic":
        return ChatMLGeneric(include_tools=include_tools, **options)
    tok = cfg.get("native_template")
    if not tok:
        raise ValueError("native_jinja needs a dataset with native_template in datasets.toml")
    from .tokens import tok_dir, tokenizers_config

    fname = "chat_template.jinja"
    pinned = tokenizers_config()[tok]["sha256"][fname]
    return NativeJinja.from_file(
        tok_dir(tok) / fname,
        sha256=pinned,
        name=f"{tok}/{fname}",
        include_tools=include_tools,
        **options,
    )
