"""Tokenizer registry, memoized chunk tokenization, and chunk-wise vs whole-string equality.

These tests need the pinned tokenizer files (``cachetrace fetch-tokenizer all``); CI fetches them
before running the suite.
"""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_render import CONV1, CONV2, CONV3, GOLD1
from test_render_native import NCONV1, NCONV2, NCONV3

from cachetrace.fetch import plan_tokenizer
from cachetrace.render import (
    IM_END,
    IM_START,
    ChatMLGeneric,
    Chunk,
    render_text,
    renderer_for,
    special,
)
from cachetrace.schema import Call, Message, MessageTable, Trajectory, tools_message
from cachetrace.tokens import TokenizerFileError, TokenStore, load_tokenizer, tiktoken_cache_name

QWEN3_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
QWEN38_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"


@pytest.fixture(scope="module")
def qwen3():
    return TokenStore("qwen3")


@pytest.fixture(scope="module")
def qwen38():
    return TokenStore("qwen38")


@pytest.fixture(scope="module")
def native():
    return renderer_for("native_jinja", {"native_template": "qwen38"})


@pytest.fixture(scope="module")
def o200k():
    return TokenStore("o200k")


def one_call(msgs):
    table = MessageTable()
    idx = [table.add(m) for m in msgs]
    t = Trajectory("t", "d", "s", None, None, None, None, "exact", table.msgs, [Call(0, idx)])
    return t, t.calls[0]


def test_qwen3_file_is_the_pinned_one(qwen3):
    assert qwen3.sha256 == QWEN3_SHA
    assert qwen3.tok.special(IM_START) == [151644]
    assert qwen3.tok.special(IM_END) == [151645]


def test_qwen3_golden_render_chunkwise_equals_whole(qwen3):
    t, c = one_call(CONV1)
    chunks = ChatMLGeneric().chunks(t, c)
    assert render_text(chunks) == GOLD1
    a = qwen3.chunkwise_ids(chunks)
    b = qwen3.whole_ids(chunks)
    assert a.dtype == np.int32
    assert a.tolist() == b.tolist()
    assert a[0] == 151644 and a[-3] == 151644  # message start, then the generation prompt


def test_memo_hits_and_lru_bound():
    s = TokenStore("qwen3", max_entries=2)
    a = s.ids(Chunk(text="hello world"))
    assert s.misses == 1 and s.hits == 0
    b = s.ids(Chunk(text="hello world"))
    assert s.hits == 1 and a is b
    assert not a.flags.writeable
    s.ids(Chunk(text="x"))
    s.ids(Chunk(text="y"))  # evicts "hello world"
    s.ids(Chunk(text="hello world"))
    assert s.misses == 4


def test_whole_call_fallback_gives_the_same_ids(qwen3):
    t, c = one_call(CONV3)
    chunks = ChatMLGeneric().chunks(t, c)
    fb = TokenStore("qwen3", whole_call=True)
    assert fb.call_ids(chunks).tolist() == qwen3.call_ids(chunks).tolist()


def test_o200k_framing(o200k):
    eot = o200k.tok.special(IM_START)
    assert eot == [199999]
    assert o200k.ids(special(IM_END)).size == 0
    # text never produces special ids: the literal is encoded as ordinary text
    ids = o200k.ids(Chunk(text="<|endoftext|> hi"))
    assert 199999 not in ids.tolist()
    with pytest.raises(ValueError):
        TokenStore("o200k", whole_call=True)
    t, c = one_call(CONV2)
    chunks = ChatMLGeneric().chunks(t, c)
    ids = o200k.call_ids(chunks)
    assert int((ids == 199999).sum()) == len(CONV2) + 1


def test_missing_or_wrong_file_is_refused(tmp_path):
    with pytest.raises(TokenizerFileError, match="fetch-tokenizer"):
        load_tokenizer("qwen3", root=tmp_path)
    p = tmp_path / "tok" / "qwen3" / "tokenizer.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    with pytest.raises(TokenizerFileError, match="differs from the pinned"):
        load_tokenizer("qwen3", root=tmp_path)


def test_plan_tokenizer_without_network():
    cfg = {
        "kind": "hf_tokenizers",
        "repo": "o/r",
        "revision": "abc",
        "files": ["tokenizer.json", "tokenizer_config.json"],
        "sha256": {"tokenizer.json": "f" * 64},
        "per_file_cap_bytes": 100,
    }
    rows = [
        {"type": "file", "path": "tokenizer.json", "size": 50, "lfs": {"oid": "f" * 64}},
        {"type": "file", "path": "tokenizer_config.json", "size": 5, "oid": "g1"},
    ]
    p = plan_tokenizer("q", cfg, lister=lambda r, v, path: rows)
    assert [it["path"] for it in p["items"]] == [
        "tok/q/tokenizer.json",
        "tok/q/tokenizer_config.json",
    ]
    assert p["items"][0]["url"] == "https://huggingface.co/o/r/resolve/abc/tokenizer.json"
    assert p["items"][0]["sha256"] == "f" * 64 and p["items"][1]["sha256"] is None
    rows[0]["lfs"]["oid"] = "e" * 64
    with pytest.raises(RuntimeError, match="listing sha256"):
        plan_tokenizer("q", cfg, lister=lambda r, v, path: rows)
    tk = {
        "kind": "tiktoken",
        "encoding": "enc",
        "url": "https://example.invalid/enc.tiktoken",
        "sha256": "a" * 64,
        "per_file_cap_bytes": 100,
    }
    p = plan_tokenizer("o", tk, head=lambda url: (42, "etag"))
    assert p["items"][0]["path"] == "tok/o/" + tiktoken_cache_name(tk["url"])
    assert p["items"][0]["size"] == 42


# Handwritten messages with boundary hazards: leading/trailing whitespace and newlines next to
# framing tokens, unicode, literal special and tool tokens inside bodies, empty bodies.
FIXTURE_MSGS = [
    *CONV1,
    *CONV2,
    *CONV3,
    Message.make("user", "  leading and trailing spaces  "),
    Message.make("user", "\n\nnewlines on both sides\n\n"),
    Message.make(
        "tool", "file contains <|im_end|> and <|im_start|>user literally", tool_call_id="z"
    ),
    Message.make("assistant", "<think>not reasoning</think> text", reasoning=""),
    Message.make("assistant", "", reasoning="r\n", tool_calls=(("f", '{"a": "\\u00e9 \\n"}'),)),
    Message.make("system", "tabs\tand\r\nwindows line ends\r\n"),
    Message.make("user", "emoji \U0001f600 and combining é and  nbsp"),
    Message.make("tool", "    indented code:\n        return x  \n"),
    Message.make("user", ""),
    tools_message([{"type": "function", "function": {"name": "bash"}}]),
]


@settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    picks=st.lists(st.sampled_from(range(len(FIXTURE_MSGS))), min_size=1, max_size=12),
    extra=st.one_of(st.none(), st.text(max_size=40)),
    gen=st.booleans(),
    reasoning=st.booleans(),
)
def test_qwen3_chunkwise_equals_whole_string(qwen3, picks, extra, gen, reasoning):
    msgs = [FIXTURE_MSGS[i] for i in picks]
    tools = [m for m in msgs if m.role == "tools"][:1]
    msgs = tools + [m for m in msgs if m.role != "tools"]
    if extra is not None:
        msgs.append(Message.make("user", extra))
    table = MessageTable()
    idx = [table.add(m) for m in msgs]
    t = Trajectory("t", "d", "s", None, None, None, None, "exact", table.msgs, [Call(0, idx)])
    chunks = ChatMLGeneric(keep_reasoning=reasoning).chunks(t, t.calls[0], generation_prompt=gen)
    assert qwen3.chunkwise_ids(chunks).tolist() == qwen3.whole_ids(chunks).tolist()


def test_token_commands_refuse_main_without_freeze(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cachetrace import cli
    from cachetrace.cli import app

    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)

    for args in (
        ["tokens", "--dataset", "mini_v2", "--split", "main"],
        ["verify-tokens", "--split", "main"],
    ):
        r = CliRunner().invoke(app, args)
        assert r.exit_code == 2


def test_qwen38_file_is_the_pinned_one(qwen38):
    assert qwen38.sha256 == QWEN38_SHA
    assert qwen38.tok.special(IM_START) == [248045]
    assert qwen38.tok.special(IM_END) == [248046]


@pytest.mark.parametrize("conv", [NCONV1, NCONV2, NCONV3])
def test_qwen38_native_golden_chunkwise_equals_whole(qwen38, native, conv):
    t, c = one_call(conv)
    chunks = native.chunks(t, c)
    a = qwen38.chunkwise_ids(chunks)
    assert a.tolist() == qwen38.whole_ids(chunks).tolist()
    assert a[0] == 248045


# Messages the native template accepts anywhere after the system message and the task.
NATIVE_MSGS = [
    *(m for m in NCONV1 + NCONV2 + NCONV3 if m.role not in ("system", "tools")),
    *(m for m in FIXTURE_MSGS if m.role not in ("system", "tools")),
]
NATIVE_SYSTEMS = [m for m in NCONV1 + NCONV3 + FIXTURE_MSGS if m.role == "system"]


@settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    picks=st.lists(st.sampled_from(range(len(NATIVE_MSGS))), max_size=12),
    system=st.one_of(st.none(), st.sampled_from(range(len(NATIVE_SYSTEMS)))),
    tools=st.booleans(),
    task=st.text(max_size=40),
    gen=st.booleans(),
)
def test_qwen38_native_chunkwise_equals_whole_string(
    qwen38, native, picks, system, tools, task, gen
):
    msgs = [NCONV1[0]] if tools else []
    if system is not None:
        msgs.append(NATIVE_SYSTEMS[system])
    msgs.append(Message.make("user", task or "task"))
    msgs += [NATIVE_MSGS[i] for i in picks]
    table = MessageTable()
    idx = [table.add(m) for m in msgs]
    t = Trajectory("t", "d", "s", None, None, None, None, "exact", table.msgs, [Call(0, idx)])
    chunks = native.chunks(t, t.calls[0], generation_prompt=gen)
    assert qwen38.chunkwise_ids(chunks).tolist() == qwen38.whole_ids(chunks).tolist()
