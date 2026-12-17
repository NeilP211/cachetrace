"""Golden tests for the generic ChatML renderer. Expected strings are written by hand."""

from cachetrace.render import IM_END, IM_START, ChatMLGeneric, Chunk, render_text, renderer_for
from cachetrace.schema import Call, Message, MessageTable, Trajectory, tools_message


def traj_of(msgs: list[Message]) -> tuple[Trajectory, Call]:
    table = MessageTable()
    idx = [table.add(m) for m in msgs]
    call = Call(idx=0, input=idx)
    t = Trajectory(
        traj_id="t",
        dataset="d",
        scaffold="s",
        scaffold_version=None,
        benchmark=None,
        task_id=None,
        model=None,
        exactness="exact",
        msgs=table.msgs,
        calls=[call],
    )
    t.validate()
    return t, call


def render(msgs, **kw):
    gen = kw.pop("generation_prompt", True)
    t, c = traj_of(msgs)
    return render_text(ChatMLGeneric(**kw).chunks(t, c, generation_prompt=gen))


CONV1 = [
    Message.make("system", "You are a helpful assistant."),
    Message.make("user", "List files."),
    Message.make("assistant", "I will run ls.", tool_calls=(("bash", '{"command": "ls"}'),)),
    Message.make("tool", "a.py\nb.py", tool_call_id="c1"),
]

GOLD1 = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nList files.<|im_end|>\n"
    "<|im_start|>assistant\nI will run ls.\n<tool_call>\n"
    '{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call><|im_end|>\n'
    "<|im_start|>user\n<tool_response>\na.py\nb.py\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n"
)


def test_golden_conversation_1_tool_call_and_response():
    assert render(CONV1) == GOLD1


CONV2 = [
    tools_message([{"name": "bash", "parameters": {"type": "object"}}]),
    Message.make("system", "S"),
    Message.make("user", "Q"),
    Message.make("assistant", "A", reasoning="think hard"),
    Message.make("user", "Again"),
]

GOLD2 = (
    '<|im_start|>system\n# Tools\n[{"name":"bash","parameters":{"type":"object"}}]<|im_end|>\n'
    "<|im_start|>system\nS<|im_end|>\n"
    "<|im_start|>user\nQ<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nthink hard\n</think>\n\nA<|im_end|>\n"
    "<|im_start|>user\nAgain<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def test_golden_conversation_2_tools_and_reasoning():
    assert render(CONV2) == GOLD2


def test_conversation_2_options():
    no_reason = render(CONV2, keep_reasoning=False)
    assert "<|im_start|>assistant\nA<|im_end|>\n" in no_reason
    assert "<think>" not in no_reason
    no_tools = render(CONV2, include_tools=False)
    assert no_tools == GOLD2.split("<|im_end|>\n", 1)[1]
    no_gen = render(CONV2, generation_prompt=False)
    assert no_gen == GOLD2[: -len("<|im_start|>assistant\n")]


CONV3 = [
    Message.make("system", "Sé"),
    Message.make("user", "naïve ✓ 日本  \n"),
    Message.make("assistant", "", tool_calls=(("read", '{"path":"x"}'), ("write", "{}"))),
    Message.make("tool", "ok", tool_call_id="a"),
    Message.make("tool", "", tool_call_id="b"),
]

GOLD3 = (
    "<|im_start|>system\nSé<|im_end|>\n"
    "<|im_start|>user\nnaïve ✓ 日本  \n<|im_end|>\n"
    "<|im_start|>assistant\n"
    '<tool_call>\n{"name": "read", "arguments": {"path":"x"}}\n</tool_call>'
    '\n<tool_call>\n{"name": "write", "arguments": {}}\n</tool_call><|im_end|>\n'
    "<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\n\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n"
)


def test_golden_conversation_3_unicode_empty_and_parallel_calls():
    assert render(CONV3) == GOLD3


def test_chunks_are_split_at_framing_tokens_and_keyed_by_message():
    t, c = traj_of(CONV1)
    r = ChatMLGeneric()
    chunks = r.chunks(t, c)
    assert len(chunks) == 4 * len(CONV1) + 2
    for i, ch in enumerate(chunks):
        if i % 4 == 0:
            assert ch.special == IM_START
        # text chunks never touch each other: every text chunk sits next to a framing token
        if ch.special is None and i + 1 < len(chunks):
            assert chunks[i + 1].special is not None
    assert chunks[2].special == IM_END
    assert chunks[1].memo_key() == f"{r.variant}:{CONV1[0].sha}"
    # the same message renders to the same chunk objects (memoized by sha)
    assert r.message_chunks(CONV1[0]) is r.message_chunks(CONV1[0])


def test_call_renders_only_its_input_in_order():
    t, _ = traj_of(CONV1)
    call = Call(idx=1, input=[1, 0])
    s = render_text(ChatMLGeneric().chunks(t, call))
    assert s == (
        "<|im_start|>user\nList files.<|im_end|>\n"
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_text_chunk_memo_key_defaults_to_hash():
    a, b = Chunk(text="x"), Chunk(text="x")
    assert a.memo_key() == b.memo_key() != Chunk(text="y").memo_key()


def test_renderer_for_reads_render_tools():
    assert renderer_for("chatml_generic", {"render_tools": False}).include_tools is False
    assert renderer_for("chatml_generic", {}).include_tools is True


def test_generation_prompt_is_a_token_prefix_of_an_empty_content_tool_call_turn():
    from cachetrace.tokens import TokenStore

    msgs = CONV3[:3]
    t = Trajectory(
        "t",
        "d",
        "s",
        None,
        None,
        None,
        None,
        "exact",
        list(msgs),
        [Call(0, [0, 1]), Call(1, [0, 1, 2])],
    )
    store = TokenStore("qwen3")
    r = ChatMLGeneric()
    a, b = (store.call_ids(r.chunks(t, c)) for c in t.calls)
    assert (b[: a.size] == a).all()
