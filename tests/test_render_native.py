"""Golden tests for the native template renderer (the D4 teacher's own chat template).

Expected strings are written by hand from reading the pinned Qwen/Qwen3.8-27B
``chat_template.jinja``. The template file is fetched with the tokenizer files
(``cachetrace fetch-tokenizer qwen38``); CI fetches it before running the suite.
"""

import pytest
from jinja2.exceptions import SecurityError, TemplateError
from test_render import traj_of

from cachetrace.render import (
    FRAMING,
    IM_END,
    IM_START,
    Chunk,
    NativeJinja,
    render_text,
    renderer_for,
    special,
)
from cachetrace.schema import Message, tools_message

XHIGH = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
    "clarity in the final answer."
)

IMPORTANT = """

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must \
be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the \
function call, but NOT after
- If there is no function call available, answer the question like normal with your current \
knowledge and do not tell the user about function calls
</IMPORTANT>"""


@pytest.fixture(scope="module")
def native():
    return renderer_for("native_jinja", {"native_template": "qwen38"})


def render(r, msgs, generation_prompt=True):
    t, c = traj_of(msgs)
    return render_text(r.chunks(t, c, generation_prompt=generation_prompt))


BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
    },
}

NCONV1 = [
    tools_message([BASH]),
    Message.make("system", "You fix bugs."),
    Message.make("user", "Fix the failing test."),
    Message.make(
        "assistant",
        "I will list the files.",
        reasoning="Look at the tests first.",
        tool_calls=(("bash", '{"command": "ls -la"}'),),
    ),
    Message.make("tool", "a.py\nb.py\n"),
]

NGOLD1 = (
    "<|im_start|>system\n" + XHIGH + "\n\n# Tools\n\nYou have access to the following functions:"
    '\n\n<tools>\n{"type": "function", "function": {"name": "bash", "description": "Run a '
    'command.", "parameters": {"type": "object", "properties": {"command": {"type": '
    '"string"}}}}}\n</tools>' + IMPORTANT + "\n\nYou fix bugs.<|im_end|>\n"
    "<|im_start|>user\nFix the failing test.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nLook at the tests first.\n</think>\n\nI will list the files."
    "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n"
    "</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\na.py\nb.py\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)


def test_native_golden_1_tools_reasoning_and_tool_call(native):
    assert render(native, NCONV1) == NGOLD1


# Reasoning on an assistant turn before the last user query and on one after it; two
# consecutive tool results share one user turn.
NCONV2 = [
    Message.make("system", "S"),
    Message.make("user", "Q1"),
    Message.make("assistant", "A1", reasoning=" r1 "),
    Message.make("user", "Q2"),
    Message.make(
        "assistant",
        "",
        reasoning="r2",
        tool_calls=(("bash", '{"command": "pytest", "timeout": 30}'),),
    ),
    Message.make("tool", "out1"),
    Message.make("tool", "out2"),
]

NGOLD2_HEAD = "<|im_start|>system\n" + XHIGH + "\n\nS<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n"
NGOLD2_TAIL = (
    "<|im_start|>user\nQ2<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nr2\n</think>\n\n<tool_call>\n<function=bash>\n"
    "<parameter=command>\npytest\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n"
    "</function>\n</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\nout1\n</tool_response>\n<tool_response>\nout2\n"
    "</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)
NGOLD2 = (
    NGOLD2_HEAD + "<|im_start|>assistant\n<think>\nr1\n</think>\n\nA1<|im_end|>\n" + NGOLD2_TAIL
)
NGOLD2_DROPPED = NGOLD2_HEAD + "<|im_start|>assistant\nA1<|im_end|>\n" + NGOLD2_TAIL


def test_native_golden_2_reasoning_before_and_after_last_user_query(native):
    # Template default (preserve_thinking undefined): every turn keeps its reasoning.
    assert render(native, NCONV2) == NGOLD2
    # preserve_thinking=false drops reasoning only before the last user query.
    dropped = renderer_for(
        "native_jinja", {"native_template": "qwen38"}, template_kwargs={"preserve_thinking": False}
    )
    assert render(dropped, NCONV2) == NGOLD2_DROPPED


NCONV3 = [
    Message.make("system", "  Be brief.  \n"),
    Message.make("user", "Open the file.\n"),
    Message.make(
        "assistant",
        "Opening. ",
        tool_calls=(
            ("view", '{"path": "src/\\u00e4.py", "opts": {"r": true}}'),
            ("bash", '{"command": "wc -l src/ä.py"}'),
        ),
    ),
    Message.make("tool", "1 src/ä.py"),
]

NGOLD3 = (
    "<|im_start|>system\nBe brief.<|im_end|>\n"
    "<|im_start|>user\nOpen the file.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\nOpening.\n\n<tool_call>\n<function=view>\n"
    "<parameter=path>\nsrc/ä.py\n</parameter>\n<parameter=opts>\n"
    '{"r": true}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bash>\n'
    "<parameter=command>\nwc -l src/ä.py\n</parameter>\n</function>\n</tool_call>"
    "<|im_end|>\n"
    "<|im_start|>user\n<tool_response>\n1 src/ä.py\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def test_native_golden_3_trim_no_reasoning_two_calls_thinking_off():
    r = renderer_for(
        "native_jinja", {"native_template": "qwen38"}, template_kwargs={"enable_thinking": False}
    )
    assert render(r, NCONV3) == NGOLD3


def test_native_chunks_split_at_framing_tokens(native):
    t, c = traj_of(NCONV1)
    chunks = native.chunks(t, c)
    assert render_text(chunks) == NGOLD1
    assert all(ch.special in (None, *FRAMING) for ch in chunks)
    assert not any(f in ch.text for ch in chunks for f in FRAMING)
    # Text pieces are maximal: no two text chunks in a row.
    assert all(
        a.special is not None or b.special is not None
        for a, b in zip(chunks, chunks[1:], strict=False)
    )
    assert chunks[-2:] == [special(IM_START), Chunk(text="assistant\n<think>\n")]
    assert chunks[0] == special(IM_START)
    no_gen = native.chunks(t, c, generation_prompt=False)
    assert render_text(no_gen) == NGOLD1[: -len("<|im_start|>assistant\n<think>\n")]
    assert no_gen == chunks[:-2]


def test_native_output_is_the_turn_after_the_generation_prompt(native):
    role, body = native.role_and_body(NCONV2[4])
    assert role == "assistant"
    assert body == (
        "r2\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\npytest\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>"
    )
    # Prompt then output reproduces the next prompt's rendering of that turn.
    t, c = traj_of(NCONV2[:4])
    prompt = render_text(native.chunks(t, c))
    assert prompt + body + IM_END in NGOLD2


def test_native_describe_names_template_and_options(native):
    d = native.describe()
    assert d["renderer"] == "native_jinja"
    assert d["template"] == "qwen38/chat_template.jinja"
    assert d["template_sha256"].startswith("af16f654968d")
    assert d["template_kwargs"] == {} and d["include_tools"] is True


def test_native_refuses_bad_arguments_and_other_datasets(native):
    with pytest.raises(ValueError, match="native_template"):
        renderer_for("native_jinja", {"render_tools": False})
    t, c = traj_of(
        [Message.make("user", "q"), Message.make("assistant", "", tool_calls=(("f", "[1]"),))]
    )
    with pytest.raises(ValueError, match="JSON object"):
        native.chunks(t, c)
    t, c = traj_of([Message.make("system", "only a system message")])
    with pytest.raises(TemplateError, match="No user query"):
        native.chunks(t, c)


def test_native_template_file_hash_is_checked(tmp_path):
    p = tmp_path / "chat_template.jinja"
    p.write_text("{{ messages|length }}")
    with pytest.raises(ValueError, match="sha256"):
        NativeJinja.from_file(p, sha256="0" * 64, name="x/chat_template.jinja")


@pytest.mark.parametrize(
    "src",
    [
        "{{ messages.__class__ }}",
        "{{ ''.__class__ }}",
        "{{ messages.__class__.__mro__[1].__subclasses__() }}",
        "{% set x = messages.__class__ %}ok",
    ],
)
def test_template_touching_class_raises_security_error(src):
    r = NativeJinja(src, sha256="test", name="inline")
    t, c = traj_of([Message.make("user", "q")])
    with pytest.raises(SecurityError):
        r.chunks(t, c)
