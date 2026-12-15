"""Oracle 3 and hand-calculated cases for the three reuse scopes."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cachetrace import reuse, reuse_reference
from cachetrace.render import IM_END, ChatMLGeneric, Chunk, special
from cachetrace.schema import Call, Message, Trajectory
from cachetrace.tokens import TokenStore

symbols = st.lists(st.integers(0, 3), max_size=50)
blocks = st.integers(1, 8)


def ids(seq):
    return np.asarray(seq, dtype=np.int32)


def trajectory(inputs):
    msgs = [Message.make("user", str(i)) for i in range(10)]
    calls = [Call(10 + i, seq) for i, seq in enumerate(inputs)]
    return Trajectory("t", "d", "s", None, None, None, None, "exact", msgs, calls)


@given(symbols, symbols, symbols)
def test_lcp_matches_python(prefix, a, b):
    x, y = prefix + a, prefix + b
    assert reuse.lcp(ids(x), ids(y)) == reuse_reference.lcp(x, y)


@given(symbols, symbols, symbols, blocks)
def test_hash_equality_iff_equal_through_entire_block(prefix, a, b, size):
    x, y = prefix + a, prefix + b
    left = reuse.BlockSeq.from_tokens(ids(x), "tok", size).materialize()
    right = reuse.BlockSeq.from_tokens(ids(y), "tok", size).materialize()
    assert left.dtype == np.uint64
    assert len(left) == len(x) // size
    assert len(right) == len(y) // size
    for i in range(min(len(left), len(right))):
        end = (i + 1) * size
        assert (left[i] == right[i]) == (x[:end] == y[:end])


@given(symbols, st.lists(symbols, min_size=2, max_size=8), blocks)
def test_delta_matches_direct_hashing(prefix, suffixes, size):
    base = None
    previous = []
    for suffix in suffixes:
        tokens = prefix + suffix
        shared = reuse_reference.lcp(previous, tokens)
        seq = reuse.BlockSeq.from_tokens(ids(tokens), "tok", size, base=base, shared_tokens=shared)
        assert seq.keep == shared // size
        assert len(seq.tail) == len(tokens) // size - seq.keep
        if seq.keep:
            assert seq.base is base
        assert seq.materialize().tolist() == reuse_reference.hashes(tokens, "tok", size)
        base, previous = seq, tokens


def test_chain_domains_and_deep_deltas():
    x = ids([5, 6, 7, 8])
    root = reuse.BlockSeq.from_tokens(x, "a", 2)
    assert root.materialize()[0] != reuse.BlockSeq.from_tokens(x, "b", 2).tail[0]
    assert root.materialize()[0] != reuse.BlockSeq.from_tokens(x, "a", 1).tail[1]
    with pytest.raises(ValueError):
        reuse.BlockSeq.from_tokens(x, "b", 2, base=root, shared_tokens=2)
    seq = root
    for _ in range(1100):
        seq = reuse.BlockSeq.from_tokens(x, "a", 2, base=seq, shared_tokens=4)
    assert seq.materialize().tolist() == root.materialize().tolist()


@given(symbols, symbols, symbols, blocks, st.integers(0, 60), st.integers(0, 60))
def test_block_floor_identity_and_limits(prefix, a, b, size, m, reserve):
    x, y = prefix + a, prefix + b
    common = reuse.lcp(ids(x), ids(y))
    one = reuse.cached_tokens(common, len(x), 1, min_prefill=reserve)
    assert reuse.cached_tokens(common, len(x), size, min_prefill=reserve) == one // size * size
    assert reuse.cached_tokens(common, len(x), size, m, reserve) == reuse_reference.cached_tokens(
        common, len(x), size, m, reserve
    )


def test_minimum_applies_to_available_whole_blocks():
    assert reuse.cached_tokens(19, 21, 8, 17) == 0
    assert reuse.cached_tokens(19, 21, 8, 16) == 16
    assert reuse.cached_tokens(19, 21, 8, 0, 6) == 8
    assert reuse.cached_tokens(19, 21, 8, 16, 6) == 0
    with pytest.raises(ValueError):
        reuse.cached_tokens(1, 1, 0)


def test_interleaved_threads_with_a_branch_and_return():
    # One id per message. The last call resumes the first branch of thread 0.
    inputs = [[0, 1], [0, 2], [0, 1, 3, 4], [0, 2, 5], [0, 1, 6], [0, 1, 3, 4, 7]]
    t = trajectory(inputs)
    prompts = [ids(seq) for seq in inputs]
    assert reuse.assign_threads(t, prompts) == [0, 1, 0, 1, 0, 0]
    records = reuse.records_from_ids(t, prompts, [None] * 6, tokenizer_id="tok", block_sizes=(2,))
    assert [r.lcp_prev for r in records] == [0, 1, 1, 1, 1, 2]
    assert [r.lcp_thread for r in records] == [0, 0, 2, 2, 2, 2]
    assert [r.lcp_best for r in records] == [0, 1, 2, 2, 2, 4]
    assert [r.best_idx for r in records] == [None, 10, 10, 11, 12, 12]
    assert records[-1].blocks[2].base is records[2].blocks[2]
    assert records[-1].blocks[2].keep == 2


def test_append_to_short_previous_prompt_can_match_an_older_call_more():
    inputs = [[0, 1, 2, 3, 4], [0, 1], [0, 1, 2, 3]]
    t = trajectory(inputs)
    prompts = [ids(seq) for seq in inputs]
    rs = reuse.records_from_ids(t, prompts, [None] * 3, tokenizer_id="tok")
    assert [r.thread for r in rs] == [0, 1, 0]
    assert (rs[2].lcp_prev, rs[2].lcp_thread, rs[2].lcp_best, rs[2].best_idx) == (2, 4, 4, 10)


@given(st.lists(st.tuples(symbols, symbols, st.one_of(st.none(), symbols)), max_size=9))
def test_records_match_exhaustive_search_even_when_messages_and_tokens_differ(rows):
    t = trajectory([m for m, _, _ in rows])
    prompts = [ids(x) for _, x, _ in rows]
    outputs = [None if y is None else ids(y) for _, _, y in rows]
    for mode in (False, True):
        actual = reuse.records_from_ids(t, prompts, outputs, tokenizer_id="tok", cache_output=mode)
        expected = reuse_reference.records(t, prompts, outputs, cache_output=mode)
        assert [r.metrics() for r in actual] == expected


def test_generated_output_excludes_role_prompt_and_following_separator():
    t = trajectory([[0, 1], [0, 1, 2, 3]])
    t.msgs[2] = Message.make("assistant", "Hello")
    t.calls[0].output = 2
    store = TokenStore("qwen3")
    renderer = ChatMLGeneric()
    output = store.call_ids([Chunk(text="Hello"), special(IM_END)])
    a, b = reuse.call_records(t, renderer, store)
    assert a.out_tokens == len(output) and b.out_tokens is None
    assert b.lcp_best == a.n_tokens
    assert set(b.blocks) == {1, 16, 64, 128, 256}
    _, after = reuse.call_records(t, renderer, store, cache_output=True)
    assert after.lcp_best == a.n_tokens + len(output)
    assert after.n_tokens == b.n_tokens
