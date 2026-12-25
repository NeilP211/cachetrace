"""MlxLmTrieModel: hand-worked rules (CI) and a differential test against mlx-lm's own
LRUPromptCache driven by the oracle procedure (local, needs the engine extra)."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cachetrace.engines.mlx_oracle import MlxLmTrieModel, TrieConfig, oracle_call

P0 = tuple(range(10, 20))  # 10 prompt tokens
O0 = (1, 2)


def model(**kw):
    base = {"alloc_step": 4, "bytes_per_token": 8, "prefill_step": 3}
    base.update(kw)
    return MlxLmTrieModel(TrieConfig(**base))


def test_append_only_session_reuses_prompt_and_output():
    m = model()
    assert m.call("a", P0, O0)["cached"] == 0
    # The stored key P0 + O0 is a prefix of the next prompt.
    r = m.call("a", P0 + O0 + (5, 6, 7), (3,))
    assert r == {"cached": 12, "computed": 3, "nbytes": r["nbytes"]}
    # The new key extends the old one, so the old entry is dropped.
    assert len(m.lru) == 1


def test_retry_and_exact_prompt_keep_one_token_to_run():
    m = model()
    m.call("a", P0, O0)
    # P0 is a strict prefix of the stored key: trimmed to len(P0) - 1.
    assert m.call("a", P0, (4,))["cached"] == 9
    # A prompt equal to a stored key: the oracle reruns the last token.
    m2 = model()
    m2.call("a", P0, O0)
    assert m2.call("a", P0 + O0, (4,))["cached"] == 11


def test_one_token_stored_prefix_is_not_a_shorter_match():
    m = model()
    m.call("a", (7,), (8,))  # stored key (7, 8)
    # Walk reaches depth 2 along (7, 8): the stored key is a prefix of length 2.
    assert m.call("b", (7, 8, 9), (1,))["cached"] == 2


def test_fetch_does_not_refresh_and_count_eviction_takes_the_oldest_insert():
    m = model(max_size=2)
    a = tuple(range(100, 110))
    b = tuple(range(200, 210))
    m.call("a", a, (1,))
    m.call("b", b, (1,))
    # c hits a's entry (common prefix 6) and diverges, so a stays, then the oldest insert (a)
    # goes although it was just read.
    assert m.call("c", a[:6] + (9, 9), (1,))["cached"] == 6
    assert [k[1][:2] for k in m.lru] == [(200, 201), (100, 101)]
    # a's prompt now finds only c's key (common prefix 6).
    assert m.call("a", a, (2,))["cached"] == 6


def test_entry_bytes_follow_kvcache_allocation_and_byte_eviction():
    m = model(max_bytes=200)
    # 10-token prompt: chunks of 3, 3, 3 then 1, then 2 output tokens.
    # alloc: 4, then 8 (offset 6: +4 at a multiple of 4? offset 3 -> 6 > 4: offset 3 is not a
    # multiple of 4, so alloc = 3 + 4 = 7; offset 6 -> 9 > 7: alloc = 6 + 4 = 10; offset 9 -> 10
    # fits; output 10 -> 12 > 10: alloc = 10 + 4 = 14. 14 tokens x 8 bytes.
    assert m.call("a", P0, O0)["nbytes"] == 14 * 8
    assert m.n_bytes == 112
    r = m.call("b", tuple(range(50, 60)), O0)
    assert r["nbytes"] == 112
    # 224 > 200: the oldest entry goes.
    assert m.n_bytes == 112 and len(m.lru) == 1
    assert m.call("a", P0 + O0, (3,))["cached"] == 0


def test_negative_control_knobs_each_change_a_count():
    seq = [("a", P0, O0), ("a", P0 + O0 + (5,) * 9, (3,)), ("b", P0[:5] + (6,), (1,))]
    base = [model().call(*c)["cached"] for c in [seq[0]]]
    m = model()
    base = [m.call(*c)["cached"] for c in seq]
    assert base == [0, 12, 5]
    m = model(block_size=4)
    assert [m.call(*c)["cached"] for c in seq] == [0, 12, 4]
    m = model(cache_output=False)
    assert [m.call(*c)["cached"] for c in seq] == [0, 10, 5]
    m = model(scope="session")
    assert [m.call(*c)["cached"] for c in seq] == [0, 12, 0]
    m = model(min_prefill=0)
    m.call("a", P0, O0)
    assert m.call("a", P0, (4,))["cached"] == 10


# ---------------------------------------------------------------- against mlx-lm itself

calls_st = st.lists(
    st.tuples(
        st.sampled_from(["s0", "s1", "s2"]),
        st.integers(0, 4),  # base call to branch from (index into earlier calls)
        st.integers(0, 40),  # cut position in the base
        st.lists(st.integers(0, 2), min_size=0, max_size=12),  # new tail
        st.lists(st.integers(0, 2), min_size=1, max_size=3),  # output
    ),
    min_size=1,
    max_size=14,
)


@settings(max_examples=300, deadline=None)
@given(
    calls=calls_st,
    max_size=st.integers(1, 5),
    max_bytes=st.sampled_from([60, 120, 240, 1 << 40]),
    prefill_step=st.integers(1, 7),
)
def test_trie_model_equals_mlx_lm_lru_prompt_cache(calls, max_size, max_bytes, prefill_step):
    mx = pytest.importorskip("mlx.core")
    cache_mod = pytest.importorskip("mlx_lm.models.cache")

    class TinyKV(cache_mod.KVCache):
        step = 4

    def make_cache():
        return [TinyKV(), TinyKV()]

    def forward(ids, cache, logits):
        for c in cache:
            z = mx.zeros((1, 1, len(ids), 1), dtype=mx.float16)
            c.update_and_fetch(z, z)
        mx.eval([c.state for c in cache])

    lru = cache_mod.LRUPromptCache(max_size=max_size, max_bytes=max_bytes)
    m = MlxLmTrieModel(
        TrieConfig(
            max_size=max_size,
            max_bytes=max_bytes,
            prefill_step=prefill_step,
            alloc_step=4,
            bytes_per_token=8,  # 2 layers x (keys + values) x 2 bytes
        )
    )
    history: list[list[int]] = []
    for session, base, cut, tail, out in calls:
        src = history[base % len(history)] if history else []
        prompt = src[: min(cut, len(src))] + tail
        if not prompt:
            prompt = [0]
        history.append(prompt + out)
        got = oracle_call(
            lru,
            prompt,
            out,
            make_cache=make_cache,
            forward=forward,
            trim=cache_mod.trim_prompt_cache,
            prefill_step=prefill_step,
            model_key="m",
        )
        want = m.call(session, prompt, out)
        assert got["cached"] == want["cached"]
        assert got["computed"] == want["computed"]
        assert got["nbytes"] == want["nbytes"]
        assert got["lru_bytes"] == m.n_bytes
        assert got["lru_entries"] == len(m.lru)


def test_cache_off_runs_the_whole_prompt_every_time():
    seen = []

    class KV:
        nbytes = 0

    r = [
        oracle_call(
            None,
            [1, 2, 3, 4, 5],
            [6, 7],
            make_cache=lambda: [KV()],
            forward=lambda ids, cache, logits: seen.append((ids, logits)),
            trim=None,
            prefill_step=3,
        )
        for _ in range(2)
    ]
    one = [([1, 2, 3], False), ([4], False), ([5], True), ([6, 7], False)]
    assert seen == one + one
    assert [(x["cached"], x["computed"], x["lru_entries"]) for x in r] == [(0, 5, 0)] * 2
    assert all(x["fetch_s"] >= 0 and x["ttft_s"] >= 0 for x in r)
