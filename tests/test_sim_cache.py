"""Oracle 4: the fast simulator equals the reference on generated fleets, field for field.

The number of generated examples comes from CACHETRACE_DIFF_EXAMPLES (2,000 by default;
``make test-long`` runs 50,000).
"""

import os
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cachetrace.reuse import BlockSeq
from cachetrace.sim import cache, reference
from cachetrace.sim.profile import IDEAL, SLIPSTREAM, VLLM_LIKE, EngineProfile, Request

EXAMPLES = int(os.environ.get("CACHETRACE_DIFF_EXAMPLES", "2000"))
SESSIONS = tuple(f"s{i}" for i in range(6))


@st.composite
def fleets(draw, max_requests=8, max_tokens=12):
    """Up to six sessions and eight calls over a 3-symbol alphabet, with branching and overlap."""
    reqs = []
    t_arrive = 0.0
    for i in range(draw(st.integers(1, max_requests))):
        tokens = tuple(draw(st.lists(st.integers(0, 2), min_size=1, max_size=max_tokens // 2)))
        if reqs and draw(st.integers(0, 3)):
            base = draw(st.sampled_from(reqs)).tokens
            cut = draw(st.sampled_from([0, 0, 0, 1, 2, max_tokens]))
            tokens = (base[: max(len(base) - cut, 0)] + tokens)[:max_tokens]
        n_prompt = max(len(tokens) - draw(st.sampled_from([0, 0, 1, 2, max_tokens])), 0)
        t_arrive += draw(st.sampled_from([0, 1, 2, 2, 3, 8])) / 2
        t_done = t_arrive + draw(st.sampled_from([1, 1, 2, 3, 12])) / 2
        session = draw(st.sampled_from(SESSIONS))
        idx = draw(st.integers(0, 2)) * 100 + i  # issue numbers need not be dense
        reqs.append(Request(session, idx, t_arrive, t_done, n_prompt, tokens))
    return reqs


def profiles(**overrides):
    fields = {
        "name": st.just("generated"),
        "block_size": st.sampled_from([1, 1, 2, 4]),
        "capacity_blocks": st.one_of(st.none(), st.integers(0, 12), st.integers(0, 40)),
        "capacity_counts": st.sampled_from(["all", "unreferenced"]),
        "policy": st.sampled_from(["lru", "clairvoyant"]),
        "ttl_s": st.one_of(st.none(), st.sampled_from([0.0, 0.5, 1.0, 2.0, 6.0, float("inf")])),
        "min_prefill": st.sampled_from([0, 1, 1, 3]),
        "min_cacheable_tokens": st.sampled_from([0, 0, 0, 2, 5]),
        "cache_output": st.booleans(),
        "publish": st.sampled_from(["done", "arrive"]),
        "scope": st.sampled_from(["global", "session"]),
    }
    return st.builds(EngineProfile, **{**fields, **overrides})


@settings(max_examples=EXAMPLES, deadline=None)
@given(fleets(), profiles())
def test_differential_fast_equals_reference(reqs, profile):
    assert cache.simulate(reqs, profile) == reference.simulate(reqs, profile)


@settings(max_examples=max(EXAMPLES // 4, 100), deadline=None)
@given(fleets(), st.lists(profiles(block_size=st.just(2)), min_size=2, max_size=5))
def test_one_trace_serves_many_profiles(reqs, many):
    """Prepared slots and references are cached per trace; reuse must not leak state."""
    trace = cache.Trace.from_requests(reqs, 2)
    sim = cache.FastSim(trace)
    for profile in many:
        assert sim.run(profile) == reference.simulate(reqs, profile)


def hashed_trace(reqs, block_size):
    """The same requests keyed by BLAKE2b chain hashes instead of interned prefixes."""
    keys = [
        BlockSeq.from_tokens(np.array(r.tokens, dtype=np.int32), "t", block_size).materialize()
        for r in reqs
    ]
    return cache.Trace(
        block_size,
        [r.session for r in reqs],
        [r.idx for r in reqs],
        [r.t_arrive for r in reqs],
        [r.t_done for r in reqs],
        [r.n_prompt for r in reqs],
        keys,
    )


@settings(max_examples=500, deadline=None)
@given(fleets(), profiles(block_size=st.just(2)))
def test_chain_hash_keys_give_the_same_outcomes(reqs, profile):
    assert cache.FastSim(hashed_trace(reqs, 2)).run(profile) == reference.simulate(reqs, profile)


def req(session, idx, t0, t1, prompt, out=""):
    return Request(session, idx, t0, t1, len(prompt), tuple(map(ord, prompt + out)))


@pytest.mark.parametrize("profile", [IDEAL, VLLM_LIKE, SLIPSTREAM])
def test_shipped_profiles_on_a_long_shared_prefix(profile):
    base = "ab" * 40
    reqs = [
        req("s1", 0, 0, 2, base + "x" * 7, "yy"),
        req("s2", 0, 1, 3, base + "z" * 9),
        req("s1", 1, 3, 4, base + "x" * 7 + "yy" + "w" * 20),
        req("s3", 0, 5, 6, base[:33]),
    ]
    assert cache.simulate(reqs, profile) == reference.simulate(reqs, profile)


def test_clairvoyant_sees_a_reference_whose_hit_was_below_the_minimum():
    """A zeroed hit pins nothing, so the referenced leaf stays evictable with a new next use.

    Worked by hand: A and B fill all 14 slots. C references aaaaaa (6 tokens, below the
    minimum of 7) and runs until 10. D's insert at 6 needs one victim: aaaaaa is next used by
    G at 8.5 and bbbbbbbb by F at 7, so aaaaaa goes and F keeps its 8-token hit. Ranking
    aaaaaa by its old next use (C's arrival) would evict bbbbbbbb and leave F with 7.
    """
    profile = EngineProfile(
        "t",
        block_size=1,
        capacity_blocks=14,
        policy="clairvoyant",
        min_prefill=0,
        min_cacheable_tokens=7,
        cache_output=False,
    )
    reqs = [
        req("A", 0, 0, 1, "aaaaaa"),
        req("B", 0, 2, 3, "bbbbbbbb"),
        req("C", 0, 4, 10, "aaaaaaz"),
        req("D", 0, 5, 6, "d"),
        req("F", 0, 7, 8, "bbbbbbbbq"),
        req("G", 0, 8.5, 9, "aaaaaaz"),
    ]
    want = reference.simulate(reqs, profile)
    assert [o.cached_tokens for o in want] == [0, 0, 0, 0, 8, 0]
    assert cache.simulate(reqs, profile) == want


def test_trace_rejects_inconsistent_keys():
    # Slot 7 claims two different parents: a collision or a malformed trace.
    trace = cache.Trace(1, ["a", "b"], [0, 0], [0.0, 1.0], [0.5, 1.5], [2, 2], [[1, 7], [2, 7]])
    with pytest.raises(ValueError, match="parent"):
        cache.FastSim(trace).run(replace(IDEAL, publish="done"))


def test_trace_rejects_a_block_size_mismatch():
    trace = cache.Trace.from_requests([req("a", 0, 0, 1, "abcd")], 2)
    with pytest.raises(ValueError, match="block size"):
        cache.FastSim(trace).run(IDEAL)


def test_trace_validates_times_and_ids():
    with pytest.raises(ValueError, match="after"):
        cache.Trace(1, ["a"], [0], [1.0], [1.0], [1], [[1]])
    with pytest.raises(ValueError, match="duplicate"):
        cache.Trace(1, ["a", "a"], [0, 0], [0.0, 1.0], [0.5, 1.5], [1, 1], [[1], [1]])
    with pytest.raises(ValueError, match="prompt"):
        cache.Trace(2, ["a"], [0], [0.0], [1.0], [4], [[1]])
