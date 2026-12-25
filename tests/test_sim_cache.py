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
        "output_tail": st.sampled_from([0, 0, 1, 2]),
        "pool_blocks": st.one_of(st.none(), st.none(), st.integers(1, 20)),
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
        [len(r.tokens) for r in reqs],
    )


@settings(max_examples=500, deadline=None)
@given(fleets(), profiles(block_size=st.just(2)))
def test_chain_hash_keys_give_the_same_outcomes(reqs, profile):
    assert cache.FastSim(hashed_trace(reqs, 2)).run(profile) == reference.simulate(reqs, profile)


def shared_trace(plain):
    """``plain`` with every key array replaced by a view of the longest key array it is a prefix
    of, as ``fleet.prepare_session`` shares the block ids of an append-only run."""
    keys = []
    for k in plain.keys:
        longest = max(
            (o for o in plain.keys if len(o) >= len(k) and np.array_equal(o[: len(k)], k)),
            key=len,
        )
        keys.append(longest[: len(k)])
    return cache.Trace(
        plain.block_size,
        plain.session,
        plain.idx,
        plain.t_arrive,
        plain.t_done,
        plain.n_prompt,
        keys,
        plain.n_tokens,
    )


@settings(max_examples=500, deadline=None)
@given(fleets(), profiles())
def test_keys_sharing_buffers_give_the_same_slots_and_outcomes(reqs, profile):
    plain = cache.Trace.from_requests(reqs, profile.block_size)
    shared = shared_trace(plain)
    for scope in ("global", "session"):
        a, b = cache.FastSim(plain).slots(scope), cache.FastSim(shared).slots(scope)
        assert a.n == b.n
        assert np.array_equal(a.parent, b.parent) and np.array_equal(a.depth, b.depth)
        assert all(np.array_equal(x, y) for x, y in zip(a.chains, b.chains, strict=True))
    assert cache.FastSim(shared).run(profile) == reference.simulate(reqs, profile)


def test_slot_chains_of_a_shared_run_are_views_of_one_buffer():
    run = np.array([5, 6, 7, 8, 9], dtype=np.uint64)
    other = np.array([5, 6, 1], dtype=np.uint64)
    keys = [run[:2], run[:4], run, other, run[:1]]
    trace = cache.Trace(
        1,
        ["a", "a", "a", "b", "c"],
        [0, 1, 2, 0, 0],
        [0, 2, 4, 1, 3],
        [1, 3, 5, 2, 4],
        [2, 4, 5, 3, 1],
        keys,
    )
    for scope, n in (("global", 6), ("session", 9)):
        slots = cache.FastSim(trace).slots(scope)
        assert slots.n == n
        assert np.shares_memory(slots.chains[0], slots.chains[2])
        assert np.shares_memory(slots.chains[1], slots.chains[2])
        assert not np.shares_memory(slots.chains[3], slots.chains[2])
        assert [len(c) for c in slots.chains] == [2, 4, 5, 3, 1]
    # Session "c" reads run's buffer but forms its own group, so session slots stay apart.
    assert not np.shares_memory(slots.chains[4], slots.chains[2])
    # Global slots are ranks of the distinct ids 1, 5, 6, 7, 8, 9.
    assert cache.FastSim(trace).slots("global").chains[4].tolist() == [1]
    assert cache.FastSim(trace).slots("global").chains[2].tolist() == [1, 2, 3, 4, 5]


def sorted_next_use(chains, limits, arrive_pos, n_slots):
    """The index as first built: every (slot, ARRIVE position) pair, sorted by slot then time."""
    parts = [c[:k] for c, k in zip(chains, limits, strict=True)]
    flat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    when = np.repeat(np.array(arrive_pos, dtype=np.int64), limits)
    order = np.lexsort((when, flat))
    counts = np.bincount(flat, minlength=n_slots)
    return when[order], np.concatenate(([0], np.cumsum(counts))).astype(np.int64)


@settings(max_examples=500, deadline=None)
@given(
    fleets(),
    st.sampled_from([1, 2]),
    st.sampled_from([0, 1, 3]),
    st.sampled_from(["global", "session"]),
)
def test_next_use_index_equals_the_sorted_construction(reqs, block_size, min_prefill, scope):
    sim = cache.FastSim(shared_trace(cache.Trace.from_requests(reqs, block_size)))
    refs = sim.references(scope, min_prefill)
    slots = sim.slots(scope)
    limits = [max(m - min_prefill, 0) // block_size for m in sim.trace.n_prompt]
    positions, start = sorted_next_use(slots.chains, limits, sim.arrive_pos, slots.n)
    assert np.array_equal(refs.start, start)
    assert np.array_equal(refs.positions, positions)
    for slot in range(slots.n):
        for position in range(-1, len(sim.events) + 1):
            j = np.searchsorted(positions[start[slot] : start[slot + 1]], position, side="right")
            hi = start[slot + 1] - start[slot]
            want = int(positions[start[slot] + j]) if j < hi else float("inf")
            assert refs.next_after(slot, position) == want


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


def test_an_output_tail_needs_token_counts():
    """Block ids alone do not say how many tokens follow the last full block."""
    trace = cache.Trace(2, ["s"], [0], [0.0], [1.0], [2], [np.array([5, 6])])
    cache.FastSim(trace).run(EngineProfile("t", block_size=2))
    with pytest.raises(ValueError, match="n_tokens"):
        cache.FastSim(trace).run(EngineProfile("t", block_size=2, output_tail=1))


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


def finished_run(reqs, profile):
    """The finished ``_Run`` of ``profile`` over ``reqs``, so its heaps can be inspected."""
    sim = cache.FastSim(cache.Trace.from_requests(reqs, profile.block_size))
    refs = (
        sim.references(profile.scope, profile.min_prefill)
        if profile.policy == "clairvoyant"
        else None
    )
    run = cache._Run(sim, profile, refs)
    return run, run.run()


def test_clairvoyant_without_ttl_keeps_no_lru_heap():
    """The lru heap is read only by the lru victim and by TTL expiry, so a clairvoyant run
    without a TTL must not fill it: every eviction pushed one entry that was never popped,
    which held about 0.6 GB per run on a 200-session main fleet."""
    profile = EngineProfile(
        "t",
        block_size=1,
        capacity_blocks=5,
        policy="clairvoyant",
        min_prefill=0,
        cache_output=False,
        publish="done",
    )
    reqs = [req(f"s{i}", 0, 2 * i, 2 * i + 1, chr(97 + i % 3) + "xyz" * 3) for i in range(30)]
    run, out = finished_run(reqs, profile)
    assert sum(o.evicted for o in out) > 100
    assert run.lru == []
    assert out == reference.simulate(reqs, profile)
    lru_run, lru_out = finished_run(reqs, replace(profile, policy="lru"))
    assert lru_run.lru and lru_out == reference.simulate(reqs, replace(profile, policy="lru"))


@settings(max_examples=500, deadline=None)
@given(fleets(), profiles(policy=st.just("clairvoyant")))
def test_lru_heap_is_filled_only_when_a_rule_reads_it(reqs, profile):
    run, out = finished_run(reqs, profile)
    if profile.ttl_s is None:
        assert run.lru == []
    assert out == reference.simulate(reqs, profile)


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


def test_a_pool_eviction_sees_the_next_use_refreshed_by_the_same_arrival():
    """Clairvoyant with a pool: an arrival whose hit is below the minimum pins nothing, but moves
    the next use of the leaf it referenced. The eviction that makes room for the same arrival
    must rank the leaf by the new next use (found by the differential test)."""
    profile = EngineProfile(
        "t",
        block_size=1,
        policy="clairvoyant",
        min_prefill=0,
        min_cacheable_tokens=5,
        cache_output=False,
        pool_blocks=12,
        scope="session",
    )
    reqs = [
        Request("s0", 0, 0.0, 0.5, 2, (0,) * 2),
        Request("s1", 1, 0.0, 0.5, 5, (0,) * 5),
        Request("s0", 2, 0.5, 1.0, 6, (0,) * 6),
        Request("s1", 3, 0.5, 1.0, 6, (0,) * 6),
        Request("s0", 4, 0.5, 1.0, 1, (0,)),
    ]
    want = reference.simulate(reqs, profile)
    assert [o.cached_tokens for o in want] == [0, 0, 0, 5, 0]
    assert cache.simulate(reqs, profile) == want
