"""Hand-computed scenarios for the reference simulator, one or more per rule.

Tokens are written as letters, one letter per token. Every expected number below was worked out
on paper from the rules in ``sim/reference.py`` and not copied from a run.
"""

from dataclasses import replace

import pytest

from cachetrace.sim.profile import IDEAL, PROFILES, SLIPSTREAM, VLLM_LIKE, EngineProfile, Request
from cachetrace.sim.reference import simulate

# Token granular unless a test says otherwise; nothing recomputed; outputs not cached.
P1 = EngineProfile("t1", block_size=1, min_prefill=0, cache_output=False)
P2 = replace(P1, name="t2", block_size=2)


def req(session, idx, t0, t1, prompt, out=""):
    return Request(session, idx, t0, t1, len(prompt), tuple(map(ord, prompt + out)))


def col(outcomes, field="cached_tokens"):
    return [getattr(o, field) for o in outcomes]


def test_publish_done_hides_blocks_of_a_running_request_and_arrive_shows_them():
    reqs = [
        req("s1", 0, 0, 10, "aabbcc"),
        req("s2", 0, 1, 11, "aabbdd"),  # overlaps s1 and shares its first two blocks
        req("s3", 0, 12, 13, "aabbdd"),
    ]
    done = simulate(reqs, replace(P2, publish="done"))
    arrive = simulate(reqs, replace(P2, publish="arrive"))
    assert col(done) == [0, 0, 6]
    assert col(done, "prefill_tokens") == [6, 6, 0]
    assert col(arrive) == [0, 4, 6]
    assert col(arrive, "prefill_tokens") == [6, 2, 0]


def test_done_sorts_before_arrive_at_the_same_time():
    first = req("s1", 0, 0, 5, "aabb")
    assert col(simulate([first, req("s2", 0, 5, 6, "aabb")], P2)) == [0, 4]
    assert col(simulate([first, req("s2", 0, 4.999, 6, "aabb")], P2)) == [0, 0]


def test_outcomes_follow_the_input_order_not_the_event_order():
    reqs = [req("late", 7, 2, 3, "ab"), req("early", 3, 0, 1, "ab")]
    out = simulate(reqs, P1)
    assert [(o.session, o.idx) for o in out] == [("late", 7), ("early", 3)]
    assert col(out) == [2, 0]


def test_longest_prefix_over_every_earlier_request_wins():
    reqs = [req("s", 0, 0, 1, "abcd"), req("s", 1, 2, 3, "abxy"), req("s", 2, 4, 5, "abxz")]
    assert col(simulate(reqs, P1)) == [0, 2, 3]


def test_pinned_hit_chain_is_never_a_victim():
    profile = replace(P2, capacity_blocks=2)
    reqs = [
        req("s1", 0, 0, 1, "aabb"),  # fills the cache with aa, bb
        req("s2", 0, 2, 10, "aabb"),  # holds both blocks from 2 to 10
        req("s3", 0, 3, 4, "cc"),  # finishes while both are pinned: no victim
        req("s4", 0, 11, 12, "cc"),  # after the release bb is the only leaf and goes
        req("s5", 0, 13, 14, "aabb"),
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 4, 0, 0, 2]
    assert col(out, "overflow_blocks") == [0, 0, 1, 0, 0]
    assert col(out, "evicted") == [0, 0, 0, 1, 1]


def test_only_leaves_are_evicted_oldest_stamp_first():
    profile = replace(P1, capacity_blocks=4)
    reqs = [
        req("s", 0, 0, 1, "abc"),  # a, ab, abc stamped 1
        req("s", 1, 2, 3, "x"),  # x stamped 3
        req("s", 2, 4, 5, "yz"),  # needs two slots: abc goes, then ab; a and x stay
        req("s", 3, 6, 7, "abc"),  # finds a only; its two inserts push out x, then yz
        req("s", 4, 8, 9, "x"),  # x is gone; its insert pushes out y (stamp 5 < 7)
        req("s", 5, 10, 11, "y"),
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 0, 0, 1, 0, 0]
    assert col(out, "evicted") == [0, 0, 2, 2, 1, 1]
    assert col(out, "overflow_blocks") == [0] * 6


def test_equal_stamps_evict_the_deeper_leaf_first():
    profile = replace(P1, capacity_blocks=3)
    reqs = [
        req("s1", 0, 0, 1, "x"),  # x stamped 1, released first
        req("s2", 0, 0, 1, "ab"),  # a, ab stamped 1 as well, released second
        req("s3", 0, 2, 3, "y"),  # one victim: ab (depth 2) before x (depth 1)
        req("s4", 0, 4, 5, "ab"),
        req("s5", 0, 4, 5, "x"),
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 0, 0, 1, 1]
    assert col(out, "evicted")[:3] == [0, 0, 1]


def test_equal_stamp_and_depth_evict_the_earlier_release_first():
    profile = replace(P1, capacity_blocks=2)
    reqs = [
        req("s1", 0, 0, 1, "a"),  # both released at time 1; s1 sorts before s2
        req("s2", 0, 0, 1, "x"),
        req("s3", 0, 2, 3, "y"),
        req("s4", 0, 4, 5, "a"),
        req("s5", 0, 4, 5, "x"),
    ]
    assert col(simulate(reqs, profile)) == [0, 0, 0, 0, 1]


def test_stamp_is_the_release_time_not_the_hit_time():
    profile = replace(P1, capacity_blocks=2)
    reqs = [
        req("s", 0, 0, 1, "a"),
        req("s", 1, 2, 3, "b"),
        req("s1", 0, 4, 9, "a"),  # hits a first (time 4) but releases it last (time 9)
        req("s2", 0, 5, 6, "b"),  # hits b at 5, releases it at 6
        req("s", 2, 10, 11, "c"),  # victim by release time is b; by hit time it would be a
        req("s", 3, 12, 13, "a"),
        req("s3", 0, 12.5, 13.5, "b"),
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 0, 1, 1, 0, 1, 0]
    assert col(out, "evicted") == [0, 0, 0, 0, 1, 0, 1]


def test_ttl_counts_idle_time_from_the_release_and_spares_pinned_blocks():
    profile = replace(P1, ttl_s=10.0)
    reqs = [
        req("s", 0, 0, 1, "ab"),  # stamped 1
        req("s", 1, 11, 12, "ab"),  # idle exactly 10: still there; restamped 12
        req("s", 2, 22.5, 23, "ab"),  # idle 10.5: both blocks expire
        req("s", 3, 30, 31, "ab"),  # stamped 23, idle 7
        req("s1", 0, 32, 60, "ab"),  # holds both blocks from 32 to 60
        req("s2", 0, 50, 51, "ab"),  # stamp 31 is 19 old, but the blocks are pinned
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 2, 0, 2, 2, 2]
    assert col(out, "expired") == [0, 0, 2, 0, 0, 0]


def test_release_restamps_the_whole_chain_not_only_its_last_block():
    profile = replace(P1, ttl_s=3.0)
    reqs = [
        req("s", 0, 0, 1, "ab"),  # a, ab stamped 1
        req("s", 1, 2, 3, "ab"),  # both restamped 3
        req("s", 2, 5, 6, "a"),  # a is 2 old (4 if only ab had been restamped); a restamped 6
        req("s", 3, 6.5, 7, "ab"),  # ab is 3.5 old and expires; a stays
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 2, 1, 1]
    assert col(out, "expired") == [0, 0, 0, 1]


def test_ttl_expires_the_unpinned_tail_below_a_pinned_prefix():
    profile = replace(P1, ttl_s=10.0)
    reqs = [
        req("s", 0, 0, 1, "abc"),  # a, ab, abc stamped 1
        req("s1", 0, 5, 40, "ab"),  # pins a and ab
        req("s2", 0, 20, 21, "abc"),  # abc is 19 old and unpinned: expired
    ]
    out = simulate(reqs, profile)
    assert col(out) == [0, 2, 2]
    assert col(out, "expired") == [0, 0, 1]


def test_capacity_counts_all_makes_pinned_blocks_use_the_capacity():
    reqs = [
        req("s", 0, 0, 1, "ab"),
        req("s1", 0, 2, 10, "ab"),  # pins a, ab from 2 to 10
        req("s2", 0, 3, 4, "cd"),  # cache full of pinned blocks: both inserts dropped
        req("s2", 1, 5, 6, "cd"),
        req("s", 1, 11, 12, "cd"),  # evicts ab, then a
        req("s", 2, 13, 14, "ab"),  # evicts cd, then c
    ]
    out = simulate(reqs, replace(P1, capacity_blocks=2, capacity_counts="all"))
    assert col(out) == [0, 2, 0, 0, 0, 0]
    assert col(out, "overflow_blocks") == [0, 0, 2, 2, 0, 0]
    assert col(out, "evicted") == [0, 0, 0, 0, 2, 2]


def test_capacity_counts_unreferenced_bounds_only_unpinned_blocks_at_done():
    reqs = [
        req("s", 0, 0, 1, "ab"),
        req("s1", 0, 2, 10, "ab"),  # pins a, ab; its release at 10 leaves 4 unpinned blocks
        req("s2", 0, 3, 4, "cd"),  # pinned blocks do not count: c, cd fit
        req("s2", 1, 5, 6, "cd"),  # hits them; they are restamped 6
        req("s", 1, 11, 12, "cd"),  # the release at 10 evicted cd, then c (stamp 6 < 10)
        req("s", 2, 13, 14, "ab"),  # the release at 12 evicted ab, then a (stamp 10 < 12)
    ]
    out = simulate(reqs, replace(P1, capacity_blocks=2, capacity_counts="unreferenced"))
    assert col(out) == [0, 2, 0, 2, 0, 0]
    assert col(out, "overflow_blocks") == [0] * 6
    assert col(out, "evicted") == [0, 2, 0, 0, 2, 2]


def test_live_blocks_are_shared_at_capacity_zero_only_when_unreferenced_and_arrive():
    reqs = [
        req("s1", 0, 0, 10, "ab"),
        req("s2", 0, 5, 6, "ab"),  # overlaps s1
        req("s3", 0, 11, 12, "ab"),
    ]
    live = replace(P1, capacity_blocks=0, capacity_counts="unreferenced", publish="arrive")
    out = simulate(reqs, live)
    assert col(out) == [0, 2, 0]
    assert col(out, "evicted") == [2, 0, 2]
    assert col(out, "overflow_blocks") == [0, 0, 0]
    out = simulate(reqs, replace(live, capacity_counts="all"))
    assert col(out) == [0, 0, 0]
    assert col(out, "overflow_blocks") == [2, 2, 2]
    out = simulate(reqs, replace(live, publish="done"))
    assert col(out) == [0, 0, 0]
    assert col(out, "evicted") == [2, 2, 2]


@pytest.mark.parametrize(
    "min_prefill, cached",
    [(0, [0, 6, 6]), (1, [0, 4, 6]), (3, [0, 2, 4]), (7, [0, 0, 0])],
)
def test_min_prefill_caps_the_hit_at_whole_blocks(min_prefill, cached):
    reqs = [
        req("s", 0, 0, 1, "aabbcc"),
        req("s", 1, 2, 3, "aabbcc"),
        req("s", 2, 4, 5, "aabbccd"),
    ]
    out = simulate(reqs, replace(P2, min_prefill=min_prefill))
    assert col(out) == cached
    assert col(out, "prefill_tokens") == [n - c for n, c in zip([6, 6, 7], cached, strict=True)]


@pytest.mark.parametrize("minimum, cached", [(4, [0, 4, 6, 6]), (5, [0, 0, 6, 6])])
def test_min_cacheable_tokens_zeroes_a_short_hit_but_not_the_insert(minimum, cached):
    reqs = [
        req("s", 0, 0, 1, "aabbcc"),
        req("s", 1, 2, 3, "aabbxx"),  # a 4-token hit
        req("s", 2, 4, 5, "aabbcc"),
        req("s", 3, 6, 7, "aabbxx"),  # xx was stored by call 1 even when its hit was zeroed
    ]
    assert col(simulate(reqs, replace(P2, min_cacheable_tokens=minimum))) == cached


def test_session_scope_shares_nothing_across_sessions():
    reqs = [req("s1", 0, 0, 1, "ab"), req("s2", 0, 2, 3, "ab"), req("s1", 1, 4, 5, "ab")]
    assert col(simulate(reqs, replace(P1, scope="global"))) == [0, 2, 2]
    assert col(simulate(reqs, replace(P1, scope="session"))) == [0, 0, 2]


def test_cache_output_stores_the_blocks_completed_by_generated_tokens():
    reqs = [
        req("s", 0, 0, 1, "aab", out="bc"),  # prompt fills aa; the output completes bb
        req("s", 1, 2, 3, "aabbcd"),
    ]
    assert col(simulate(reqs, replace(P2, cache_output=True))) == [0, 4]
    assert col(simulate(reqs, replace(P2, cache_output=False))) == [0, 2]


def test_output_tail_leaves_the_last_output_tokens_out_of_the_cache():
    """An engine that samples its last token and never runs it stores no block that needs it."""
    reqs = [
        req("s", 0, 0, 1, "aab", out="bc"),  # tail 1: tokens run are aabb; tail 2: aab
        req("s", 1, 2, 3, "aabbcd"),
        req("t", 0, 4, 5, "xx"),  # no output: the tail never reaches into the prompt
        req("t", 1, 6, 7, "xxy"),
        req("u", 0, 8, 9, "zz", out="w"),  # shorter output than the tail
        req("u", 1, 10, 11, "zzww"),
    ]
    base = replace(P2, cache_output=True)
    assert col(simulate(reqs, base)) == [0, 4, 0, 2, 0, 2]
    assert col(simulate(reqs, replace(base, output_tail=1))) == [0, 4, 0, 2, 0, 2]
    assert col(simulate(reqs, replace(base, output_tail=2))) == [0, 2, 0, 2, 0, 2]
    with pytest.raises(ValueError, match="output_tail"):
        replace(base, output_tail=-1)


def test_slipstream_profile_does_not_cache_a_block_completed_by_the_last_output_token():
    prompt = tuple(range(24))
    out = tuple(range(100, 108))  # 24 + 8 = 32 tokens: the second block needs the last one
    later = prompt + out + (7,)
    reqs = [Request("a", 0, 0, 1, 24, prompt + out), Request("a", 1, 2, 3, 33, later)]
    assert SLIPSTREAM.output_tail == 1
    assert col(simulate(reqs, SLIPSTREAM)) == [0, 16]
    assert col(simulate(reqs, replace(SLIPSTREAM, output_tail=0))) == [0, 32]


def test_a_pool_makes_room_for_a_running_call_at_its_arrival():
    """Pool of 6 two-token blocks. A running call holds a block for every started piece of the
    tokens it runs, the partial one included, and cached blocks give way before it runs."""
    pool = replace(P2, cache_output=True, pool_blocks=6, capacity_counts="unreferenced")
    reqs = [
        req("a", 0, 0, 1, "aabbcc"),  # caches 3 blocks
        req("b", 0, 2, 3, "ddeef"),  # needs 3 (one partial): 3 cached + 3 = 6, no eviction
        req("a", 1, 4, 5, "aabbccg"),  # hits 3; 5 cached + 1 new = 6
        req("c", 0, 6, 7, "hhiij"),  # 5 cached + 3 new: evicts ee, then dd (the oldest)
        req("b", 1, 8, 9, "ddeef"),  # both gone; 5 cached + 3 new: evicts cc, then bb
        req("a", 2, 10, 11, "aabbccg"),  # aa is left: 5 cached + 3 new evicts ii, then hh
    ]
    out = simulate(reqs, pool)
    assert col(out) == [0, 0, 6, 0, 0, 2]
    assert col(out, "evicted") == [0, 0, 0, 2, 2, 2]
    free = simulate(reqs, replace(pool, pool_blocks=None))
    assert col(free) == [0, 0, 6, 0, 4, 6]
    with pytest.raises(ValueError, match="pool_blocks"):
        replace(pool, pool_blocks=0)


def test_a_pool_counts_the_private_blocks_of_every_running_call():
    pool = replace(P2, cache_output=True, pool_blocks=5, capacity_counts="unreferenced")
    reqs = [
        req("a", 0, 0, 1, "aabb"),  # caches 2 blocks
        req("b", 0, 2, 9, "ccd"),  # runs from 2 to 9 with 2 private blocks: 4 of 5 in use
        req("c", 0, 3, 4, "eef"),  # 2 more: evicts bb
        req("a", 1, 5, 6, "aabbg"),  # hits aa only
    ]
    out = simulate(reqs, pool)
    assert col(out) == [0, 0, 0, 2]
    assert col(out, "evicted")[:3] == [0, 0, 1]


def test_output_blocks_appear_at_done_even_when_publish_is_arrive():
    profile = replace(P2, cache_output=True, publish="arrive")
    reqs = [
        req("s1", 0, 0, 10, "aab", out="bc"),
        req("s2", 0, 5, 6, "aabb"),  # s1 is still running: only its prompt block aa is visible
    ]
    assert col(simulate(reqs, profile)) == [0, 2]


def test_overflow_drops_the_rest_of_the_insertion():
    reqs = [req("s", 0, 0, 1, "abc"), req("s", 1, 2, 3, "abc")]
    out = simulate(reqs, replace(P1, capacity_blocks=2))
    # a and ab fit; abc finds the cache full of the request's own chain.
    assert col(out) == [0, 2]
    assert col(out, "overflow_blocks") == [1, 1]
    assert col(out, "evicted") == [0, 0]
    out = simulate(reqs, replace(P1, capacity_blocks=0))
    assert col(out) == [0, 0]
    assert col(out, "overflow_blocks") == [3, 3]


def test_prompt_blocks_dropped_at_arrive_are_not_retried_and_strand_the_output_blocks():
    profile = replace(P1, capacity_blocks=1, publish="arrive", cache_output=True)
    out = simulate([req("s", 0, 0, 1, "ab", out="c"), req("s", 1, 2, 3, "ab")], profile)
    # Arrival: a fits, ab does not (1 dropped). Done: abc has no parent (1 more dropped).
    assert col(out, "overflow_blocks") == [2, 1]
    assert col(out) == [0, 1]


def test_clairvoyant_evicts_the_leaf_referenced_farthest_ahead():
    reqs = [
        req("s", 0, 0, 1, "a"),
        req("s", 1, 2, 3, "b"),
        req("s", 2, 4, 5, "c"),  # lru evicts a (oldest); clairvoyant evicts b (used later)
        req("s", 3, 6, 7, "a"),
        req("s", 4, 8, 9, "b"),
    ]
    assert col(simulate(reqs, replace(P1, capacity_blocks=2, policy="lru"))) == [0, 0, 0, 0, 0]
    out = simulate(reqs, replace(P1, capacity_blocks=2, policy="clairvoyant"))
    assert col(out) == [0, 0, 0, 1, 0]


def test_clairvoyant_reference_needs_the_block_inside_the_hit_limit():
    profile = replace(P1, capacity_blocks=2, min_prefill=1)
    reqs = [
        req("s", 0, 0, 1, "b"),
        req("s", 1, 2, 3, "a"),
        req("s", 2, 4, 5, "c"),  # victim: a, which no later request can hit
        req("s", 3, 6, 7, "a"),  # one token, one recomputed: its hit limit is 0 blocks
        req("s", 4, 8, 9, "bz"),  # can hit b
    ]
    assert col(simulate(reqs, replace(profile, policy="clairvoyant"))) == [0, 0, 0, 0, 1]
    assert col(simulate(reqs, replace(profile, policy="lru"))) == [0, 0, 0, 0, 0]


def test_clairvoyant_reference_stays_inside_the_session_scope():
    profile = replace(P1, capacity_blocks=2, scope="session", policy="clairvoyant")
    reqs = [
        req("s1", 0, 0, 1, "a"),
        req("s2", 0, 2, 3, "b"),
        req("s3", 0, 4, 5, "c"),  # victim: the a of s1, which s2 asking for "a" cannot use
        req("s2", 1, 6, 7, "a"),
        req("s2", 2, 8, 9, "b"),
    ]
    assert col(simulate(reqs, profile)) == [0, 0, 0, 0, 1]


def test_slipstream_rules():
    """The semantics the slipstream profile mirrors (cross-project interface).

    - cached tokens are whole blocks, at most (n - 1) // B blocks (lookup limit, min_prefill=1);
    - a block is shared once the call that filled it has finished, so overlapping calls that
      bring the same new prefix both compute it (publish="done");
    - blocks held by a running call are never evicted and the capacity bounds only the
      unreferenced ones (capacity_counts="unreferenced");
    - a finishing call releases its blocks tail first, so the deepest goes first.
    """
    assert (SLIPSTREAM.block_size, SLIPSTREAM.min_prefill) == (16, 1)
    assert (SLIPSTREAM.publish, SLIPSTREAM.capacity_counts) == ("done", "unreferenced")
    assert SLIPSTREAM.policy == "lru" and SLIPSTREAM.cache_output and SLIPSTREAM.ttl_s is None

    def toks(n, first=0):
        return tuple(range(first, first + n))

    # Lookup limit: an identical 32-token prompt reuses one block, not two.
    reqs = [
        Request("a", 0, 0, 1, 32, toks(32)),
        Request("a", 1, 2, 3, 32, toks(32)),
        Request("a", 2, 4, 5, 33, toks(33)),
        Request("a", 3, 6, 7, 47, toks(47)),
    ]
    out = simulate(reqs, SLIPSTREAM)
    assert col(out) == [0, 16, 32, 32]
    assert col(out, "prefill_tokens") == [32, 16, 1, 15]
    assert all(
        o.cached_tokens <= (r.n_prompt - 1) // 16 * 16 for o, r in zip(out, reqs, strict=True)
    )

    # Overlapping calls with the same new 48-token prefix both compute all of it.
    reqs = [
        Request("b", 0, 10, 20, 48, toks(48, 1000)),
        Request("c", 0, 11, 21, 48, toks(48, 1000)),
        Request("d", 0, 22, 23, 48, toks(48, 1000)),
    ]
    assert col(simulate(reqs, SLIPSTREAM)) == [0, 0, 32]

    # One unreferenced slot: the release drops the tail block and keeps the first.
    small = replace(SLIPSTREAM, capacity_blocks=1)
    reqs = [Request("e", 0, 0, 1, 32, toks(32)), Request("e", 1, 2, 3, 33, toks(33))]
    out = simulate(reqs, small)
    assert col(out) == [0, 16]
    assert col(out, "evicted") == [1, 1]

    # Two unreferenced slots. Blocks held by a running call do not count and are not evicted.
    two = replace(SLIPSTREAM, capacity_blocks=2)
    reqs = [
        Request("f", 0, 0, 1, 32, toks(32)),  # stores X1, X2
        Request("g", 0, 2, 10, 33, toks(33)),  # holds X1, X2 from 2 to 10
        Request("h", 0, 3, 4, 32, toks(32, 500)),  # stores Y1, Y2 next to the two live blocks
        Request("i", 0, 5, 6, 33, toks(33, 500)),  # all four blocks are there
        Request("j", 0, 11, 12, 33, toks(33, 500)),  # the release at 10 evicted Y2, then Y1
    ]
    out = simulate(reqs, two)
    assert col(out) == [0, 32, 0, 32, 0]
    assert col(out, "evicted") == [0, 2, 0, 0, 2]
    assert col(out, "overflow_blocks") == [0] * 5


def test_shipped_profiles():
    assert PROFILES == {"ideal": IDEAL, "vllm_like": VLLM_LIKE, "slipstream": SLIPSTREAM}
    assert (IDEAL.block_size, IDEAL.capacity_blocks, IDEAL.ttl_s) == (1, None, None)
    assert (IDEAL.min_prefill, IDEAL.publish) == (0, "arrive")
    assert (VLLM_LIKE.block_size, VLLM_LIKE.policy, VLLM_LIKE.min_prefill) == (16, "lru", 1)
    assert VLLM_LIKE.capacity_counts == "all"


@pytest.mark.parametrize(
    "bad",
    [
        {"block_size": 0},
        {"capacity_blocks": -1},
        {"ttl_s": -1.0},
        {"ttl_s": float("nan")},
        {"min_prefill": -1},
        {"min_cacheable_tokens": -1},
        {"policy": "fifo"},
        {"publish": "never"},
        {"scope": "user"},
        {"capacity_counts": "some"},
    ],
)
def test_profile_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        replace(P1, **bad)


def test_requests_are_validated():
    with pytest.raises(ValueError):
        Request("s", 0, 1.0, 1.0, 1, (1,))  # zero duration
    with pytest.raises(ValueError):
        Request("s", 0, 0.0, 1.0, 2, (1,))  # prompt longer than the tokens
    with pytest.raises(ValueError):
        Request("s", 0, 0.0, float("inf"), 1, (1,))
    with pytest.raises(ValueError):
        simulate([req("s", 0, 0, 1, "a"), req("s", 0, 2, 3, "b")], P1)  # duplicate call id
