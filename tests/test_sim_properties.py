"""Oracle 5: properties of the reference simulator on generated fleets."""

from dataclasses import replace

from hypothesis import assume, given, settings
from hypothesis import strategies as st
from sim_optimum import optimum

from cachetrace.sim.profile import EngineProfile, Request
from cachetrace.sim.reference import ARRIVE, Simulation, simulate

SESSIONS = ("s0", "s1", "s2")


@st.composite
def fleets(draw, max_requests=8, max_tokens=12, continue_odds=3):
    """Up to three sessions over a 3-symbol alphabet, with branching, overlap and tied times.

    The shape is chosen so that hits, evictions and expiry are common: most requests continue
    an earlier one (``continue_odds`` to 1), most of a request is prompt, and arrivals move
    forward in small steps so that some requests overlap and others follow a finished one.
    """
    reqs = []
    t_arrive = 0.0
    for i in range(draw(st.integers(2, max_requests))):
        tokens = tuple(draw(st.lists(st.integers(0, 2), min_size=1, max_size=max_tokens // 2)))
        if reqs and draw(st.integers(0, continue_odds)):
            base = draw(st.sampled_from(reqs)).tokens
            cut = draw(st.sampled_from([0, 0, 0, 1, 2, max_tokens]))
            tokens = (base[: max(len(base) - cut, 0)] + tokens)[:max_tokens]
        n_prompt = max(len(tokens) - draw(st.sampled_from([0, 0, 1, 2, max_tokens])), 0)
        t_arrive += draw(st.sampled_from([0, 1, 2, 2, 3, 8])) / 2
        t_done = t_arrive + draw(st.sampled_from([1, 1, 2, 3, 12])) / 2
        session = draw(st.sampled_from(SESSIONS))
        reqs.append(Request(session, i, t_arrive, t_done, n_prompt, tokens))
    return reqs


def profiles(**overrides):
    """Random engine profiles. Keyword arguments replace the strategy of a field."""
    fields = {
        "name": st.just("generated"),
        "block_size": st.sampled_from([1, 1, 2, 4]),
        "capacity_blocks": st.one_of(st.none(), st.integers(0, 12)),
        "capacity_counts": st.sampled_from(["all", "unreferenced"]),
        "policy": st.sampled_from(["lru", "clairvoyant"]),
        "ttl_s": st.one_of(st.none(), st.sampled_from([0.0, 0.5, 2.0, 6.0, float("inf")])),
        "min_prefill": st.sampled_from([0, 1, 1, 3]),
        "min_cacheable_tokens": st.sampled_from([0, 0, 0, 2, 5]),
        "cache_output": st.booleans(),
        "output_tail": st.sampled_from([0, 0, 1, 2]),
        "pool_blocks": st.one_of(st.none(), st.none(), st.integers(1, 20)),
        "publish": st.sampled_from(["done", "arrive"]),
        "scope": st.sampled_from(["global", "session"]),
    }
    return st.builds(EngineProfile, **{**fields, **overrides})


class Checked(Simulation):
    """Assert the state invariants after every event."""

    def after_event(self):
        p = self.profile
        rows = self.snapshot()
        state = {(scope, prefix): (stamp, pins) for scope, prefix, stamp, pins in rows}
        assert len(state) == len(rows), "a block is stored twice"
        for (scope, prefix), (stamp, pins) in state.items():
            assert prefix and len(prefix) % p.block_size == 0
            assert pins >= 0
            if len(prefix) > p.block_size:
                # Prefix-closed: the parent block is present (KeyError otherwise).
                parent_stamp, parent_pins = state[scope, prefix[: -p.block_size]]
                assert parent_pins >= pins, "a pinned block has a less pinned parent"
                if not parent_pins:
                    assert parent_stamp >= stamp, "an unpinned block is older than its child"
        assert sum(pins for _, pins in state.values()) == sum(map(len, self.held.values()))
        if p.capacity_blocks is not None:
            if p.capacity_counts == "all":
                assert len(rows) <= p.capacity_blocks
            else:
                assert sum(1 for _, pins in state.values() if not pins) <= p.capacity_blocks
        if p.pool_blocks is not None and self.events[self.position][1] == ARRIVE:
            if len(rows) + sum(self.private.values()) > p.pool_blocks:
                assert all(pins for _, pins in state.values()), "room was left in the pool"
        if self.position == len(self.events) - 1:
            assert not self.private
            assert not self.held and not any(pins for _, pins in state.values())


def total(outcomes):
    return sum(o.cached_tokens for o in outcomes)


def table(outcomes):
    return {(o.session, o.idx): o for o in outcomes}


@settings(max_examples=1500, deadline=None)
@given(fleets(), profiles())
def test_accounting_holds_and_the_cache_stays_prefix_closed(reqs, profile):
    out = Checked(reqs, profile).run()
    assert [(o.session, o.idx) for o in out] == [(r.session, r.idx) for r in reqs]
    for r, o in zip(reqs, out, strict=True):
        assert o.cached_tokens + o.prefill_tokens == r.n_prompt
        assert o.cached_tokens % profile.block_size == 0
        assert 0 <= o.cached_tokens <= max(r.n_prompt - profile.min_prefill, 0)
        assert o.cached_tokens == 0 or o.cached_tokens >= profile.min_cacheable_tokens
        assert min(o.evicted, o.overflow_blocks, o.expired) >= 0
        if profile.capacity_blocks is None:
            assert o.overflow_blocks == 0
            assert profile.pool_blocks is not None or o.evicted == 0
        if profile.capacity_counts == "unreferenced":
            assert o.overflow_blocks == 0
        if profile.ttl_s is None:
            assert o.expired == 0


@settings(max_examples=1000, deadline=None)
@given(fleets(), profiles(capacity_blocks=st.just(0)))
def test_capacity_zero_gives_zero_hits(reqs, profile):
    out = simulate(reqs, profile)
    if (profile.capacity_counts, profile.publish) != ("unreferenced", "arrive"):
        assert total(out) == 0
        return
    # The one exception: blocks a running request holds are outside the capacity and are
    # visible from its arrival, so a hit needs a request that is still running.
    for r, o in zip(reqs, out, strict=True):
        if o.cached_tokens:
            assert any(
                (p.t_arrive, p.session, p.idx) < (r.t_arrive, r.session, r.idx)
                and p.t_done > r.t_arrive
                for p in reqs
            )


@settings(max_examples=1000, deadline=None)
@given(fleets(), profiles(ttl_s=st.just(float("inf"))))
def test_infinite_ttl_equals_no_ttl(reqs, profile):
    assert simulate(reqs, profile) == simulate(reqs, replace(profile, ttl_s=None))


@settings(max_examples=1000, deadline=None)
@given(fleets(), profiles(), st.randoms(use_true_random=False))
def test_deterministic_and_independent_of_input_order(reqs, profile, rng):
    first = simulate(reqs, profile)
    assert simulate(reqs, profile) == first
    shuffled = list(reqs)
    rng.shuffle(shuffled)
    assert table(simulate(shuffled, profile)) == table(first)


def lcp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def brute_force_cached(c, reqs, p):
    """Longest whole-block match against everything visible when ``c`` arrives."""
    size = p.block_size
    best = 0
    for other in reqs:
        if other is c or (p.scope == "session" and other.session != c.session):
            continue
        prompt_blocks = other.n_prompt // size
        if other.t_done <= c.t_arrive:
            ran = max(len(other.tokens) - p.output_tail, other.n_prompt)
            blocks = ran // size if p.cache_output else prompt_blocks
        elif p.publish == "arrive" and (other.t_arrive, other.session, other.idx) < (
            c.t_arrive,
            c.session,
            c.idx,
        ):
            blocks = prompt_blocks
        else:
            continue
        best = max(best, lcp(c.tokens[: c.n_prompt], other.tokens[: blocks * size]))
    cached = min(best, max(c.n_prompt - p.min_prefill, 0)) // size * size
    return cached if cached >= p.min_cacheable_tokens else 0


@settings(max_examples=1500, deadline=None)
@given(fleets(), profiles(capacity_blocks=st.none(), ttl_s=st.none(), pool_blocks=st.none()))
def test_unbounded_result_is_the_block_floor_of_the_best_earlier_match(reqs, profile):
    out = simulate(reqs, profile)
    assert [o.cached_tokens for o in out] == [brute_force_cached(r, reqs, profile) for r in reqs]


TINY = profiles(
    capacity_blocks=st.integers(1, 4),
    ttl_s=st.sampled_from([None, None, 6.0]),
    block_size=st.sampled_from([1, 1, 2]),
    min_prefill=st.sampled_from([0, 1]),
    min_cacheable_tokens=st.just(0),
)


@settings(max_examples=1000, deadline=None)
@given(fleets(max_requests=6, max_tokens=4, continue_odds=1), TINY)
def test_exhaustive_optimum_is_at_least_clairvoyant_and_lru(reqs, profile):
    best = optimum(reqs, profile, max_runs=3_000)
    assume(best is not None)
    assert best >= total(simulate(reqs, replace(profile, policy="clairvoyant")))
    assert best >= total(simulate(reqs, replace(profile, policy="lru")))
