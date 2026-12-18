"""The reference simulator against the census lcp_best, on hand-made and random histories."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from cachetrace import reuse
from cachetrace.schema import Call, Message, Trajectory
from cachetrace.sim import census_check
from cachetrace.sim.profile import Outcome


def ids(seq):
    return np.asarray(seq, dtype=np.int32)


def trajectory(n_calls, traj_id="t"):
    msgs = [Message.make("user", "x")]
    calls = [Call(10 + i, [0]) for i in range(n_calls)]
    return Trajectory(traj_id, "d", "s", None, None, None, None, "exact", msgs, calls)


# A truncation then a return to the longer branch: the best earlier match is not the previous call.
PROMPTS = [[1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 9], [1, 2, 3, 4, 5, 6], [7], [1, 2, 3, 4, 5, 6]]
LCP_BEST = [0, 3, 2, 5, 0, 6]


def test_requests_issue_calls_one_at_a_time_in_one_session():
    t = trajectory(2, "traj-a")
    reqs = census_check.requests_for(t, [ids([5, 6]), ids([5, 6, 7])])
    assert [(r.session, r.idx, r.t_arrive, r.t_done) for r in reqs] == [
        ("traj-a", 10, 0.0, 0.5),
        ("traj-a", 11, 1.0, 1.5),
    ]
    assert [(r.n_prompt, r.tokens) for r in reqs] == [(2, (5, 6)), (3, (5, 6, 7))]


def test_profile_is_ideal_without_output():
    p = census_check.PROFILE
    assert (p.name, p.block_size, p.capacity_blocks, p.ttl_s) == ("ideal", 1, None, None)
    assert (p.min_prefill, p.min_cacheable_tokens, p.cache_output) == (0, 0, False)


def test_simulated_hits_equal_hand_computed_best_matches():
    t = trajectory(len(PROMPTS))
    outcomes = census_check.simulate_trajectory(t, [ids(x) for x in PROMPTS])
    assert [o.cached_tokens for o in outcomes] == LCP_BEST
    assert [o.prefill_tokens for o in outcomes] == [3, 2, 1, 1, 1, 0]


def test_no_differences_against_census_records():
    t = trajectory(len(PROMPTS))
    prompts = [ids(x) for x in PROMPTS]
    records = reuse.records_from_ids(t, prompts, [None] * len(PROMPTS), tokenizer_id="tok")
    assert [r.lcp_best for r in records] == LCP_BEST
    assert census_check.differences(t, prompts, records) == []


def test_a_single_token_difference_is_reported(monkeypatch):
    t = trajectory(len(PROMPTS))
    prompts = [ids(x) for x in PROMPTS]
    records = reuse.records_from_ids(t, prompts, [None] * len(PROMPTS), tokenizer_id="tok")
    real = census_check.simulate_trajectory

    def off_by_one(traj, ps):
        out = real(traj, ps)
        o = out[3]
        out[3] = Outcome(o.session, o.idx, o.cached_tokens - 1, o.prefill_tokens + 1)
        return out

    monkeypatch.setattr(census_check, "simulate_trajectory", off_by_one)
    assert census_check.differences(t, prompts, records) == [13]


def test_prefill_alone_is_compared(monkeypatch):
    t = trajectory(1)
    prompts = [ids([4, 4])]
    records = reuse.records_from_ids(t, prompts, [None], tokenizer_id="tok")
    monkeypatch.setattr(
        census_check, "simulate_trajectory", lambda traj, ps: [Outcome("t", 10, 0, 1)]
    )
    assert census_check.differences(t, prompts, records) == [10]


histories = st.lists(st.lists(st.integers(0, 2), max_size=8), min_size=1, max_size=8)


@settings(max_examples=500, deadline=None)
@given(histories)
def test_simulator_matches_census_on_random_histories(history):
    # Short alphabet and short prompts give many shared prefixes, branches and repeats.
    t = trajectory(len(history))
    prompts = [ids(x) for x in history]
    records = reuse.records_from_ids(t, prompts, [None] * len(history), tokenizer_id="tok")
    assert census_check.differences(t, prompts, records) == []
