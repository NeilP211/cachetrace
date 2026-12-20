"""Fleet workloads: timing rules, task dedup, working set, and the global lcp check."""

import numpy as np
import pytest

from cachetrace.sim import cache
from cachetrace.sim import fleet as fl
from cachetrace.sim.profile import EngineProfile


def session(traj_id, task, prompts, *, arrive=None, done=None, n_out=None, block_size=2):
    prompts = [np.array(p, dtype=np.int32) for p in prompts]
    n_out = np.array(n_out or [0] * len(prompts), dtype=np.int64)
    keys = {
        block_size: [fl.chain_keys(p, "t", block_size) for p in prompts],
    }
    return fl.Session(
        traj_id=traj_id,
        task=task,
        idx=np.arange(len(prompts)),
        n_prompt=np.array([len(p) for p in prompts], dtype=np.int64),
        n_out=n_out,
        keys=keys,
        prompts=prompts,
        lcp_best=fl.within_best_lcp(prompts),
        arrive=None if arrive is None else np.array(arrive, dtype=np.float64),
        done=None if done is None else np.array(done, dtype=np.float64),
    )


def test_recorded_times_from_completion_stamps_only():
    # Service time is n_prefill / 5000 + n_out / 50 with n_prefill = n - lcp_best.
    # Call 0: 5000 new tokens and 50 output tokens -> 2 s; call 1: lcp 5000, 2500 new -> 0.5 s.
    arrive, done, fixes = fl.recorded_times(
        t_start=[None, None],
        t_end=[100.0, 110.0],
        n_prefill=np.array([5000, 2500]),
        n_out=np.array([50, 0]),
    )
    assert fixes == 0
    assert arrive.tolist() == [98.0, 109.5]
    assert done.tolist() == [100.0, 110.0]
    # The arrival never precedes the previous completion.
    arrive, done, _ = fl.recorded_times([None, None], [100.0, 100.2], np.array([10, 5000]), [0, 0])
    assert arrive[1] == 100.0 and done[1] == 100.2


def test_recorded_times_keep_start_stamps_and_fix_empty_intervals():
    arrive, done, fixes = fl.recorded_times([5.0, 9.0], [7.0, 9.0], np.array([1, 1]), [0, 0])
    assert arrive.tolist() == [5.0, 9.0]
    assert done.tolist() == [7.0, 9.0 + fl.MIN_SERVICE_S]
    assert fixes == 1


def test_recorded_times_without_stamps_is_none():
    assert fl.recorded_times([None], [None], np.array([3]), [0]) is None


def test_recorded_times_from_recorded_gaps_only():
    # D5 records the idle time before each request (pre_gap) and no stamps: a call arrives one
    # recorded gap after the previous finish and finishes one service time later.
    # Service: call 0 5000/5000 + 50/50 = 2 s; call 1 10000/5000 = 2 s; call 2 100/50 = 2 s.
    arrive, done, fixes = fl.recorded_times(
        [None, None, None],
        [None, None, None],
        np.array([5000, 10000, 0]),
        np.array([50, 0, 100]),
        pre_gap=[0.0, 1.5, 2.0],
    )
    assert arrive.tolist() == [0.0, 3.5, 7.5]
    assert done.tolist() == [2.0, 5.5, 9.5]
    assert fixes == 0
    # Stamps win over recorded gaps; without either there is no recorded timing.
    arrive, done, _ = fl.recorded_times(
        [5.0, 9.0], [7.0, 10.0], np.array([1, 1]), [0, 0], pre_gap=[0.0, 100.0]
    )
    assert arrive.tolist() == [5.0, 9.0] and done.tolist() == [7.0, 10.0]
    assert fl.recorded_times([None], [None], np.array([3]), [0], pre_gap=None) is None


def test_synthetic_times_use_service_and_scaled_gaps():
    rng = np.random.default_rng(0)
    arrive, done = fl.synthetic_times(
        np.array([5000, 0]), np.array([0, 50]), gaps=np.array([3.0]), gap_scale=4.0, rng=rng
    )
    assert arrive.tolist() == [0.0, 13.0]
    assert done.tolist() == [1.0, 14.0]


def test_within_and_global_best_lcp():
    lists = ([1, 2, 3], [1, 2, 3, 4], [1, 9], [1, 2, 3, 4, 5])
    prompts = [np.array(p, dtype=np.int32) for p in lists]
    assert fl.within_best_lcp(prompts).tolist() == [0, 3, 1, 4]
    # Global: the earlier set is searched by sorted neighbours; prefixes are pruned.
    order = [np.array(p, dtype=np.int32) for p in ([5, 5], [1, 2, 3], [1, 2, 4], [1, 2, 3, 7], [5])]
    assert fl.global_best_lcp(order).tolist() == [0, 0, 2, 3, 1]


def test_global_best_lcp_matches_brute_force():
    rng = np.random.default_rng(3)
    prompts = []
    for _ in range(60):
        if prompts and rng.random() < 0.7:
            base = prompts[rng.integers(len(prompts))]
            cut = int(rng.integers(0, len(base) + 1))
            p = np.concatenate([base[:cut], rng.integers(0, 3, rng.integers(0, 4))])
        else:
            p = rng.integers(0, 3, rng.integers(0, 6))
        prompts.append(p.astype(np.int32))

    def lcp(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    want = [max([lcp(p, q) for q in prompts[:i]], default=0) for i, p in enumerate(prompts)]
    assert fl.global_best_lcp(prompts).tolist() == want


def test_build_fleet_dedups_tasks_and_shifts_sessions():
    sessions = [
        session("a", "t1", [[1, 2, 3, 4], [1, 2, 3, 4, 5, 6]], arrive=[0, 2], done=[1, 3]),
        session("b", "t1", [[1, 2]], arrive=[0], done=[1]),
        session("c", "t2", [[1, 2, 7, 7]], arrive=[0], done=[4]),
    ]
    f = fl.build_fleet(
        sessions, block_size=2, concurrency=2.0, timing=fl.TimingModel("recorded"), seed=1
    )
    assert f.n_sessions == 2
    assert sorted(set(f.trace.session)) in (["a", "c"], ["b", "c"])
    assert f.duplicate_tasks == 1
    assert len(f.trace) == sum(len(s.idx) for s in sessions if s.traj_id in f.trace.session)
    # Every session keeps its own call spacing.
    for s in sessions:
        rows = [i for i, x in enumerate(f.trace.session) if x == s.traj_id]
        if rows:
            t0 = f.trace.t_arrive[rows[0]]
            assert [f.trace.t_arrive[i] - t0 for i in rows] == pytest.approx(s.arrive.tolist())
    again = fl.build_fleet(
        sessions, block_size=2, concurrency=2.0, timing=fl.TimingModel("recorded"), seed=1
    )
    assert again.trace.t_arrive == f.trace.t_arrive


def test_max_sessions_and_missing_timing():
    sessions = [
        session("a", "t1", [[1, 2]], arrive=[0], done=[1]),
        session("b", "t2", [[1, 2]]),  # no timestamps
        session("c", "t3", [[3, 4]], arrive=[0], done=[1]),
    ]
    f = fl.build_fleet(
        sessions,
        block_size=2,
        concurrency=1.0,
        timing=fl.TimingModel("recorded"),
        seed=0,
        max_sessions=5,
    )
    assert f.no_timing == 1 and f.n_sessions == 2
    g = fl.build_fleet(
        sessions,
        block_size=2,
        concurrency=1.0,
        timing=fl.TimingModel("recorded"),
        seed=0,
        max_sessions=1,
    )
    assert g.n_sessions == 1


def test_working_set_is_the_time_average_of_live_context():
    # Session a: 4 tokens on [0, 2), 6 tokens on [2, 3). Session c: 4 tokens on [0, 4).
    a = session("a", "t1", [[1, 2, 3, 4], [1, 2, 3, 4, 5, 6]], arrive=[0, 2], done=[1, 3])
    c = session("c", "t2", [[1, 2, 7, 7]], arrive=[0], done=[4])
    w = fl.working_set([(a.arrive, a.done, a.n_prompt), (c.arrive, c.done, c.n_prompt)])
    assert w == pytest.approx((4 * 2 + 6 * 1 + 4 * 4) / 4)


def test_fleet_unbounded_arrive_equals_global_lcp():
    sessions = [
        session("a", "t1", [[1, 2, 3, 4], [1, 2, 3, 4, 5, 6]], arrive=[0, 2], done=[1, 3]),
        session("c", "t2", [[1, 2, 7, 7], [1, 2, 7, 7, 1]], arrive=[0, 1], done=[0.5, 5]),
        session("d", "t3", [[1, 2, 3, 4, 5, 9]], arrive=[0], done=[1]),
    ]
    for seed in range(5):
        f = fl.build_fleet(
            sessions, block_size=2, concurrency=3.0, timing=fl.TimingModel("recorded"), seed=seed
        )
        profile = EngineProfile(
            "e6", block_size=2, min_prefill=0, cache_output=False, publish="arrive"
        )
        got = sum(o.cached_tokens for o in cache.FastSim(f.trace).run(profile))
        assert got == fl.expected_global_cached(f, 2)


def test_append_shared_makes_a_run_share_one_buffer():
    items, run = [], 0
    for x in ([1, 2], [1, 2, 3], [1, 2, 3, 4], [9], [9, 8]):
        run = fl.append_shared(items, np.array(x, dtype=np.uint64), run)
    assert [i.tolist() for i in items] == [[1, 2], [1, 2, 3], [1, 2, 3, 4], [9], [9, 8]]
    assert all(np.shares_memory(items[j], items[2]) for j in (0, 1))
    assert np.shares_memory(items[3], items[4])
    assert not np.shares_memory(items[2], items[3])
    assert run == 3


def test_prepare_session_keys_equal_fresh_hashes_and_share_append_only_runs():
    from cachetrace.render import ChatMLGeneric
    from cachetrace.schema import Call, Message, Trajectory
    from cachetrace.tokens import TokenStore

    msgs = [Message.make("system", "Be brief. " * 20), Message.make("user", "fix it " * 30)]
    calls = []
    for k in range(3):
        calls.append(Call(len(calls), list(range(len(msgs))), len(msgs), None, 10.0 * k))
        msgs.append(Message.make("assistant", f"step {k} " * 25))
        msgs.append(Message.make("user", f"result {k} " * 40))
    # A fourth call drops the first exchange: a new run starts there.
    keep = [0, 1, *range(4, len(msgs))]
    calls.append(Call(len(calls), keep, None, None, 40.0))
    t = Trajectory("s", "d", "sc", None, "b", "t1", "m", "exact", msgs, calls)
    store, renderer = TokenStore("qwen3"), ChatMLGeneric()
    s = fl.prepare_session(t, renderer, store, [16, 64])
    from cachetrace import reuse

    prompts, outputs = reuse.tokenize_calls(t, renderer, store)
    for b in (16, 64):
        fresh = [
            fl.chain_keys(x if y is None else np.concatenate((x, y)), store.tokenizer_id, b)
            for x, y in zip(prompts, outputs, strict=True)
        ]
        assert [k.tolist() for k in s.keys[b]] == [f.tolist() for f in fresh]
        assert all(np.shares_memory(s.keys[b][j], s.keys[b][2]) for j in (0, 1))
        assert not np.shares_memory(s.keys[b][3], s.keys[b][2])
        assert not any(k.flags.writeable for k in s.keys[b])


def test_prepare_session_takes_recorded_gaps_when_there_are_no_stamps():
    from cachetrace.render import ChatMLGeneric
    from cachetrace.schema import Call, Message, Trajectory
    from cachetrace.tokens import TokenStore

    msgs = [Message.make("system", "Be brief. " * 20), Message.make("user", "fix it " * 30)]
    calls = []
    for k in range(3):
        calls.append(Call(len(calls), list(range(len(msgs))), len(msgs)))
        msgs.append(Message.make("assistant", f"step {k} " * 25))
        msgs.append(Message.make("user", f"result {k} " * 40))
    store, renderer = TokenStore("qwen3"), ChatMLGeneric()
    gaps = [0.0, 1.5, 4.0]
    t = Trajectory("s", "d", "sc", None, "b", "t1", "m", "exact", msgs, calls)
    assert fl.prepare_session(t, renderer, store, [16]).arrive is None
    t.flags["pre_gap_s"] = gaps
    s = fl.prepare_session(t, renderer, store, [16])
    service = fl.service_s(s.n_prefill, s.n_out)
    assert s.arrive[0] == 0.0
    assert np.allclose(s.done, s.arrive + service)
    assert np.allclose(s.arrive[1:] - s.done[:-1], gaps[1:])
