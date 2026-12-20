"""Fleet workloads: many trajectories interleaved in time on one cache.

A fleet draws sessions from one cell (dataset, scaffold, model entry) without repeating a
task, starts them as a Poisson process with rate ``concurrency / mean session duration``, and
keeps each session's own call spacing. It orders events and counts tokens; it does not model
queueing or batching.

Timing rules:

- ``recorded`` with start and end stamps (D2): a call arrives at its start and finishes at its
  end.
- ``recorded`` with completion stamps only (D1 writes a timestamp after each response): a call
  finishes at its stamp and arrives one service time earlier, but never before the previous
  call's stamp. Service time is ``n_prefill / 5000 + n_out / 50`` seconds, where ``n_prefill``
  is the call's prompt minus its longest match with an earlier call of the same trajectory.
- ``recorded`` with idle gaps only (D5 records ``pre_gap``, the seconds from the previous
  response's end to the request): a call arrives one recorded gap after the previous call
  finishes and finishes one service time later.
- ``synthetic`` (no stamps, D4): service time as above, and the gap before each later call is
  drawn from an empirical gap distribution (the recorded D1 gaps) times a gap scale.

A finish never equals its arrival: empty intervals are widened to ``MIN_SERVICE_S`` and counted.
Sessions without usable stamps under ``recorded`` timing are left out and counted.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .. import reuse
from ..render import ChatMLGeneric
from ..schema import Trajectory
from ..tokens import TokenStore
from .cache import Trace

PREFILL_TOKENS_PER_S = 5000.0
DECODE_TOKENS_PER_S = 50.0
MIN_SERVICE_S = 1e-3


@dataclass(frozen=True)
class TimingModel:
    kind: Literal["recorded", "synthetic"]
    gap_scale: float = 1.0
    gaps: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("recorded", "synthetic"):
            raise ValueError("timing kind must be recorded or synthetic")
        if not self.gap_scale >= 0:
            raise ValueError("gap scale must be nonnegative")


@dataclass
class Session:
    """One trajectory, tokenized and hashed once, with recorded offsets when available."""

    traj_id: str
    task: str
    idx: np.ndarray
    n_prompt: np.ndarray
    n_out: np.ndarray
    keys: dict[int, list[np.ndarray]]  # block size -> chain ids per call (prompt then output)
    prompts: list[np.ndarray]  # token ids; append-only runs share one buffer
    lcp_best: np.ndarray  # longest match with an earlier call of the trajectory (input only)
    arrive: np.ndarray | None = None  # recorded offsets from the first arrival
    done: np.ndarray | None = None
    timing_fixes: int = 0

    @property
    def n_prefill(self) -> np.ndarray:
        return self.n_prompt - self.lcp_best


def service_s(n_prefill, n_out) -> np.ndarray:
    s = np.asarray(n_prefill, np.float64) / PREFILL_TOKENS_PER_S
    s = s + np.asarray(n_out, np.float64) / DECODE_TOKENS_PER_S
    return np.maximum(s, MIN_SERVICE_S)


def recorded_times(t_start, t_end, n_prefill, n_out, pre_gap=None):
    """(arrive, done, widened intervals) on the source clock, or None without stamps.

    Without stamps, ``pre_gap`` (recorded idle seconds before each call, D5) gives offsets
    from the first arrival: each call arrives one gap after the previous finish.
    """
    if all(t is not None for t in t_start) and all(t is not None for t in t_end):
        arrive = np.array(t_start, dtype=np.float64)
        done = np.array(t_end, dtype=np.float64)
    elif all(t is not None for t in t_end):
        done = np.array(t_end, dtype=np.float64)
        arrive = done - service_s(n_prefill, n_out)
        arrive[1:] = np.maximum(arrive[1:], done[:-1])
    elif pre_gap is not None:
        service = service_s(n_prefill, n_out)
        gaps = np.array(pre_gap, dtype=np.float64)
        gaps[0] = 0.0
        arrive = np.cumsum(gaps) + np.concatenate(([0.0], np.cumsum(service[:-1])))
        done = arrive + service
    else:
        return None
    bad = ~(done > arrive)
    done[bad] = arrive[bad] + MIN_SERVICE_S
    return arrive, done, int(bad.sum())


def synthetic_times(n_prefill, n_out, *, gaps: np.ndarray, gap_scale: float, rng):
    """Offsets from the first arrival: service times separated by scaled empirical gaps."""
    service = service_s(n_prefill, n_out)
    n = len(service)
    drawn = rng.choice(gaps, size=n) * gap_scale if len(gaps) else np.zeros(n)
    arrive = np.zeros(n)
    done = np.zeros(n)
    t = 0.0
    for i in range(n):
        if i:
            t = done[i - 1] + drawn[i]
        arrive[i] = t
        done[i] = t + service[i]
    return arrive, done


def chain_keys(tokens: np.ndarray, tokenizer_id: str, block_size: int, base=None, shared=0):
    """Chain hash ids of every full block (``reuse.BlockSeq``); returns the array."""
    return block_seq(tokens, tokenizer_id, block_size, base, shared).materialize()


def block_seq(tokens, tokenizer_id, block_size, base=None, shared=0) -> reuse.BlockSeq:
    return reuse.BlockSeq.from_tokens(
        tokens, tokenizer_id, block_size, base=base, shared_tokens=shared
    )


def within_best_lcp(prompts: Sequence[np.ndarray]) -> np.ndarray:
    """Longest match with any earlier prompt of the same list (brute force; tests and fixtures)."""
    out = np.zeros(len(prompts), dtype=np.int64)
    for i, x in enumerate(prompts):
        out[i] = max((reuse.lcp(x, y) for y in prompts[:i]), default=0)
    return out


def global_best_lcp(prompts: Sequence[np.ndarray]) -> np.ndarray:
    """Longest match of each prompt with any earlier one in the list.

    The earlier prompts are kept sorted as big-endian bytes; the longest match with a sorted
    set is the longer of the matches with the two neighbours. A prompt that is a prefix of a
    later one can never give a longer match than it, so it is replaced.
    """
    kept: list[bytes] = []
    out = np.zeros(len(prompts), dtype=np.int64)
    for i, x in enumerate(prompts):
        b = np.asarray(x).astype(">u4").tobytes()
        j = bisect_left(kept, b)
        best = 0
        for k in (j - 1, j):
            if 0 <= k < len(kept):
                y = np.frombuffer(kept[k], dtype=">u4")
                best = max(best, reuse.lcp(np.asarray(x).astype(">u4"), y))
        out[i] = best
        if j < len(kept) and kept[j] == b:
            continue
        if j > 0 and b.startswith(kept[j - 1]):
            kept[j - 1] = b
        else:
            kept.insert(j, b)
    return out


def append_shared(items: list[np.ndarray], x: np.ndarray, run_start: int) -> int:
    """Append ``x``; if the last item is a prefix of it, the run's items become views of ``x``.

    Values are unchanged; only the buffers are shared. Returns the start of the current run.
    """
    last = items[-1] if items else None
    if last is not None and len(last) <= len(x) and np.array_equal(last, x[: len(last)]):
        for j in range(run_start, len(items)):
            items[j] = x[: len(items[j])]
    else:
        run_start = len(items)
    items.append(x)
    return run_start


def prepare_session(
    traj: Trajectory,
    renderer: ChatMLGeneric,
    store: TokenStore,
    block_sizes: Sequence[int],
) -> Session:
    """Tokenize, measure within-trajectory reuse, hash every block size, read the stamps.

    Block ids of an append-only run share one read-only buffer per block size, like the
    prompts: memory grows with the longest call of each run, not with the sum of all calls.
    """
    prompts, outputs = reuse.tokenize_calls(traj, renderer, store)
    records = reuse.records_from_ids(traj, prompts, outputs, tokenizer_id=store.tokenizer_id)
    lcp_best = np.array([r.lcp_best for r in records], dtype=np.int64)
    n_out = np.array([0 if y is None else len(y) for y in outputs], dtype=np.int64)
    keys: dict[int, list[np.ndarray]] = {b: [] for b in block_sizes}
    key_runs = dict.fromkeys(block_sizes, 0)
    previous = {b: None for b in block_sizes}
    prev_full = None
    shared_prompts: list[np.ndarray] = []
    run_start = 0
    for i, (x, y) in enumerate(zip(prompts, outputs, strict=True)):
        full = x if y is None else np.concatenate((x, y))
        shared = 0 if prev_full is None else reuse.lcp(full, prev_full)
        for b in block_sizes:
            seq = block_seq(full, store.tokenizer_id, b, previous[b], shared)
            ids = seq.materialize()
            ids.setflags(write=False)
            key_runs[b] = append_shared(keys[b], ids, key_runs[b])
            previous[b] = seq
        prev_full = full
        # Keep one buffer per append-only run: earlier prompts become views of the latest.
        if shared_prompts and reuse.lcp(x, shared_prompts[-1]) == len(shared_prompts[-1]):
            for j in range(run_start, i):
                shared_prompts[j] = x[: len(shared_prompts[j])]
        else:
            run_start = i
        shared_prompts.append(x)
    n_prompt = np.array([len(x) for x in prompts], dtype=np.int64)
    s = Session(
        traj_id=traj.traj_id,
        task=f"{traj.benchmark}:{traj.task_id}" if traj.task_id else traj.traj_id,
        idx=np.array([c.idx for c in traj.calls], dtype=np.int64),
        n_prompt=n_prompt,
        n_out=n_out,
        keys=keys,
        prompts=shared_prompts,
        lcp_best=lcp_best,
    )
    times = recorded_times(
        [c.t_start for c in traj.calls],
        [c.t_end for c in traj.calls],
        s.n_prefill,
        n_out,
        traj.flags.get("pre_gap_s"),
    )
    if times is not None:
        arrive, done, s.timing_fixes = times
        s.arrive, s.done = arrive - arrive.min(), done - arrive.min()
    return s


def recorded_gaps(sessions: Sequence[Session]) -> np.ndarray:
    """Idle time before each later call (arrival minus the previous finish), recorded only."""
    parts = [np.maximum(s.arrive[1:] - s.done[:-1], 0.0) for s in sessions if s.arrive is not None]
    return np.concatenate(parts) if parts else np.zeros(0)


def working_set(rows) -> float:
    """Time average of the summed live context, from (arrive, done, n_prompt) per session.

    A session's context is the prompt of its latest arrived call, from that arrival to the
    next one, and the last call's prompt until the session's last finish.
    """
    t0 = min(float(a.min()) for a, _, _ in rows)
    t1 = max(float(d.max()) for _, d, _ in rows)
    area = 0.0
    for arrive, done, n in rows:
        ends = np.append(arrive[1:], done.max())
        area += float(np.sum(np.maximum(ends - arrive, 0.0) * n))
    return area / (t1 - t0) if t1 > t0 else 0.0


@dataclass
class Fleet:
    trace: Trace
    members: list[Session]
    arrive: list[np.ndarray]
    done: list[np.ndarray]
    concurrency: float
    seed: int
    duplicate_tasks: int = 0
    no_timing: int = 0
    timing_fixes: int = 0
    mean_duration_s: float = 0.0
    span_s: float = 0.0
    w_tokens: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def n_sessions(self) -> int:
        return len(self.members)

    @property
    def prompt_tokens(self) -> int:
        return int(sum(s.n_prompt.sum() for s in self.members))


def build_fleet(
    sessions: Sequence[Session],
    *,
    block_size: int,
    concurrency: float,
    timing: TimingModel,
    seed: int,
    max_sessions: int = 2000,
) -> Fleet:
    """Draw up to ``max_sessions`` sessions (one per task) and interleave them in time."""
    if concurrency <= 0 or max_sessions < 1:
        raise ValueError("concurrency and max_sessions must be positive")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sessions))
    seen: set[str] = set()
    members: list[Session] = []
    offsets: list[tuple[np.ndarray, np.ndarray]] = []
    duplicates = no_timing = 0
    gaps = np.asarray(timing.gaps, dtype=np.float64)
    for k in order:
        s = sessions[int(k)]
        if s.task in seen:
            duplicates += 1
            continue
        if len(members) == max_sessions:
            continue
        if timing.kind == "recorded":
            if s.arrive is None:
                no_timing += 1
                continue
            offsets.append((s.arrive, s.done))
        else:
            offsets.append(
                synthetic_times(
                    s.n_prefill, s.n_out, gaps=gaps, gap_scale=timing.gap_scale, rng=rng
                )
            )
        seen.add(s.task)
        members.append(s)
    if not members:
        raise ValueError("no session with usable timing in this cell")
    durations = np.array([float(d.max() - a.min()) for a, d in offsets])
    mean_duration = float(durations.mean())
    rate = concurrency / mean_duration
    starts = np.cumsum(rng.exponential(1.0 / rate, size=len(members)))
    starts -= starts[0]
    cols = {"session": [], "idx": [], "t_arrive": [], "t_done": [], "n_prompt": [], "keys": []}
    arrive_abs, done_abs = [], []
    for s, (a, d), t0 in zip(members, offsets, starts, strict=True):
        a, d = a + t0, d + t0
        arrive_abs.append(a)
        done_abs.append(d)
        cols["session"] += [s.traj_id] * len(a)
        cols["idx"] += s.idx.tolist()
        cols["t_arrive"] += a.tolist()
        cols["t_done"] += d.tolist()
        cols["n_prompt"] += s.n_prompt.tolist()
        cols["keys"] += s.keys[block_size]
    trace = Trace(
        block_size,
        cols["session"],
        cols["idx"],
        cols["t_arrive"],
        cols["t_done"],
        cols["n_prompt"],
        cols["keys"],
    )
    rows = [(a, d, s.n_prompt) for a, d, s in zip(arrive_abs, done_abs, members, strict=True)]
    t_first = min(float(a.min()) for a in arrive_abs)
    t_last = max(float(d.max()) for d in done_abs)
    return Fleet(
        trace=trace,
        members=members,
        arrive=arrive_abs,
        done=done_abs,
        concurrency=concurrency,
        seed=seed,
        duplicate_tasks=duplicates,
        no_timing=no_timing,
        timing_fixes=sum(s.timing_fixes for s in members) if timing.kind == "recorded" else 0,
        mean_duration_s=mean_duration,
        span_s=t_last - t_first,
        w_tokens=working_set(rows),
    )


def arrival_order(f: Fleet) -> list[tuple[int, int]]:
    """(member, call) pairs in the simulator's ARRIVE order: time, session, idx."""
    pairs = [
        (float(f.arrive[m][c]), s.traj_id, int(s.idx[c]), m, c)
        for m, s in enumerate(f.members)
        for c in range(len(s.idx))
    ]
    pairs.sort()
    return [(m, c) for *_, m, c in pairs]


def expected_global_cached(f: Fleet, block_size: int) -> int:
    """Cached tokens of an unbounded, input-only, publish-at-arrival global cache, from tokens.

    Each prompt's longest match with any prompt that arrived before it, floored to whole
    blocks (``reuse.cached_tokens`` with m = 0 and nothing recomputed).
    """
    order = arrival_order(f)
    prompts = [f.members[m].prompts[c] for m, c in order]
    best = global_best_lcp(prompts)
    return int(
        sum(
            reuse.cached_tokens(int(lcp), len(x), block_size)
            for lcp, x in zip(best, prompts, strict=True)
        )
    )


def expected_session_cached(f: Fleet, block_size: int) -> int:
    """The same with matches only inside a trajectory: the E1 best-scope count."""
    return int(
        sum(
            reuse.cached_tokens(int(lcp), int(n), block_size)
            for s in f.members
            for lcp, n in zip(s.lcp_best, s.n_prompt, strict=True)
        )
    )
