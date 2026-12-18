"""The reference simulator against the census, on real trajectories.

Each trajectory gets a fresh cache and its calls run one at a time: call i arrives at time i
and finishes at i + 0.5, so every earlier prompt is in the cache when a call arrives. Under
profile ``ideal`` with ``cache_output=False`` (one-token blocks, no capacity, no TTL, nothing
recomputed) the simulated hit of a call is then the longest prefix it shares with any earlier
prompt of its trajectory, which is the census's ``lcp_best``. A difference in either
``cached_tokens`` or ``prefill_tokens`` is a bug in one of the two implementations.

The check lives here rather than in ``experiments/e1_census.py`` because the census work cache
is keyed by a hash of that file and of ``reuse.py``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice

import numpy as np

from .. import reuse
from ..config import dataset_config
from ..render import renderer_for
from ..reuse import CallRecord
from ..schema import Trajectory
from ..store import iter_dataset
from ..tokens import TokenStore
from .profile import IDEAL, Outcome, Request
from .reference import simulate

PROFILE = replace(IDEAL, cache_output=False)


def requests_for(traj: Trajectory, prompts: Sequence[np.ndarray]) -> list[Request]:
    """One request per call, in issue order, each finished before the next arrives."""
    return [
        Request(traj.traj_id, call.idx, float(i), i + 0.5, len(x), tuple(x.tolist()))
        for i, (call, x) in enumerate(zip(traj.calls, prompts, strict=True))
    ]


def simulate_trajectory(traj: Trajectory, prompts: Sequence[np.ndarray]) -> list[Outcome]:
    return simulate(requests_for(traj, prompts), PROFILE)


def differences(
    traj: Trajectory, prompts: Sequence[np.ndarray], records: Sequence[CallRecord]
) -> list[int]:
    """Call indices whose simulated counts differ from ``lcp_best`` and ``n - lcp_best``."""
    outcomes = simulate_trajectory(traj, prompts)
    bad = []
    for rec, o in zip(records, outcomes, strict=True):
        if o.idx != rec.idx:
            raise ValueError("simulator outcomes out of call order")
        if o.cached_tokens != rec.lcp_best or o.prefill_tokens != rec.n_tokens - rec.lcp_best:
            bad.append(rec.idx)
    return bad


@dataclass
class Check:
    dataset: str
    tokenizer: str
    trajectories: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    differences: list[tuple[str, int]] = field(default_factory=list)


def check(dataset: str, split: str, tokenizer: str, renderer_name: str, limit: int | None) -> Check:
    """Compare the first ``limit`` trajectories of a split, in store order (all when None)."""
    renderer = renderer_for(renderer_name, dataset_config(dataset))
    store = TokenStore(tokenizer, max_entries=10_000)
    result = Check(dataset, tokenizer)
    for t in islice(iter_dataset(dataset, split), limit):
        prompts, outputs = reuse.tokenize_calls(t, renderer, store)
        records = reuse.records_from_ids(t, prompts, outputs, tokenizer_id=store.tokenizer_id)
        result.trajectories += 1
        result.calls += len(records)
        result.prompt_tokens += sum(r.n_tokens for r in records)
        result.differences += [(t.traj_id, idx) for idx in differences(t, prompts, records)]
    return result


def run(
    split: str,
    datasets: Sequence[str],
    tokenizers: Sequence[str],
    renderer_name: str,
    limit: int | None,
    echo: Callable[[str], None],
) -> tuple[int, int]:
    """Print one line per dataset and tokenizer; return (differences, calls compared)."""
    chosen = "all" if limit is None else f"the first {limit}"
    echo(
        f"profile: ideal with cache_output=False; {chosen} {split} trajectories of each dataset "
        "in store order; one fresh cache per trajectory; calls issued one at a time"
    )
    n_diff = n_calls = n_traj = 0
    for ds in datasets:
        for tok in tokenizers:
            start = time.perf_counter()
            c = check(ds, split, tok, renderer_name, limit)
            echo(
                f"{ds} {tok}: trajectories {c.trajectories} calls {c.calls} prompt tokens "
                f"{c.prompt_tokens} differences {len(c.differences)} "
                f"elapsed_s {time.perf_counter() - start:.1f} PROVISIONAL"
            )
            for traj_id, idx in c.differences[:10]:
                echo(f"  difference: trajectory {traj_id} call {idx}")
            n_diff += len(c.differences)
            n_calls += c.calls
            n_traj += c.trajectories
    echo(f"sim vs census: {n_diff} differences ({n_calls} calls in {n_traj} trajectory checks)")
    return n_diff, n_calls
