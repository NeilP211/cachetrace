"""Engine profiles, requests and outcomes shared by every simulator implementation.

A profile is the complete list of cache rules that a simulated count depends on. The rules
themselves are defined by ``reference.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EngineProfile:
    name: str
    block_size: int  # 1 = token granular
    capacity_blocks: int | None = None  # None = unbounded
    capacity_counts: Literal["all", "unreferenced"] = "all"
    policy: Literal["lru", "clairvoyant"] = "lru"
    ttl_s: float | None = None  # idle TTL, measured from the block's stamp
    min_prefill: int = 1  # tokens the engine always recomputes
    min_cacheable_tokens: int = 0
    cache_output: bool = True
    output_tail: int = 0  # last output tokens the engine never runs, so never caches
    pool_blocks: int | None = None  # blocks for cached and running together; None = unbounded
    publish: Literal["done", "arrive"] = "done"  # when a request's new blocks become visible
    scope: Literal["global", "session"] = "global"

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError("block_size must be at least 1")
        if self.capacity_blocks is not None and self.capacity_blocks < 0:
            raise ValueError("capacity_blocks must be nonnegative or None")
        if self.ttl_s is not None and not self.ttl_s >= 0:
            raise ValueError("ttl_s must be nonnegative or None")
        if self.min_prefill < 0 or self.min_cacheable_tokens < 0:
            raise ValueError("min_prefill and min_cacheable_tokens must be nonnegative")
        if self.output_tail < 0:
            raise ValueError("output_tail must be nonnegative")
        if self.pool_blocks is not None and self.pool_blocks < 1:
            raise ValueError("pool_blocks must be positive or None")
        for field, allowed in (
            ("capacity_counts", ("all", "unreferenced")),
            ("policy", ("lru", "clairvoyant")),
            ("publish", ("done", "arrive")),
            ("scope", ("global", "session")),
        ):
            if getattr(self, field) not in allowed:
                raise ValueError(f"{field} must be one of {allowed}")


@dataclass(frozen=True)
class Request:
    """One model call. ``tokens`` is the prompt followed by the output as generated.

    The first ``n_prompt`` tokens are the prompt. A request with no known output passes the
    prompt alone. Times are seconds on any common clock and ``t_done`` is after ``t_arrive``.
    """

    session: str
    idx: int
    t_arrive: float
    t_done: float
    n_prompt: int
    tokens: tuple[int, ...]

    def __post_init__(self) -> None:
        if not 0 <= self.n_prompt <= len(self.tokens):
            raise ValueError("n_prompt must lie within tokens")
        if not (math.isfinite(self.t_arrive) and math.isfinite(self.t_done)):
            raise ValueError("request times must be finite")
        if not self.t_done > self.t_arrive:
            raise ValueError("t_done must be after t_arrive")


@dataclass
class Outcome:
    session: str
    idx: int
    cached_tokens: int = 0
    prefill_tokens: int = 0
    evicted: int = 0  # blocks this request pushed out to make room
    overflow_blocks: int = 0  # blocks of this request that found no room
    expired: int = 0  # blocks removed by the TTL sweep at this request's arrival


# Token granular, unbounded, nothing recomputed, blocks visible at arrival: the upper bound.
IDEAL = EngineProfile("ideal", block_size=1, min_prefill=0, publish="arrive")

# vLLM automatic prefix caching as its design page describes it: a chain hash per full block,
# one block pool shared by running and free blocks, least recently freed block evicted first,
# a request's blocks freed tail first, and a new request's full blocks cached at allocation.
VLLM_LIKE = EngineProfile("vllm_like", block_size=16, min_prefill=1, publish="arrive")

# The cache that slipstream specifies: a block is shared once the call that filled it has
# committed it, and the capacity bounds only the blocks no running call references. The last output
# token is sampled (or forced) and never run through the model, so a block that needs it is never
# filled (output_tail=1, found on the dev split: docs/deviations.md, 7).
SLIPSTREAM = EngineProfile(
    "slipstream",
    block_size=16,
    min_prefill=1,
    capacity_counts="unreferenced",
    publish="done",
    cache_output=True,
    output_tail=1,
)

PROFILES = {p.name: p for p in (IDEAL, VLLM_LIKE, SLIPSTREAM)}
