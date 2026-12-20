"""Next use of a cached block, for the ``clairvoyant`` eviction policy.

The policy evicts the evictable leaf whose next reference lies farthest ahead in the event
order (never-referenced first). A reference is a later ARRIVE whose hit could include the
block. This is a heuristic baseline, not an optimum: with prefix dependencies the problem is
not Belady's (the tests bound it by exhaustive search on tiny instances).
"""

from __future__ import annotations

import math
from bisect import bisect_right

import numpy as np

NEVER = math.inf


class NextUse:
    """The ARRIVE positions whose hit could include each slot, sorted per slot.

    ``chains[r]`` are request r's slots, ``limits[r]`` its hit limit in blocks (rule 3b before
    the minimum) and ``arrive_pos[r]`` the event position of its ARRIVE. A chain names a slot
    at most once (``cache._Slots`` gives every slot one depth). Requests are filled in ARRIVE
    order, so each slot's positions come out sorted without a sort over all references, and
    no temporary is larger than one chain.
    """

    def __init__(self, chains, limits, arrive_pos, n_slots: int) -> None:
        counts = np.zeros(n_slots, dtype=np.int64)
        for c, k in zip(chains, limits, strict=True):
            counts[c[:k]] += 1
        self.start = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        dtype = np.int32 if len(arrive_pos) < 2**30 else np.int64
        self.positions = np.zeros(int(self.start[-1]), dtype=dtype)
        cursor = self.start[:-1].copy()
        for r in np.argsort(np.asarray(arrive_pos, dtype=np.int64), kind="stable"):
            part = chains[r][: limits[r]]
            self.positions[cursor[part]] = arrive_pos[r]
            cursor[part] += 1

    def next_after(self, slot: int, position: int) -> float:
        lo, hi = int(self.start[slot]), int(self.start[slot + 1])
        j = bisect_right(self.positions, position, lo, hi)
        return int(self.positions[j]) if j < hi else NEVER
