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
    the minimum) and ``arrive_pos[r]`` the event position of its ARRIVE.
    """

    def __init__(self, chains, limits, arrive_pos, n_slots: int) -> None:
        parts = [c[:k] for c, k in zip(chains, limits, strict=True)]
        flat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        when = np.repeat(np.array(arrive_pos, dtype=np.int64), limits)
        order = np.lexsort((when, flat))
        self.positions = when[order]
        counts = np.bincount(flat, minlength=n_slots)
        self.start = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)

    def next_after(self, slot: int, position: int) -> float:
        lo, hi = int(self.start[slot]), int(self.start[slot + 1])
        j = bisect_right(self.positions, position, lo, hi)
        return int(self.positions[j]) if j < hi else NEVER
