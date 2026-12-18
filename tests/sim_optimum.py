"""Exhaustive search over eviction choices, for tiny instances in tests only.

Every time the simulator needs a victim it offers the evictable leaves. The search replays the
instance once per complete sequence of choices and keeps the largest total of cached tokens.
The lru and clairvoyant policies each follow one of these sequences, so neither can beat it.
"""

from cachetrace.sim.reference import Simulation


class Scripted(Simulation):
    """Follow a fixed list of choices, then take the first leaf, and record every menu size."""

    def __init__(self, requests, profile, script):
        super().__init__(requests, profile)
        self.script = script
        self.widths = []

    def pick(self, leaves):
        i = len(self.widths)
        self.widths.append(len(leaves))
        return leaves[self.script[i]] if i < len(self.script) else leaves[0]


def optimum(requests, profile, max_runs=20_000):
    """Largest total of cached tokens over all victim choices, or None past the run budget."""
    best = -1
    runs = 0
    stack = [()]
    while stack:
        script = stack.pop()
        runs += 1
        if runs > max_runs:
            return None
        sim = Scripted(requests, profile, script)
        best = max(best, sum(o.cached_tokens for o in sim.run()))
        # Branch once on every decision made after the scripted part.
        for i in range(len(script), len(sim.widths)):
            for alternative in range(1, sim.widths[i]):
                stack.append(script + (0,) * (i - len(script)) + (alternative,))
    return best
