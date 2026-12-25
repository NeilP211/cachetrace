"""Fast simulator: the rules of ``reference.py`` with data structures that scale.

``reference.py`` is the definition and this module must equal it outcome for outcome (the
differential test in ``tests/test_sim_cache.py``). Differences are only in representation:

- A request names its blocks by prefix ids (``Trace.keys``): equal ids mean equal token
  prefixes. ``Trace.from_requests`` interns exact prefixes; fleets pass BLAKE2b chain hashes
  from ``reuse.BlockSeq``. Ids are mapped once per scope to dense slots, so a slot fixes its
  parent and depth for the whole run (``scope="session"`` interns (session, id) pairs).
- Cache state is a set of numpy arrays over slots (present, pins, children, stamp, release).
  Because the cache is prefix-closed, the present blocks of a chain are a prefix of it, so a
  lookup is one vectorized scan and a walk pins or stamps a whole chain slice at once.
- A running request holds one pin on each block of a chain prefix; the reference may count
  a block twice for the same request, which changes no outcome because only zero matters.
- Victims come from heaps of evictable leaves with lazy deletion. An entry is live while its
  slot is present, unpinned, childless and carries the same stamp and release as when it was
  pushed. A leaf gets a new entry whenever it becomes evictable (released at DONE as the tail
  of a walk, or its last child removed). ``clairvoyant`` keeps a second heap ordered by next
  reference; a leaf's next reference changes only at an ARRIVE that references it, where it
  is either pinned or refreshed, and a popped entry whose reference has passed is re-pushed.
- TTL expiry pops the lru heap while its oldest live leaf is stale. Unpinned blocks are never
  older than their descendants, so this removes exactly the stale unpinned blocks. A
  ``clairvoyant`` run without a TTL never reads the lru heap, so it does not fill it.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence

import numpy as np

from .clairvoyant import NextUse
from .profile import EngineProfile, Outcome, Request

DONE, ARRIVE = 0, 1


class Trace:
    """Requests in columns. ``keys[i]`` names every full block of prompt then output.
    ``n_tokens`` (prompt plus output) is needed only by profiles with an ``output_tail`` or
    ``pool_blocks``."""

    def __init__(
        self,
        block_size: int,
        session: Sequence[str],
        idx: Sequence[int],
        t_arrive: Sequence[float],
        t_done: Sequence[float],
        n_prompt: Sequence[int],
        keys: Sequence[Sequence[int]],
        n_tokens: Sequence[int] | None = None,
    ) -> None:
        n = len(session)
        if not all(len(c) == n for c in (idx, t_arrive, t_done, n_prompt, keys)):
            raise ValueError("trace columns differ in length")
        if block_size < 1:
            raise ValueError("block size must be at least 1")
        self.block_size = block_size
        self.session = list(session)
        self.idx = [int(i) for i in idx]
        self.t_arrive = [float(t) for t in t_arrive]
        self.t_done = [float(t) for t in t_done]
        self.n_prompt = [int(x) for x in n_prompt]
        self.keys = [np.asarray(k) for k in keys]
        self.n_tokens = None if n_tokens is None else [int(x) for x in n_tokens]
        if self.n_tokens is not None and [x // block_size for x in self.n_tokens] != [
            len(k) for k in self.keys
        ]:
            raise ValueError("n_tokens and keys disagree on the number of full blocks")
        if len(set(zip(self.session, self.idx, strict=True))) != n:
            raise ValueError("duplicate (session, idx)")
        for a, d, m, k in zip(self.t_arrive, self.t_done, self.n_prompt, self.keys, strict=True):
            if not (math.isfinite(a) and math.isfinite(d)):
                raise ValueError("request times must be finite")
            if not d > a:
                raise ValueError("t_done must be after t_arrive")
            if m < 0 or m // block_size > len(k):
                raise ValueError("a request has fewer keys than full prompt blocks")

    def __len__(self) -> int:
        return len(self.session)

    @classmethod
    def from_requests(cls, requests: Iterable[Request], block_size: int) -> Trace:
        """Exact prefix ids: a block's id is interned from (parent id, block tokens)."""
        requests = list(requests)
        ids: dict[tuple[int, tuple[int, ...]], int] = {}
        keys = []
        for r in requests:
            parent = -1
            row = []
            for i in range(len(r.tokens) // block_size):
                piece = r.tokens[i * block_size : (i + 1) * block_size]
                parent = ids.setdefault((parent, piece), len(ids))
                row.append(parent)
            keys.append(np.array(row, dtype=np.int64))
        return cls(
            block_size,
            [r.session for r in requests],
            [r.idx for r in requests],
            [r.t_arrive for r in requests],
            [r.t_done for r in requests],
            [r.n_prompt for r in requests],
            keys,
            [len(r.tokens) for r in requests],
        )


class _Slots:
    """Dense slot ids for one scope, with the fixed parent and depth of every slot.

    Requests of one session whose key arrays start at the same memory with the same dtype and
    strides read the same values, so the shorter ones are prefixes of the longest. Slot ids
    are computed once per such group from its longest array and every request's chain is a
    view of its group's slot ids. Each group member is itself a request, so the distinct ids
    and the (id, parent, depth) triples are those of all requests: slot ids (ranks of the
    distinct ids), parents and depths equal those of one array per request.
    """

    def __init__(self, trace: Trace, scope: str) -> None:
        group_of: dict[tuple, int] = {}
        longest: list[int] = []
        member = []
        for r, (s, k) in enumerate(zip(trace.session, trace.keys, strict=True)):
            g = group_of.setdefault(
                (s, k.__array_interface__["data"][0], k.dtype.str, k.strides), len(longest)
            )
            if g == len(longest):
                longest.append(r)
            elif len(k) > len(trace.keys[longest[g]]):
                longest[g] = r
            member.append(g)
        reps = [trace.keys[r] for r in longest]
        lengths = np.array([len(k) for k in reps], dtype=np.int64)
        total = int(lengths.sum())
        flat = (
            np.concatenate([k.astype(np.uint64) for k in reps])
            if total
            else np.zeros(0, dtype=np.uint64)
        )
        if scope == "global":
            _, inverse = np.unique(flat, return_inverse=True)
        else:
            ranks = {s: i for i, s in enumerate(sorted(set(trace.session)))}
            owners = [ranks[trace.session[r]] for r in longest]
            owner = np.repeat(np.array(owners, dtype=np.uint64), lengths)
            _, inverse = np.unique(np.stack([owner, flat], axis=1), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1).astype(np.int64)
        self.n = int(inverse.max()) + 1 if total else 0
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
        prev = np.empty_like(inverse)
        prev[1:] = inverse[:-1]
        position = np.arange(total, dtype=np.int64) - np.repeat(starts, lengths)
        nonempty = lengths > 0
        prev[starts[nonempty]] = -1
        self.parent = np.full(self.n, -2, dtype=np.int64)
        self.parent[inverse] = prev
        self.depth = np.zeros(self.n, dtype=np.int64)
        self.depth[inverse] = position + 1
        if total and not (
            np.array_equal(self.parent[inverse], prev)
            and np.array_equal(self.depth[inverse], position + 1)
        ):
            raise ValueError("a block id has two parents: hash collision or malformed keys")
        rep_chains = np.split(inverse, np.cumsum(lengths)[:-1]) if len(lengths) else []
        self.chains = [rep_chains[g][: len(k)] for g, k in zip(member, trace.keys, strict=True)]


class FastSim:
    """Run many profiles over one trace; slots and references are prepared once."""

    def __init__(self, trace: Trace) -> None:
        self.trace = trace
        events = []
        for r, (s, i) in enumerate(zip(trace.session, trace.idx, strict=True)):
            events.append((trace.t_arrive[r], ARRIVE, s, i, r))
            events.append((trace.t_done[r], DONE, s, i, r))
        events.sort(key=lambda e: e[:4])
        self.events = [(e[0], e[1], e[4]) for e in events]
        self.arrive_pos = [0] * len(trace)
        for position, (_, kind, r) in enumerate(self.events):
            if kind == ARRIVE:
                self.arrive_pos[r] = position
        self._slots: dict[str, _Slots] = {}
        self._refs: dict[tuple[str, int], NextUse] = {}

    def slots(self, scope: str) -> _Slots:
        if scope not in self._slots:
            self._slots[scope] = _Slots(self.trace, scope)
        return self._slots[scope]

    def references(self, scope: str, min_prefill: int) -> NextUse:
        key = (scope, min_prefill)
        if key not in self._refs:
            slots = self.slots(scope)
            size = self.trace.block_size
            limits = [max(m - min_prefill, 0) // size for m in self.trace.n_prompt]
            self._refs[key] = NextUse(slots.chains, limits, self.arrive_pos, slots.n)
        return self._refs[key]

    def run(self, profile: EngineProfile) -> list[Outcome]:
        """One outcome per request, in trace order."""
        if profile.block_size != self.trace.block_size:
            raise ValueError("profile block size differs from the trace block size")
        if (profile.output_tail or profile.pool_blocks) and self.trace.n_tokens is None:
            raise ValueError("output_tail and pool_blocks need the trace's n_tokens")
        refs = (
            self.references(profile.scope, profile.min_prefill)
            if profile.policy == "clairvoyant"
            else None
        )
        return _Run(self, profile, refs).run()


class _Run:
    def __init__(self, sim: FastSim, profile: EngineProfile, refs: NextUse | None) -> None:
        self.sim = sim
        self.p = profile
        self.trace = sim.trace
        slots = sim.slots(profile.scope)
        self.chains = slots.chains
        self.parent = slots.parent
        self.depth = slots.depth
        n = slots.n
        self.present = np.zeros(n, dtype=bool)
        self.pins = np.zeros(n, dtype=np.int32)
        self.nchild = np.zeros(n, dtype=np.int32)
        self.stamp = np.zeros(n, dtype=np.float64)
        self.release = np.full(n, -1, dtype=np.int64)
        self.n_present = 0
        self.n_pinned = 0
        self.lru: list[tuple] = []
        # Only the lru victim and TTL expiry read the lru heap; without them it would grow by
        # one entry per push and never be popped.
        self.keep_lru = refs is None or profile.ttl_s is not None
        self.clair: list[tuple] | None = [] if refs is not None else None
        self.refs = refs
        self.held: dict[int, int] = {}
        self.private: dict[int, int] = {}
        self.n_private = 0
        self.position = -1
        self.out = [Outcome(s, i) for s, i in zip(self.trace.session, self.trace.idx, strict=True)]

    def run(self) -> list[Outcome]:
        for position, (now, kind, r) in enumerate(self.sim.events):
            self.position = position
            if kind == ARRIVE:
                self.arrive(r, now)
            else:
                self.done(r, now)
        return self.out

    # Events

    def arrive(self, r: int, now: float) -> None:
        p = self.p
        size = p.block_size
        out = self.out[r]
        chain = self.chains[r]
        n_prompt = self.trace.n_prompt[r]
        if p.ttl_s is not None:
            out.expired += self.expire(now)
        raw = self.present_prefix(chain, max(n_prompt - p.min_prefill, 0) // size)
        hit = raw if raw * size >= p.min_cacheable_tokens else 0
        out.cached_tokens = hit * size
        out.prefill_tokens = n_prompt - hit * size
        held = hit
        if hit:
            self.pin(chain[:hit])
        if p.publish == "arrive":
            prompt_blocks = n_prompt // size
            found = self.present_prefix(chain, prompt_blocks)
            if found > held:
                self.pin(chain[held:found])
            held = found
            for i in range(found, prompt_blocks):
                if not self.insert(int(chain[i]), now, out):
                    out.overflow_blocks += prompt_blocks - i
                    break
                held = i + 1
        self.held[r] = held
        if self.clair is not None and raw:
            tail = int(chain[raw - 1])
            if not self.pins[tail] and not self.nchild[tail]:
                self.push_clairvoyant(tail)
        if p.pool_blocks is not None:
            self.private[r] = max(-(-self.tokens_run(r) // size) - held, 0)
            self.n_private += self.private[r]
            self.fit_pool(out)

    def done(self, r: int, now: float) -> None:
        p = self.p
        size = p.block_size
        out = self.out[r]
        chain = self.chains[r]
        prompt_blocks = self.trace.n_prompt[r] // size
        target = len(chain) if p.cache_output else prompt_blocks
        if p.output_tail and p.cache_output:
            target = self.tokens_run(r) // size
        self.n_private -= self.private.pop(r, 0)
        held = self.held.pop(r)
        found = self.present_prefix(chain, target)
        if found > held:
            self.pin(chain[held:found])
        walked = found
        if p.publish == "arrive" and found < prompt_blocks:
            # Dropped at arrival and counted there; the output blocks have no parent.
            out.overflow_blocks += target - prompt_blocks
        else:
            for i in range(found, target):
                if not self.insert(int(chain[i]), now, out):
                    out.overflow_blocks += target - i
                    break
                walked = i + 1
        if walked:
            part = chain[:walked]
            self.unpin(part)
            self.stamp[part] = now
            self.release[part] = self.position
            tail = int(chain[walked - 1])
            if not self.pins[tail] and not self.nchild[tail]:
                self.push(tail)
        if p.capacity_blocks is not None and p.capacity_counts == "unreferenced":
            while self.n_present - self.n_pinned > p.capacity_blocks:
                self.remove(self.victim())
                out.evicted += 1

    def tokens_run(self, r: int) -> int:
        return max(self.trace.n_tokens[r] - self.p.output_tail, self.trace.n_prompt[r])

    def fit_pool(self, out: Outcome) -> None:
        while self.n_present + self.n_private > self.p.pool_blocks:
            victim = self.victim()
            if victim < 0:
                break
            self.remove(victim)
            out.evicted += 1

    # Cache state

    def present_prefix(self, chain: np.ndarray, limit: int) -> int:
        if limit <= 0:
            return 0
        seen = self.present[chain[:limit]]
        first = int(seen.argmin())
        return limit if seen[first] else first

    def pin(self, part: np.ndarray) -> None:
        before = self.pins[part]
        self.n_pinned += int(np.count_nonzero(before == 0))
        self.pins[part] = before + 1

    def unpin(self, part: np.ndarray) -> None:
        after = self.pins[part] - 1
        self.pins[part] = after
        self.n_pinned -= int(np.count_nonzero(after == 0))

    def insert(self, slot: int, now: float, out: Outcome) -> bool:
        """Insert a block and pin it for the walking request; False if no room."""
        p = self.p
        if (
            p.capacity_blocks is not None
            and p.capacity_counts == "all"
            and self.n_present >= p.capacity_blocks
        ):
            victim = self.victim()
            if victim < 0:
                return False
            self.remove(victim)
            out.evicted += 1
        self.present[slot] = True
        self.n_present += 1
        parent = int(self.parent[slot])
        if parent >= 0:
            self.nchild[parent] += 1
        self.stamp[slot] = now
        self.release[slot] = -1
        self.pins[slot] = 1
        self.n_pinned += 1
        return True

    def remove(self, slot: int) -> None:
        self.present[slot] = False
        self.n_present -= 1
        parent = int(self.parent[slot])
        if parent >= 0:
            self.nchild[parent] -= 1
            if not self.nchild[parent] and not self.pins[parent]:
                self.push(parent)

    def live(self, slot: int, stamp: float, release: int) -> bool:
        return bool(
            self.present[slot]
            and not self.pins[slot]
            and not self.nchild[slot]
            and self.stamp[slot] == stamp
            and self.release[slot] == release
        )

    def push(self, slot: int) -> None:
        if self.keep_lru:
            heapq.heappush(
                self.lru,
                (float(self.stamp[slot]), -int(self.depth[slot]), int(self.release[slot]), slot),
            )
        if self.clair is not None:
            self.push_clairvoyant(slot)

    def push_clairvoyant(self, slot: int) -> None:
        nxt = self.refs.next_after(slot, self.position)
        heapq.heappush(
            self.clair,
            (
                -nxt,
                float(self.stamp[slot]),
                -int(self.depth[slot]),
                int(self.release[slot]),
                slot,
            ),
        )

    def victim(self) -> int:
        """Pop the policy's victim among evictable leaves, or -1 when there is none."""
        if self.clair is None:
            heap = self.lru
            while heap:
                stamp, _, release, slot = heap[0]
                heapq.heappop(heap)
                if self.live(slot, stamp, release):
                    return slot
            return -1
        heap = self.clair
        while heap:
            neg, stamp, depth, release, slot = heapq.heappop(heap)
            if not self.live(slot, stamp, release):
                continue
            nxt = self.refs.next_after(slot, self.position)
            if -neg != nxt:
                heapq.heappush(heap, (-nxt, stamp, depth, release, slot))
                continue
            return slot
        return -1

    def expire(self, now: float) -> int:
        ttl = self.p.ttl_s
        heap = self.lru
        n = 0
        while heap:
            stamp, _, release, slot = heap[0]
            if not self.live(slot, stamp, release):
                heapq.heappop(heap)
                continue
            if not now - stamp > ttl:
                break
            heapq.heappop(heap)
            self.remove(slot)
            n += 1
        return n


def simulate(requests: Iterable[Request], profile: EngineProfile) -> list[Outcome]:
    """Same contract as ``reference.simulate``: one outcome per request, in input order."""
    return FastSim(Trace.from_requests(requests, profile.block_size)).run(profile)
