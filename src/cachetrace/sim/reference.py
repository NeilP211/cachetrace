"""Reference simulator: the definition of every simulated cache count.

Written to be read, not to be fast. A block is a tree node holding its own raw tokens; its
parent is the block before it, so the cache is a set of token prefixes that is prefix-closed
by construction. Lookups scan a parent's child list, evictions and expiry scan every block.
Nothing is hashed and there is no priority queue.

Rules

1. Every request gives an ARRIVE and a DONE event. Events run in order of
   (time, DONE before ARRIVE, session, idx).
2. A request's blocks are the consecutive B-token pieces of ``tokens``. Its prompt blocks are
   the ``n_prompt // B`` blocks that lie inside the prompt. With ``cache_output`` its chain
   also includes the blocks completed by output tokens, ``len(tokens) // B`` blocks in all.
   The last ``output_tail`` output tokens (at most the whole output) are not counted there.
   A trailing partial block is never stored.
3. ARRIVE, in this order:
   a. With a TTL, every unpinned block whose stamp is more than ``ttl_s`` old is removed.
   b. The hit is the longest present prefix of the first
      ``max(n_prompt - min_prefill, 0) // B`` blocks. A hit shorter than
      ``min_cacheable_tokens`` counts as no hit. ``cached_tokens`` is the hit in tokens and
      ``prefill_tokens`` is the rest of the prompt.
   c. The request pins its hit blocks until its DONE.
   d. With ``publish="arrive"`` the request walks the rest of its prompt blocks, inserts the
      missing ones and pins each block it walks.
   e. With ``pool_blocks`` the request takes private blocks for the tokens it will run and does
      not already hold: ``ceil(ran / B)`` blocks, ``ran`` being the prompt plus the output
      without its ``output_tail``, minus the blocks it pinned. Victims are evicted until the
      cached blocks plus the private blocks of all running requests fit the pool. If no
      victim is left the request runs anyway (queueing and preemption are not modelled).
4. DONE, in this order:
   a. The request gives back its private blocks (3e) and walks its chain from the first block,
      pins each block it finds and inserts each one that is missing. With ``publish="arrive"`` a
      missing prompt block is one that found no room at arrival: it is not retried and the walk
      stops there.
   b. The request drops every pin it took (at arrival and in step a).
   c. Every block of the walked chain is stamped with the DONE time. A block's stamp is
      therefore the release time of the last request that held it.
   d. With ``capacity_counts="unreferenced"`` victims are evicted until the number of
      unpinned blocks is within the capacity.
5. Insertion. With ``capacity_counts="all"`` a full cache (pinned plus unpinned blocks equal
   to the capacity) must evict one victim first. If there is none, this block and the rest
   of the walk are dropped and counted in ``overflow_blocks``. With
   ``capacity_counts="unreferenced"`` insertion always succeeds, because a block being
   inserted is pinned and pinned blocks are not counted.
6. A victim is an unpinned block without children. ``lru`` takes the smallest
   (stamp, deeper first, release order), where release order is the position in the event
   order of the DONE that stamped the block. ``clairvoyant`` takes the block whose next
   reference lies farthest ahead in the event order, never-referenced blocks first, and
   breaks ties as ``lru`` does. A reference is a later ARRIVE whose hit could include the
   block (rule 3b, before the minimum).
7. ``scope="session"`` gives every session its own tree. Capacity and eviction stay global.

Why a walk never loses its own chain: a request pins each block before it inserts the next
one, so the parent of a block being inserted is pinned and cannot be the victim.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from .profile import EngineProfile, Outcome, Request

DONE, ARRIVE = 0, 1
NEVER = float("inf")


class Block:
    """One cached block, or a tree root when ``parent`` is None."""

    __slots__ = ("parent", "tokens", "children", "depth", "stamp", "release", "pins")

    def __init__(self, parent: Block | None, tokens: tuple[int, ...], now: float) -> None:
        self.parent = parent
        self.tokens = tokens
        self.children: list[Block] = []
        self.depth = parent.depth + 1 if parent else 0
        self.stamp = now
        self.release = -1  # event position of the DONE that last stamped the block
        self.pins = 0

    def child(self, tokens: tuple[int, ...]) -> Block | None:
        for c in self.children:
            if c.tokens == tokens:
                return c
        return None

    def prefix(self) -> tuple[int, ...]:
        """All tokens from the first block through this one."""
        parts = []
        node = self
        while node.parent is not None:
            parts.append(node.tokens)
            node = node.parent
        return tuple(t for part in reversed(parts) for t in part)


class Simulation:
    def __init__(self, requests: Iterable[Request], profile: EngineProfile) -> None:
        self.profile = profile
        self.requests = list(requests)
        keys = [(r.session, r.idx) for r in self.requests]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate (session, idx)")
        events = [(r.t_arrive, ARRIVE, r.session, r.idx, r) for r in self.requests]
        events += [(r.t_done, DONE, r.session, r.idx, r) for r in self.requests]
        self.events = sorted(events, key=lambda e: e[:4])
        self.roots: list[tuple[str | None, Block]] = []
        self.held: dict[tuple[str, int], list[Block]] = {}
        self.outcomes = {k: Outcome(*k) for k in keys}
        self.position = -1  # index of the event being processed
        self.private: dict[tuple[str, int], int] = {}  # running request -> private blocks

    def run(self) -> list[Outcome]:
        for position, (now, kind, session, idx, r) in enumerate(self.events):
            self.position = position
            out = self.outcomes[session, idx]
            if kind == ARRIVE:
                self.arrive(r, now, out)
            else:
                self.done(r, now, out)
            self.after_event()
        return [self.outcomes[r.session, r.idx] for r in self.requests]

    # Events

    def arrive(self, r: Request, now: float, out: Outcome) -> None:
        p = self.profile
        if p.ttl_s is not None:
            out.expired += self.expire(now)
        node = self.root(r)
        hit = []
        for i in range(self.hit_limit(r)):
            node = node.child(self.block(r, i))
            if node is None:
                break
            hit.append(node)
        if len(hit) * p.block_size < p.min_cacheable_tokens:
            hit = []
        out.cached_tokens = len(hit) * p.block_size
        out.prefill_tokens = r.n_prompt - out.cached_tokens
        for b in hit:
            b.pins += 1
        held = list(hit)
        if p.publish == "arrive":
            prompt_blocks = r.n_prompt // p.block_size
            node = hit[-1] if hit else self.root(r)
            for i in range(len(hit), prompt_blocks):
                node = node.child(self.block(r, i)) or self.insert(node, self.block(r, i), now, out)
                if node is None:
                    out.overflow_blocks += prompt_blocks - i
                    break
                node.pins += 1
                held.append(node)
        self.held[r.session, r.idx] = held
        if p.pool_blocks is not None:
            started = -(-self.tokens_run(r) // p.block_size)
            self.private[r.session, r.idx] = max(started - len(held), 0)
            while sum(1 for _ in self.blocks()) + sum(self.private.values()) > p.pool_blocks:
                victim = self.victim()
                if victim is None:
                    break
                self.remove(victim)
                out.evicted += 1

    def done(self, r: Request, now: float, out: Outcome) -> None:
        p = self.profile
        prompt_blocks = r.n_prompt // p.block_size
        target = self.tokens_run(r) // p.block_size if p.cache_output else prompt_blocks
        self.private.pop((r.session, r.idx), None)
        node = self.root(r)
        chain = []
        for i in range(target):
            found = node.child(self.block(r, i))
            if found is None and p.publish == "arrive" and i < prompt_blocks:
                # Dropped at arrival and already counted there. The output blocks have no parent.
                out.overflow_blocks += target - prompt_blocks
                break
            node = found or self.insert(node, self.block(r, i), now, out)
            if node is None:
                out.overflow_blocks += target - i
                break
            node.pins += 1
            chain.append(node)
        for b in self.held.pop((r.session, r.idx)) + chain:
            b.pins -= 1
        for b in chain:
            b.stamp = now
            b.release = self.position
        if p.capacity_blocks is not None and p.capacity_counts == "unreferenced":
            while sum(1 for b in self.blocks() if b.pins == 0) > p.capacity_blocks:
                self.remove(self.victim())
                out.evicted += 1

    def after_event(self) -> None:
        """Hook for tests that inspect the state after every event."""

    # Cache state

    def scope(self, r: Request) -> str | None:
        return r.session if self.profile.scope == "session" else None

    def scope_of(self, b: Block) -> str | None:
        while b.parent is not None:
            b = b.parent
        for key, root in self.roots:
            if root is b:
                return key
        raise AssertionError("block outside the cache")

    def root(self, r: Request) -> Block:
        scope = self.scope(r)
        for key, root in self.roots:
            if key == scope:
                return root
        root = Block(None, (), 0.0)
        self.roots.append((scope, root))
        return root

    def block(self, r: Request, i: int) -> tuple[int, ...]:
        size = self.profile.block_size
        return tuple(r.tokens[i * size : (i + 1) * size])

    def tokens_run(self, r: Request) -> int:
        return max(len(r.tokens) - self.profile.output_tail, r.n_prompt)

    def hit_limit(self, r: Request) -> int:
        return max(r.n_prompt - self.profile.min_prefill, 0) // self.profile.block_size

    def blocks(self) -> Iterator[Block]:
        stack = [root for _, root in self.roots]
        while stack:
            node = stack.pop()
            if node.parent is not None:
                yield node
            stack.extend(node.children)

    def insert(self, parent: Block, tokens: tuple[int, ...], now: float, out: Outcome):
        p = self.profile
        if p.capacity_blocks is not None and p.capacity_counts == "all":
            if sum(1 for _ in self.blocks()) >= p.capacity_blocks:
                victim = self.victim()
                if victim is None:
                    return None
                self.remove(victim)
                out.evicted += 1
        node = Block(parent, tokens, now)
        parent.children.append(node)
        return node

    def remove(self, b: Block) -> None:
        if b.children or b.pins:
            raise AssertionError("only an unpinned leaf can be removed")
        b.parent.children.remove(b)

    def expire(self, now: float) -> int:
        """Remove stale unpinned blocks, leaves first, until none is left."""
        ttl = self.profile.ttl_s
        n = 0
        while True:
            stale = [
                b for b in self.blocks() if not b.children and not b.pins and now - b.stamp > ttl
            ]
            if not stale:
                break
            for b in stale:
                self.remove(b)
            n += len(stale)
        # An unpinned block is never older than a block below it, so nothing stale is left.
        if any(not b.pins and now - b.stamp > ttl for b in self.blocks()):
            raise AssertionError("a stale block survived below a live one")
        return n

    def victim(self) -> Block | None:
        leaves = [b for b in self.blocks() if not b.children and not b.pins]
        leaves.sort(key=lambda b: (b.stamp, -b.depth, b.release))
        return self.pick(leaves) if leaves else None

    def pick(self, leaves: list[Block]) -> Block:
        """Choose among the evictable leaves, given in lru order."""
        if self.profile.policy == "lru":
            return leaves[0]
        return max(leaves, key=self.next_reference)  # max keeps the first of equals

    def next_reference(self, b: Block) -> float:
        prefix = b.prefix()
        scope = self.scope_of(b)
        for position in range(self.position + 1, len(self.events)):
            _, kind, _, _, r = self.events[position]
            if (
                kind == ARRIVE
                and self.scope(r) == scope
                and b.depth <= self.hit_limit(r)
                and r.tokens[: len(prefix)] == prefix
            ):
                return position
        return NEVER

    def snapshot(self) -> list[tuple[str | None, tuple[int, ...], float, int]]:
        """Every block as (scope, token prefix, stamp, pins), for tests."""
        return [(self.scope_of(b), b.prefix(), b.stamp, b.pins) for b in self.blocks()]


def simulate(requests: Iterable[Request], profile: EngineProfile) -> list[Outcome]:
    """One outcome per request, in the order the requests were given."""
    return Simulation(requests, profile).run()
