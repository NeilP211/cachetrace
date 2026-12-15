"""Exact prefix reuse within a trajectory, in issue order.

Message indices identify canonical messages within one trajectory. Both message
and token prefix ties go to the most recent call. Thread ids start at zero.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .render import IM_END, ChatMLGeneric, Chunk, special
from .schema import Trajectory
from .tokens import TokenStore

BLOCK_SIZES = (1, 16, 64, 128, 256)


def lcp(a: np.ndarray, b: np.ndarray) -> int:
    """Length of the common prefix of two token vectors."""
    n = min(len(a), len(b))
    if not n:
        return 0
    differs = a[:n] != b[:n]
    first = int(differs.argmax())
    return first if differs[first] else n


def cached_tokens(
    common: int, n_tokens: int, block_size: int, m: int = 0, min_prefill: int = 0
) -> int:
    """Count complete reusable blocks after reserving prefill and applying the minimum."""
    if block_size <= 0 or min(common, n_tokens, m, min_prefill) < 0:
        raise ValueError("block size must be positive and token counts nonnegative")
    available = min(common, n_tokens - min_prefill)
    hit = available // block_size * block_size
    return hit if hit >= m else 0


@dataclass(frozen=True)
class BlockSeq:
    """A delta against an earlier sequence, retaining only complete shared blocks.

    The BLAKE2b-64 seed input is UTF-8 tokenizer id, NUL, then uint64 block
    size. All integers are little-endian, including the int32 token ids.
    """

    tokenizer_id: str
    block_size: int
    base: BlockSeq | None
    keep: int
    tail: np.ndarray

    def __len__(self) -> int:
        return self.keep + len(self.tail)

    def _digest_at(self, index: int) -> bytes:
        seq = self
        while index < seq.keep:
            seq = seq.base
        return int(seq.tail[index - seq.keep]).to_bytes(8, "little")

    @classmethod
    def from_tokens(
        cls,
        tokens: np.ndarray,
        tokenizer_id: str,
        block_size: int,
        *,
        base: BlockSeq | None = None,
        shared_tokens: int = 0,
    ) -> BlockSeq:
        """Use a previously measured token LCP with base to skip hashing that prefix."""
        if block_size <= 0 or not 0 <= shared_tokens <= len(tokens):
            raise ValueError("invalid block size or shared token count")
        keep = shared_tokens // block_size
        if base is not None and (
            base.tokenizer_id != tokenizer_id or base.block_size != block_size
        ):
            raise ValueError("incompatible block hash domains")
        if keep and (base is None or keep > len(base)):
            raise ValueError("shared prefix exceeds base")
        if keep:
            digest = base._digest_at(keep - 1)
        else:
            seed = tokenizer_id.encode() + b"\0" + block_size.to_bytes(8, "little")
            digest = hashlib.blake2b(seed, digest_size=8).digest()
        full = len(tokens) // block_size
        suffix = np.asarray(tokens[keep * block_size : full * block_size], dtype="<i4")
        tail = np.empty(full - keep, dtype=np.uint64)
        for i, block in enumerate(suffix.reshape(-1, block_size)):
            digest = hashlib.blake2b(digest + block.tobytes(), digest_size=8).digest()
            tail[i] = int.from_bytes(digest, "little")
        tail.setflags(write=False)
        return cls(tokenizer_id, block_size, base if keep else None, keep, tail)

    def materialize(self) -> np.ndarray:
        """Walk backward, copying each required range just once even on deep chains."""
        result = np.empty(len(self), dtype=np.uint64)
        end = len(self)
        seq = self
        while end:
            if seq.keep < end:
                result[seq.keep : end] = seq.tail[: end - seq.keep]
                end = seq.keep
            seq = seq.base
        return result


@dataclass(frozen=True)
class CallRecord:
    idx: int
    thread: int
    n_tokens: int
    lcp_prev: int
    lcp_thread: int
    lcp_best: int
    best_idx: int | None
    out_tokens: int | None
    blocks: dict[int, BlockSeq] = field(default_factory=dict)

    def metrics(self) -> tuple:
        return (
            self.idx,
            self.thread,
            self.n_tokens,
            self.lcp_prev,
            self.lcp_thread,
            self.lcp_best,
            self.best_idx,
            self.out_tokens,
        )


def assign_threads(traj: Trajectory, tok_calls: Sequence[np.ndarray]) -> list[int]:
    """Pick the longest message prefix first, then test the two admission thresholds."""
    if len(traj.calls) != len(tok_calls):
        raise ValueError("one token vector required per call")
    threads = []
    next_id = 0
    longest = 0
    for i, call in enumerate(traj.calls):
        current = call.input
        best = 0
        parent = None
        for j in range(i - 1, -1, -1):
            earlier = traj.calls[j].input
            if len(earlier) <= best:
                continue
            n = min(len(current), len(earlier))
            if current[:n] != earlier[:n]:
                n = next(k for k in range(n) if current[k] != earlier[k])
            if n > best:
                best, parent = n, j
            if best == min(len(current), longest):
                break
        if parent is not None and best >= 2 and 2 * best >= len(traj.calls[parent].input):
            threads.append(threads[parent])
        else:
            threads.append(next_id)
            next_id += 1
        longest = max(longest, len(current))
    return threads


def records_from_ids(
    traj: Trajectory,
    prompts: Sequence[np.ndarray],
    outputs: Sequence[np.ndarray | None],
    *,
    tokenizer_id: str,
    block_sizes: Sequence[int] = (),
    cache_output: bool = False,
) -> list[CallRecord]:
    """Measure prompt LCPs against earlier inputs, optionally extended by known outputs."""
    threads = assign_threads(traj, prompts)
    last = {}
    refs = []
    longest = 0
    records = []
    for i, (x, y) in enumerate(zip(prompts, outputs, strict=True)):
        thread = threads[i]
        prev = lcp(x, refs[-1]) if i else 0
        same = last.get(thread)
        in_thread = 0
        if same is not None:
            in_thread = prev if same == i - 1 else lcp(x, refs[same])
        best, winner = prev, i - 1 if i else None
        # In an append-only history the previous reference is a longest one.
        # After a truncation an older reference can beat even a full previous match.
        upper = min(len(x), longest)
        if best < upper:
            for j in range(i - 2, -1, -1):
                if len(refs[j]) <= best:
                    continue
                match = in_thread if j == same else lcp(x, refs[j])
                if match > best:
                    best, winner = match, j
                    if best == upper:
                        break

        ref = np.concatenate((x, y)) if cache_output and y is not None else x
        base = records[winner] if winner is not None else None
        blocks = {
            size: BlockSeq.from_tokens(
                ref,
                tokenizer_id,
                size,
                base=base.blocks[size] if base else None,
                shared_tokens=best,
            )
            for size in block_sizes
        }
        records.append(
            CallRecord(
                traj.calls[i].idx,
                thread,
                len(x),
                prev,
                in_thread,
                best,
                base.idx if base else None,
                len(y) if y is not None else None,
                blocks,
            )
        )
        last[thread] = i
        refs.append(ref)
        longest = max(longest, len(ref))
    return records


def tokenize_calls(
    traj: Trajectory, renderer: ChatMLGeneric, store: TokenStore
) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    prompts = []
    outputs = []
    for call in traj.calls:
        prompts.append(store.call_ids(renderer.chunks(traj, call)))
        if call.output is None:
            outputs.append(None)
        else:
            # The prompt already supplied the assistant role. The separator newline
            # following the stop token belongs to the next turn, not generation.
            message = traj.msgs[call.output]
            role_body = renderer.role_and_body(message)
            if role_body is None:
                raise ValueError("output omitted by renderer")
            outputs.append(store.call_ids([Chunk(text=role_body[1]), special(IM_END)]))
    return prompts, outputs


def call_records(
    traj: Trajectory,
    renderer: ChatMLGeneric,
    store: TokenStore,
    block_sizes: Sequence[int] = BLOCK_SIZES,
    *,
    cache_output: bool = False,
) -> list[CallRecord]:
    """Request no block sizes for LCP-only analysis, which needs no hashing."""
    prompts, outputs = tokenize_calls(traj, renderer, store)
    return records_from_ids(
        traj,
        prompts,
        outputs,
        tokenizer_id=store.tokenizer_id,
        block_sizes=block_sizes,
        cache_output=cache_output,
    )
