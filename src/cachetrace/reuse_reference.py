"""Slow reuse oracle for tests and census checks only.

Inputs are already tokenized. Scan every earlier call and compare symbols one
at a time. No arrays, prefix shortcuts, incremental hashing or fast-path imports.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence

from .schema import Trajectory


def lcp(left: Sequence[int], right: Sequence[int]) -> int:
    n = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        n += 1
    return n


def hashes(tokens: Sequence[int], tokenizer_id: str, block_size: int) -> list[int]:
    """Recompute every complete block from the start, using signed little-endian ids."""
    seed = tokenizer_id.encode() + b"\0" + struct.pack("<Q", block_size)
    digest = hashlib.blake2b(seed, digest_size=8).digest()
    result = []
    for end in range(block_size, len(tokens) + 1, block_size):
        block = b"".join(struct.pack("<i", token) for token in tokens[end - block_size : end])
        digest = hashlib.blake2b(digest + block, digest_size=8).digest()
        result.append(int.from_bytes(digest, "little"))
    return result


def cached_tokens(
    common: int, n_tokens: int, block_size: int, m: int = 0, min_prefill: int = 0
) -> int:
    hit = 0
    for end in range(block_size, common + 1, block_size):
        if n_tokens - end < min_prefill:
            break
        hit = end
    return hit if hit >= m else 0


def records(
    traj: Trajectory,
    prompts: Sequence[Sequence[int]],
    outputs: Sequence[Sequence[int] | None],
    *,
    cache_output: bool = False,
) -> list[tuple]:
    """Compare each prompt against all prior references. Most recent wins ties."""
    refs = []
    threads = []
    result = []
    for i, call in enumerate(traj.calls):
        x = list(map(int, prompts[i]))
        prior = range(i)
        message_lengths = [lcp(call.input, traj.calls[j].input) for j in prior]
        thread = len(set(threads))
        if i:
            parent = max(prior, key=lambda j: (message_lengths[j], j))
            length = message_lengths[parent]
            if length >= 2 and length >= len(traj.calls[parent].input) / 2:
                thread = threads[parent]

        matches = [lcp(x, ref) for ref in refs]
        prev = matches[-1] if matches else 0
        in_thread = [matches[j] for j in prior if threads[j] == thread]
        best = max(matches, default=0)
        winners = [j for j in prior if matches[j] == best]
        best_idx = traj.calls[winners[-1]].idx if winners else None
        output = outputs[i]
        result.append(
            (
                call.idx,
                thread,
                len(x),
                prev,
                in_thread[-1] if in_thread else 0,
                best,
                best_idx,
                None if output is None else len(output),
            )
        )
        threads.append(thread)
        if cache_output and output is not None:
            x.extend(map(int, output))
        refs.append(x)
    return result
