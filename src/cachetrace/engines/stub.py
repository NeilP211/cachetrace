"""A stand-in engine: reads replay input lines, writes slipstream's report schema from the
reference simulator.

It exists to test the trace format and the slipstream adapter without slipstream. Its token
columns come from ``sim/reference.py`` with the ``slipstream`` profile (block size and cache
limit from the flags), so it is never evidence that an engine agrees with the simulator.
Timing is ``closed`` with concurrency 1: call i arrives at time i and is done at i + 0.5. Times
in the report come from the synthetic service model of the fleet simulator (prefill tokens / 5000
plus output tokens / 50 seconds) and ``simulated`` is true.

Command line (the subset of ``slipstream replay`` it supports)::

    python -m cachetrace.engines.stub replay --trace IN.jsonl --out REPORT.jsonl
        [--summary SUMMARY.json] [--runner fake] [--model NAME] [--block-size 16]
        [--kv-blocks N] [--cache-blocks M] [--evict lru|none] [--timing closed]
        [--concurrency 1]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from ..sim import reference
from ..sim.profile import SLIPSTREAM, Request
from .replay_format import read_jsonl


def replay(
    lines: list[dict],
    *,
    block_size: int = 16,
    cache_blocks: int | None = None,
    evict: str = "lru",
    scope: str = "global",
) -> list[dict]:
    """Report rows for ``lines`` (input order) under the slipstream profile."""
    if evict not in ("lru", "none"):
        raise ValueError("the stub supports --evict lru and none")
    reqs = []
    outs = []
    for i, ln in enumerate(lines):
        prompt = [int(x) for x in ln["prompt_token_ids"]]
        out = [int(x) for x in (ln.get("output_token_ids") or [])][: int(ln["max_new_tokens"])]
        outs.append(out)
        reqs.append(
            Request(
                session=ln["session_id"],
                idx=i,
                t_arrive=float(i),
                t_done=i + 0.5,
                n_prompt=len(prompt),
                tokens=tuple(prompt + out),
            )
        )
    if evict == "none":
        cached = [0] * len(reqs)
    else:
        prof = replace(SLIPSTREAM, block_size=block_size, capacity_blocks=cache_blocks, scope=scope)
        cached = [o.cached_tokens for o in reference.simulate(reqs, prof)]
    rows = []
    for i, (ln, r, c, out) in enumerate(zip(lines, reqs, cached, outs, strict=True)):
        computed = r.n_prompt - c
        ttft = computed / 5000
        rows.append(
            {
                "call_id": ln.get("call_id", f"L{i}"),
                "session_id": r.session,
                "prompt_tokens": r.n_prompt,
                "cached_tokens": c,
                "computed_tokens": computed,
                "output_tokens": len(out),
                "arrival_s": float(i),
                "queue_s": 0.0,
                "ttft_s": ttft,
                "total_s": ttft + len(out) / 50,
                "finish_reason": "forced" if out else "length",
                "preemptions": 0,
                "recomputed_tokens": 0,
                "error": None,
                "simulated": True,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cachetrace-stub")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("replay")
    rp.add_argument("--trace", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--summary")
    rp.add_argument("--runner", default="fake", choices=["fake"])
    rp.add_argument("--model", default="stub")
    rp.add_argument("--block-size", type=int, default=16)
    rp.add_argument("--kv-blocks", type=int)
    rp.add_argument("--cache-blocks", type=int)
    rp.add_argument("--evict", default="lru", choices=["lru", "none"])
    rp.add_argument("--timing", default="closed", choices=["closed"])
    rp.add_argument("--concurrency", type=int, default=1, choices=[1])
    a = ap.parse_args(argv)
    lines = list(read_jsonl(Path(a.trace)))
    rows = replay(lines, block_size=a.block_size, cache_blocks=a.cache_blocks, evict=a.evict)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if a.summary:
        config = {k: v for k, v in vars(a).items() if k not in ("cmd", "summary")}
        summary = {
            "schema": "slipstream.replay/v1",
            "engine": "cachetrace-stub",
            "config": config,
            "calls": len(rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "cached_tokens": sum(r["cached_tokens"] for r in rows),
            "computed_tokens": sum(r["computed_tokens"] for r in rows),
            "provisional": True,
        }
        Path(a.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
