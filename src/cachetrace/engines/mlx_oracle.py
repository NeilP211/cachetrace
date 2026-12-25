"""mlx-lm 0.32.2 as an interim engine oracle, and ``MlxLmTrieModel``, which predicts it.

The oracle drives ``mlx_lm.models.cache.LRUPromptCache`` as a library with token ids, one call
at a time in trace order (closed loop, concurrency 1). Per call (``oracle_call``):

1. ``cache, rest = lru.fetch_nearest_cache(MODEL_KEY, prompt)``; a new cache when none matched.
2. If ``rest`` is empty (the prompt equals a stored key) the cache is trimmed by one token and
   the last prompt token is run again, because the first output token needs logits. mlx-lm's own
   server would pass an empty prompt here; this is the oracle's rule.
3. Prefill as ``mlx_lm.generate.generate_step`` does: ``rest[:-1]`` in chunks of
   ``prefill_step`` tokens, evaluating only the cache state, then the last token with its logits.
   The TTFT timer stops after ``mx.eval`` of those logits (MLX is lazy).
4. Teacher forcing: the forced output ids run as one more chunk, so the cache covers prompt plus
   output.
5. ``lru.insert_cache(MODEL_KEY, prompt + output, cache)``.

With the cache off (``lru=None``) steps 1, 2 and 5 are skipped and every call runs its whole
prompt in a new cache. ``ttft_s`` starts after the lookup of step 1; the lookup, which copies the
stored cache, is timed apart as ``fetch_s``.

``MlxLmTrieModel`` predicts the cached token count of every call from the trace alone, by the
rules read from the pinned source (listed in docs/engines.md): the same trie search (exact,
longest stored prefix of length at least 2, shortest stored extension of the longest walked
path), a longer entry used only when its common prefix beats the stored prefix and trimmed to
``min(len(prompt) - 1, common prefix)``, insertion that drops stored strict prefixes of the new
key, then eviction of the oldest inserted entry while there are more than ``max_size`` entries
(once) and while the bytes exceed ``max_bytes``. A fetch never refreshes an entry's position.
Entry bytes follow ``KVCache``'s allocation in steps of 256 tokens, so the model tracks
(allocated, offset) per entry through deep copies, trims and the oracle's update schedule.

The negative-control knobs perturb one rule each: ``block_size`` floors the cached count to a
multiple, ``cache_output=False`` stores the prompt without the output, ``min_prefill=0`` lets a
call reuse its whole prompt, ``scope="session"`` keeps one trie per session.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL_KEY = "qwen3_0_6b_4bit"
VALUE = "__value__"
# Freed buffers MLX may keep for reuse during a call. Without a limit a 12,000-token prefill, whose
# cache is reallocated every chunk, held 2 GB of them on top of the live arrays.
BUFFER_CACHE_BYTES = 256_000_000


@dataclass(frozen=True)
class TrieConfig:
    max_size: int = 10
    max_bytes: int = 1 << 63
    prefill_step: int = 512
    alloc_step: int = 256  # KVCache.step
    bytes_per_token: int = 114_688  # per allocated token over all layers, keys and values
    block_size: int = 1
    min_prefill: int = 1
    cache_output: bool = True
    scope: str = "global"


@dataclass
class _Entry:
    alloc: int
    offset: int
    nbytes: int


class _KV:
    """Allocation arithmetic of ``mlx_lm.models.cache.KVCache`` (offset and allocated length)."""

    def __init__(self, step: int, alloc: int = 0, offset: int = 0) -> None:
        self.step, self.alloc, self.offset = step, alloc, offset

    def update(self, n: int) -> None:
        if n <= 0:
            return
        prev = self.offset
        if self.alloc == 0 or prev + n > self.alloc:
            grow = (self.step + n - 1) // self.step * self.step
            if self.alloc == 0:
                self.alloc = grow
            else:
                if prev % self.step != 0:
                    self.alloc = prev
                self.alloc += grow
        self.offset += n

    def trim(self, n: int) -> None:
        self.offset -= min(self.offset, n)


class MlxLmTrieModel:
    def __init__(self, config: TrieConfig | None = None) -> None:
        self.cfg = config or TrieConfig()
        self.tries: dict[str, dict] = {}
        self.lru: deque[tuple[str, tuple[int, ...]]] = deque()
        self.n_bytes = 0

    # -- trie (same search as mlx_lm.models.cache.PromptTrie)
    def _add(self, ns: str, tokens: tuple[int, ...], value: _Entry) -> _Entry | None:
        cur = self.tries.setdefault(ns, {})
        for t in tokens:
            cur = cur.setdefault(t, {})
        prev = cur.get(VALUE)
        cur[VALUE] = value
        return prev

    def _get(self, ns: str, tokens: tuple[int, ...]) -> _Entry:
        cur = self.tries[ns]
        for t in tokens:
            cur = cur[t]
        return cur[VALUE]

    def _pop(self, ns: str, tokens: tuple[int, ...]) -> _Entry:
        path = [self.tries[ns]]
        for t in tokens:
            path.append(path[-1][t])
        value = path[-1].pop(VALUE)
        for i in range(len(tokens), 0, -1):
            if len(path[i]) > 0:
                break
            del path[i - 1][tokens[i - 1]]
        return value

    def _pop_prefixes(self, ns: str, tokens: tuple[int, ...]) -> list[tuple[int, _Entry]]:
        out = []
        cur = self.tries[ns]
        for i, t in enumerate(tokens):
            if VALUE in cur:
                out.append((i, cur.pop(VALUE)))
            cur = cur[t]
        return out

    def _search(self, ns: str, tokens: tuple[int, ...]):
        """(exact, shorter, longer, common_prefix) as PromptTrie.search returns them."""
        if ns not in self.tries:
            return None, None, None, 0
        cur = self.tries[ns]
        if not tokens and VALUE in cur:
            return (), None, None, 0
        last, index = -1, 0
        while index < len(tokens) and tokens[index] in cur:
            cur = cur[tokens[index]]
            if VALUE in cur:
                last = index
            index += 1
        if last == len(tokens) - 1 >= 0:
            return tokens, None, None, 0
        shorter = tokens[: last + 1] if last > 0 else None
        longer = None
        if index > 0:
            best = None
            stack = [(cur, [])]
            while stack:
                node, extra = stack.pop()
                if VALUE in node:
                    if best is None or len(extra) < len(best):
                        best = extra
                elif best is None or len(extra) < len(best):
                    for t in node:
                        if t != VALUE:
                            stack.append((node[t], extra + [t]))
            longer = tokens[:index] + tuple(best)
        return None, shorter, longer, index

    # -- one call
    def call(self, session: str, prompt: Iterable[int], output: Iterable[int]) -> dict:
        cfg = self.cfg
        tokens = tuple(int(x) for x in prompt)
        out = tuple(int(x) for x in output)
        ns = session if cfg.scope == "session" else MODEL_KEY
        n = len(tokens)
        exact, shorter, longer, common = self._search(ns, tokens)
        short_len = len(shorter) if shorter is not None else 0
        if exact is not None:
            e = self._get(ns, exact)
            kv = _KV(cfg.alloc_step, e.alloc, e.offset)
            reuse = n
        elif longer is not None and common > short_len:
            e = self._get(ns, longer)
            kv = _KV(cfg.alloc_step, e.alloc, e.offset)
            reuse = min(n - cfg.min_prefill, common)
            kv.trim(len(longer) - reuse)
        elif short_len > 0:
            e = self._get(ns, shorter)
            kv = _KV(cfg.alloc_step, e.alloc, e.offset)
            reuse = short_len
        else:
            kv = _KV(cfg.alloc_step)
            reuse = 0
        if reuse > n - cfg.min_prefill:
            kv.trim(reuse - (n - cfg.min_prefill))
            reuse = n - cfg.min_prefill
        if cfg.block_size > 1:
            floored = reuse // cfg.block_size * cfg.block_size
            kv.trim(reuse - floored)
            reuse = floored
        rest = n - reuse
        for a in range(0, max(rest - 1, 0), cfg.prefill_step):
            kv.update(min(cfg.prefill_step, rest - 1 - a))
        kv.update(1 if rest else 0)
        kv.update(len(out))
        key = tokens + out
        if not cfg.cache_output:
            kv.trim(len(out))
            key = tokens
        entry = _Entry(kv.alloc, kv.offset, kv.alloc * cfg.bytes_per_token)
        self._insert(ns, key, entry)
        return {"cached": reuse, "computed": rest, "nbytes": entry.nbytes}

    def _insert(self, ns: str, key: tuple[int, ...], entry: _Entry) -> None:
        self.n_bytes += entry.nbytes
        prev = self._add(ns, key, entry)
        if prev is not None:
            self.n_bytes -= prev.nbytes
            self.lru.remove((ns, key))
        self.lru.append((ns, key))
        for plen, e in self._pop_prefixes(ns, key):
            self.n_bytes -= e.nbytes
            self.lru.remove((ns, key[:plen]))
        if len(self.lru) > self.cfg.max_size:
            self._evict()
        while self.n_bytes > self.cfg.max_bytes:
            self._evict()

    def _evict(self) -> None:
        ns, key = self.lru.popleft()
        self.n_bytes -= self._pop(ns, key).nbytes


def predict(lines: Iterable[dict], config: TrieConfig | None = None) -> list[dict]:
    m = MlxLmTrieModel(config)
    return [
        m.call(ln["session_id"], ln["prompt_token_ids"], ln.get("output_token_ids") or [])
        for ln in lines
    ]


# ---------------------------------------------------------------- the oracle


def oracle_call(
    lru,
    tokens: list[int],
    output: list[int],
    *,
    make_cache: Callable[[], list],
    forward: Callable[[list[int], list, bool], None],
    trim: Callable[[list, int], int],
    prefill_step: int,
    model_key: str = MODEL_KEY,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """One call through ``LRUPromptCache`` (module docstring). ``forward(ids, cache, logits)``
    runs the model on ``ids`` and evaluates the cache state, plus the last logits if asked."""
    t_fetch = clock()
    cache, rest = (None, tokens) if lru is None else lru.fetch_nearest_cache(model_key, tokens)
    if cache is None:
        cache = make_cache()
    rest = list(rest)
    if not rest:
        trim(cache, 1)
        rest = tokens[-1:]
    cached = len(tokens) - len(rest)
    t0 = clock()
    for a in range(0, len(rest) - 1, prefill_step):
        forward(rest[a : min(a + prefill_step, len(rest) - 1)], cache, False)
    forward(rest[-1:], cache, True)
    ttft = clock() - t0
    if output:
        forward(list(output), cache, False)
    total = clock() - t0
    nbytes = sum(c.nbytes for c in cache)
    if lru is not None:
        lru.insert_cache(model_key, list(tokens) + list(output), cache)
    return {
        "cached": cached,
        "computed": len(rest),
        "fetch_s": t0 - t_fetch,
        "ttft_s": ttft,
        "total_s": total,
        "nbytes": nbytes,
        "lru_bytes": 0 if lru is None else lru.nbytes,
        "lru_entries": 0 if lru is None else len(lru),
    }


def kv_bytes_per_token(model_dir: Path) -> int:
    """Keys and values of every layer for one token, from the model's config.json (bfloat16)."""
    cfg = json.loads((model_dir / "config.json").read_text())
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * head_dim * 2 * 2


def run_mlx(
    lines: list[dict],
    model_dir: Path,
    *,
    max_size: int,
    max_bytes: int,
    prefill_step: int,
    echo: Callable[[str], None] = print,
    limit_sessions: int | None = None,
    cache: bool = True,
    on_call: Callable[[int], None] | None = None,
) -> tuple[list[dict], dict]:
    """Replay ``lines`` through mlx-lm. Returns (report rows in slipstream's schema, summary).
    ``on_call`` is told the number of finished calls after each one."""
    import mlx.core as mx
    from mlx_lm.models.cache import LRUPromptCache, make_prompt_cache, trim_prompt_cache
    from mlx_lm.utils import load_model

    if limit_sessions is not None:
        keep, seen = [], []
        for ln in lines:
            if ln["session_id"] not in seen:
                seen.append(ln["session_id"])
            if len(seen) <= limit_sessions:
                keep.append(ln)
        lines = keep
    mx.set_cache_limit(BUFFER_CACHE_BYTES)
    mx.reset_peak_memory()
    model, _config = load_model(model_dir)
    lru = LRUPromptCache(max_size=max_size, max_bytes=max_bytes) if cache else None

    def forward(ids: list[int], cache: list, logits: bool) -> None:
        out = model(mx.array(ids)[None], cache=cache)
        if logits:
            mx.eval(out[:, -1, :], [c.state for c in cache])
        else:
            mx.eval([c.state for c in cache])

    rows = []
    t_start = time.perf_counter()
    for i, ln in enumerate(lines):
        t_rel = time.perf_counter() - t_start
        r = oracle_call(
            lru,
            [int(x) for x in ln["prompt_token_ids"]],
            [int(x) for x in ln.get("output_token_ids") or []][: ln["max_new_tokens"]],
            make_cache=lambda: make_prompt_cache(model),
            forward=forward,
            trim=trim_prompt_cache,
            prefill_step=prefill_step,
        )
        mx.clear_cache()
        rows.append(
            {
                "call_id": ln.get("call_id", f"L{i}"),
                "session_id": ln["session_id"],
                "prompt_tokens": len(ln["prompt_token_ids"]),
                "cached_tokens": r["cached"],
                "computed_tokens": r["computed"],
                "output_tokens": len(ln.get("output_token_ids") or []),
                "arrival_s": t_rel,
                "queue_s": 0.0,
                "fetch_s": r["fetch_s"],
                "ttft_s": r["ttft_s"],
                "total_s": r["total_s"],
                "finish_reason": "forced",
                "preemptions": 0,
                "recomputed_tokens": 0,
                "error": None,
                "simulated": False,
                "entry_nbytes": r["nbytes"],
                "lru_bytes": r["lru_bytes"],
                "lru_entries": r["lru_entries"],
            }
        )
        if on_call is not None:
            on_call(i + 1)
        if (i + 1) % 100 == 0:
            el = time.perf_counter() - t_start
            echo(
                f"calls {i + 1}/{len(lines)} elapsed_s {el:.0f} mlx peak "
                f"{mx.get_peak_memory() / 1e9:.2f} GB PROVISIONAL"
            )
    wall = time.perf_counter() - t_start
    config = TrieConfig(
        max_size=max_size,
        max_bytes=max_bytes,
        prefill_step=prefill_step,
        bytes_per_token=kv_bytes_per_token(model_dir),
    )
    summary = {
        "engine": "mlx-lm",
        "mlx_lm_version": _version("mlx-lm"),
        "mlx_version": _version("mlx"),
        "model_dir_name": model_dir.name,
        "config": asdict(config),
        "cache": "on" if cache else "off",
        "mlx_buffer_cache_limit_bytes": BUFFER_CACHE_BYTES,
        "calls": len(rows),
        "sessions": len({r["session_id"] for r in rows}),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "cached_tokens": sum(r["cached_tokens"] for r in rows),
        "computed_tokens": sum(r["computed_tokens"] for r in rows),
        "wall_s": wall,
        "mlx_peak_memory_bytes": int(mx.get_peak_memory()),
        "provisional": True,
    }
    return rows, summary


def _version(dist: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist)
    except PackageNotFoundError:
        return None


def trie_config_from_summary(summary: dict, **overrides) -> TrieConfig:
    cfg = dict(summary["config"])
    cfg.update(overrides)
    return TrieConfig(**cfg)
