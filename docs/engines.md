# Engines (E7)

E7 replays real agent prompts on engines and checks, call by call, that the engine's cached
token count equals the prediction for that engine. Token counts are deterministic; every timing
number measured on a shared machine is PROVISIONAL.

## Replay traces

`cachetrace replay-export` writes one model call per line in slipstream's input schema
`slipstream.replay/v1` (slipstream owns the schema; cachetrace only writes it). Keys written:

| Key | Value |
|---|---|
| `session_id` | `<dataset>-<blake2b-64 of dataset:traj_id>`, stable across exports |
| `call_id` | `<session_id>:<call index in the trajectory>` |
| `prompt_token_ids` | `chatml_generic` render, `qwen3` token ids (the replay model's tokenizer file, same sha256) |
| `max_new_tokens` | 8 |
| `tokenizer` | `Qwen/Qwen3-0.6B` |
| `output_token_ids` | first 8 tokens of the assistant turn the call produced, as rendered (body then `<|im_end|>`), for teacher forcing |

No header line and no `arrival_s` (RS1 is closed loop). Every written line is checked against
the key table (`engines/replay_format.validate_line`). cachetrace's own metadata goes to
`<trace>.meta.json`: set, split, seed, cut, token budget, renderer options, tokenizer sha256, calls
and tokens per cell, the D3 elision-cell rule, and the trajectory id behind every session.

RS1 selection rules (draw order, cut, budget in new prompt tokens, elision-cell redraw) are
stated in the docstring of `src/cachetrace/engines/replay_format.py`. Two rules there are
choices this repository makes: a session also ends before the first call whose output is
unknown (teacher forcing needs it), and "new prompt tokens" of a call are its prompt minus the
longest common prefix with an earlier call of its session taken as prompt plus forced output.

## Stub engine (`engines/stub.py`)

Reads replay lines and writes slipstream's report schema with token columns from
`sim/reference.py` under the `slipstream` profile (`--block-size`, `--cache-blocks`,
`--evict lru|none`). Closed timing, concurrency 1; times come from the fleet simulator's
synthetic service model and `simulated` is true. It tests the format and the adapter and is never
evidence that an engine agrees with the simulator. It also runs as a stand-in for the
`slipstream replay` command line: `python -m cachetrace.engines.stub replay --trace ... --out ...`.

## slipstream adapter (`engines/slipstream.py`)

Writes the trace as plain JSONL, runs

```
slipstream replay --trace IN --out REPORT --summary SUMMARY --runner fake|mlx --model qwen3-0.6b
    --block-size 16 [--kv-blocks N] [--cache-blocks M] --evict lru|none --timing closed --concurrency 1
```

(default prefix `uv run slipstream`) in the directory given by `--slipstream-dir` or
`CACHETRACE_SLIPSTREAM_DIR`, and maps each report line to (session, call id, prompt, cached,
prefill = `computed_tokens`, ttft, total, preemptions). Calls with `preemptions > 0` are left out
of the token check and counted. The tests run the adapter against the stub's command line.
slipstream's section 9 was re-read on 2026-12-19: simulated mode now arrives with slipstream:M6
and the real engine with slipstream:M10 (the design named M3 and M5); `--model` is optional, the
report gained `arrival_s` and `error`; the keys cachetrace writes and reads are unchanged.

## mlx-lm oracle (`engines/mlx_oracle.py`)

mlx-lm 0.32.2 (`uv sync --extra engine`), model `mlx-community/Qwen3-0.6B-4bit` at revision
`73e3e38d981303bc594367cd910ea6eb48349da8` (`cachetrace fetch-model`, files under
`~/.cache/cachetrace/models/qwen3_0_6b_4bit/`). The oracle uses
`mlx_lm.models.cache.LRUPromptCache` as a library with token ids, one call at a time in trace
order:

1. `cache, rest = fetch_nearest_cache(model_key, prompt)`; a fresh `make_prompt_cache(model)` when
   nothing matched.
2. If `rest` is empty (the prompt equals a stored key), trim the cache by one token and run the
   last prompt token again: the first output token needs logits. (mlx-lm's server would pass an
   empty prompt; this is the oracle's rule.)
3. Prefill like `generate_step`: `rest[:-1]` in chunks of `prefill_step` (512) tokens with only the
   cache state evaluated, then the last token; the TTFT timer stops after `mx.eval` of its logits.
4. Teacher forcing: the forced output ids run as one chunk, so the cache covers prompt plus output.
5. `insert_cache(model_key, prompt + output, cache)`; `mx.clear_cache()` after every call.

Report lines use slipstream's report schema plus `entry_nbytes`, `lru_bytes` and `lru_entries`.

### MlxLmTrieModel: rules read from the pinned source

Read from `mlx_lm/models/cache.py` of the installed 0.32.2 wheel (`PromptTrie`,
`LRUPromptCache`, `KVCache`):

- Search walks the stored keys' trie along the prompt. Exact match: the stored key equals the
  prompt. Shorter: the longest stored key that is a prefix of the prompt, counted only if it has
  at least 2 tokens. Common prefix: how far the walk went. Longer: the shortest stored key below
  the walk's end (depth-first, first found among equal lengths).
- Fetch: exact match returns a deep copy and no tokens to run. A longer key is used only if its
  common prefix is larger than the shorter key's length, and is trimmed to
  `min(len(prompt) - 1, common prefix)`. Otherwise the shorter key is used untrimmed. A fetch
  never moves an entry in the eviction order.
- Insert: replaces an equal key (which moves it to the end of the order), removes every stored
  key that is a strict prefix of the new one, then evicts the oldest inserted entry once if there
  are more than `max_size` entries, and keeps evicting the oldest while the stored bytes exceed
  `max_bytes` (the new entry itself can go).
- Entry bytes are `KVCache.nbytes`: allocated length times bytes per token. Allocation grows in
  steps of 256 tokens: an update of `k` tokens that does not fit allocates
  `ceil(k / 256) * 256` more, after first cutting the allocation to the offset when the offset is
  not a multiple of 256. Trims change only the offset; deep copies keep both. Bytes per allocated
  token come from `config.json`: layers x KV heads x head dim x 2 (keys, values) x 2 bytes
  (bfloat16), 114,688 for this model.

The model mirrors the oracle's update schedule (prefill chunks, last token, output chunk), so it
predicts both the cached count and the entry bytes of every call; `replay-compare` checks both.
`tests/test_mlx_oracle.py` drives mlx-lm's own `LRUPromptCache` and `KVCache` (tiny arrays,
allocation step 4) through `oracle_call` on generated histories and requires equal cached counts,
entry bytes, stored bytes and entry counts (local only: CI has no MLX).

### Negative controls

Each perturbs one rule of the prediction and must disagree with the engine on at least one call
of the same replay: block size 32 (cached counts floored to multiples of 32), `cache_output=False`
(keys without the output), `min_prefill=0` (a call may reuse its whole prompt), and
`scope="session"` (one trie per session, no cross-session hits). For slipstream and the stub the
same four perturb the `slipstream` simulator profile.

## Commands

```
uv run cachetrace replay-export --set rs1 --split dev --cut 6000 --token-budget 400000 \
    --out ~/.cache/cachetrace/replay/rs1_dev.jsonl.gz
uv run --extra engine cachetrace replay-run --engine mlx --trace ~/.cache/cachetrace/replay/rs1_dev.jsonl.gz
uv run cachetrace replay-compare --engine mlx --negative-controls
uv run python figures/f8_engine.py --split dev --engine mlx
```

`replay-run` writes `<trace>.<engine>.report.jsonl` and `<trace>.<engine>.summary.json` next to
the trace (`--pilot-sessions N` replays the first N sessions only, under the tag
`<engine>-pilotN`). `replay-compare` writes `results/<split>/e7_replay_<engine>.json` with the
token check, mismatch classes, the entry-bytes check (mlx), negative controls, the timing fit
(`provisional: true`) and compact per-call columns for F8.
