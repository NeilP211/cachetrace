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

(default prefix `uv run --no-sync slipstream`, which leaves that directory's environment as it is) in the directory given by `--slipstream-dir` or
`CACHETRACE_SLIPSTREAM_DIR`, and maps each report line to (session, call id, prompt, cached,
prefill = `computed_tokens`, ttft, total, preemptions). Calls with `preemptions > 0` are left out
of the token check and counted. The tests run the adapter against the stub's command line.
slipstream's section 9 was re-read on 2026-12-19: simulated mode now arrives with slipstream:M6
and the real engine with slipstream:M10 (the design named M3 and M5); `--model` is optional, the
report gained `arrival_s` and `error`; the keys cachetrace writes and reads are unchanged. Re-read
on 2026-12-25 against the finished engine: the summary's config echo is compared with the command
line after every run, and `models.toml` must pin the same `tokenizer.json` sha256 as cachetrace's
`qwen3`. slipstream writes its report only at the end, so with `--progress` the same command line runs
through `engines/slipstream_driver.py`, which wraps `Engine.step` to append a line per finished call.

### Rules of the `slipstream` profile, as confirmed on dev

- Lookup limit `(prompt - 1) // 16` blocks, full blocks only, a block is shared once its call has
  committed it, `lru` stamps at release with the deepest block first out.
- The last output token is sampled or forced and never run, so the cache covers prompt plus output
  minus one token (`output_tail = 1`).
- Cached and running blocks share one pool (`pool_blocks`, the run's `--kv-blocks`): a call takes the
  blocks it will fill, a partial last one included, and evicts the least recently used cached blocks when
  the pool is full. `--cache-blocks` caps the unreferenced cached blocks on top of that.
- Not modelled: queueing and preemption (calls with preemptions are left out and counted) and the
  private second copy of a prompt's last block when the whole prompt is cached.

The last output token and the pool were found on the dev split (`docs/deviations.md`, 7). With them the
simulated runner agrees on 493 of 493 calls (cut 6,000; pools of 400 to 32,768 blocks, with and
without a cap) and on 1,948 of 1,948 calls (cut 12,000, pool 832).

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
   (slipstream's cache ends one token earlier.)
5. `insert_cache(model_key, prompt + output, cache)`; `mx.clear_cache()` after every call.

`--cache off` skips steps 1, 2 and 5. `ttft_s` starts after the lookup; the lookup, which copies the
stored cache, is timed apart as `fetch_s`. slipstream's `ttft_s` includes its lookup and `queue_s`. MLX may
keep at most 256 MB of freed buffers (`BUFFER_CACHE_BYTES`): without the limit a 12,000-token prompt
took 5.43 GB of process memory, with it 3.82 GB.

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

## Quiet run

`replay-quiet` (`engines/quiet.py`) does every engine run behind the reported numbers. The choices below
were fixed on the dev split on 2026-12-25, before any engine ran on the main split, and do not
change after the main run starts (a start with other settings is refused).

Sizes (`quiet.Settings`):

| Setting | Value | Why |
|---|---|---|
| RS1 | cut 12,000, 2,000,000 new prompt tokens, seed 20261214 | registered |
| slipstream pool | 832 blocks, no cap on cached blocks | the longest call takes 751 blocks; 3.74 GB of process memory against a limit of 4 GB. 1,008 blocks took 4.18 GB and 1,504 took 4.90 GB, so a pool that covers a useful cap plus the longest call does not fit, and evictions are predicted from the pool instead |
| mlx-lm cache | 10 entries, 1,500,000,000 bytes | an entry of 12,008 tokens takes at most 1.44 GB, so a call at the cut is not evicted as it is stored; 3.82 GB of process memory |
| Timing subset | whole RS1 sessions in seeded random order until 1,000,000 prompt tokens | registered size; a random order because a redraw puts the elision cell first |

RS2, where the plan left choices open:

- Sessions: the first 64 RS1 sessions, in a seeded random order, that keep at least 2 calls at the RS2 cut.
- Cut 4,000: of the cuts tried on dev (1,500, 2,000, 2,500, 3,000, 4,000, 6,000) the largest whose
  working set fits the pool, so that the run without a cap is not capped by the pool below W. On dev W is
  10,845 tokens (678 blocks).
- Arrival times: the fleet simulator's synthetic timing (service times from new tokens, gaps drawn from
  the recorded mini-swe-agent gaps of the dev split, capped at 60 s), Poisson session starts for 8 sessions
  at a time, all stretched by one factor so that the new tokens at 600 per second fill half of the span.
- W: time average of the summed live context lengths of that schedule (`sim.fleet.working_set`). Limits:
  no cap, 0.5 W and 0.25 W as `--cache-blocks`, all with the 832-block pool.
- Bracket: `publish="done"` and `publish="arrive"` simulated on the run's own admission and finish times. A
  call is inside if its cached tokens lie between the two predictions.

Timing: per engine cache off, on, off, on, off, on; per call the median of 3; the first session is
warmup. The registered fit is `ttft = a + b * prefill` on the cache-on runs, where prefill and prompt
length differ; fits on the cache-off runs and on both together are printed as exploratory. The predicted
saving of a held-out call is `b` times its cached tokens, against median off minus median on.

Load gate: the 1-minute load average must be at most 2.0 before each timed run; above it the job waits
in steps of 30 s for up to 3 hours, then stops and can be resumed. The reading after the run is recorded;
a run that ends above 2.0 is repeated at most twice. Runs that only count tokens are not gated. An
engine that finishes no call for 600 s is killed and the job stops.

`provisional: false` is written only by `replay-quiet build` for the main split, and only if every timed
run passed its gate, no time is simulated, every run had nice 0 and slipstream's commit did not change
(amended on 2026-12-26, before the result was built: slipstream's timed runs must share one commit; the
runs that only count tokens may have another one if the engine's source is identical, see
`docs/deviations.md`, 9). F8, T5 and the claims check read these flags.

```
uv run cachetrace replay-export --set rs1 --split main --cut 12000 --token-budget 2000000
uv run cachetrace replay-export --set rs2 --split main
uv run --extra engine cachetrace replay-quiet launch --split main --slipstream-dir DIR
uv run cachetrace replay-quiet status --split main      # last line: complete
uv run cachetrace replay-quiet stop --split main        # launch again to resume
pmset -g log | grep Using > ~/.cache/cachetrace/replay/quiet-main/power.log   # power source over time
uv run cachetrace replay-quiet build --split main --slipstream-dir DIR   # results/main/e7_replay.json
```

`--split dev` is a rehearsal of the same path on small sets (250,000 prompt tokens of RS1, a timing subset
of 60,000 prompt tokens cut at 2,500, 12 RS2 sessions) and always stays provisional.

The rehearsal of 2026-12-25 (`results/dev/e7_replay.json`, shared machine, load gate set to 8) did all 17 runs:
both engines agreed with the simulator on all 46 RS1 calls. Its set is too small for every negative control
to disagree, which is why its build exits with an error. The engine processes used 0.04 to 0.33 CPU
seconds per second (`cpu_s` over `wall_s` of each run), so an engine does not by itself push the load
after a run above 2.0, and the reading after a run stays part of the gate.

### The main run of 2026-12-25

All 17 runs are in `results/main/e7_replay.json` (`"provisional": false`). What a reader of the timing
needs to know:

- Power source. The six mlx-lm timed runs ran on battery, the six slipstream timed runs on AC. The two
  engines also ran one after the other, not interleaved, and mlx-lm's TTFT leaves out the cache lookup.
  So a difference between the engines in TTFT or in the slope `b` is not a like-for-like comparison and none
  is claimed. The token counts cannot depend on power. Cache off against on, the fits and the saving
  ratio each use the runs of one engine only, which all had the same source.
- How the source is known. `power_readings` holds the lines of `pmset -g log` around the timed runs: battery
  at 15:40, 15:43 (97%) and 16:39 (60%), AC at 17:11 (40%). There is no reading between the last two, and
  mlx-lm's last two kept runs (16:45 to 17:03 and 17:06 to 17:08) fall in that gap. The charge fell by
  0.65 points per minute from 15:43 to 16:39; at that rate it would have been 41% when the last mlx-lm
  run ended, and the AC reading three minutes later says 40%. That fits a charger attached after the run;
  whole percentages cannot place it to the minute. The kept slipstream runs start at 17:27. Low Power Mode was off for both sources when checked the day after, and the log shows no sleep
  during the timed runs.
- Load. The 1-minute load average was at most 1.94 before and 1.98 after every kept timed run. Four runs
  were repeated once because an earlier attempt ended above 2.0 (mlx-lm on 1, off 3 and on 3, slipstream
  off 1); the gate then waited 30 to 150 s. The Mac was in light use.
- Runs that only count tokens are not gated. mlx-lm's RS1 run was stopped and started again from its
  first call three hours later (load 3.02 before it), and other programs ran beside the last five runs.
- slipstream's commit changed between its timed runs and its token runs; the engine source is the same in both
  (`slipstream_source`).
- Coverage. Of 48 RS1 cells, 6 have no call because every drawn first prompt is over the cut of 12,000
  tokens: 4 of 5 Exgentic Claude Code cells, one `openai_solo` and one shortlisting cell. The SWE-agent
  elision cell has 227 calls and 175 prefix breaks. No cut above 12,000 was run.
- RS2. With a cache limit or a full pool the two predictions are not strict bounds: what an earlier
  publish time keeps, an eviction can take away. Calls outside the bracket are counted, not explained.

### Timing follow-up

A repeat of the 12 timed runs on AC with the machine idle, designed after the registered result was
known: `docs/followup_timing.md`. It has its own run folder and result
(`results/main/e7_followup_timing.json`, `"follow_up": true`) and changes no registered number or verdict.
slipstream runs from a checkout of the commit of the registered timed runs, in
`~/.cache/cachetrace/replay/followup-slipstream/`.

```
uv run --extra engine python -m cachetrace.engines.followup launch --slipstream-dir DIR   # also resumes
uv run --extra engine python -m cachetrace.engines.followup status    # last line when done: complete
uv run --extra engine python -m cachetrace.engines.followup stop
uv run --extra engine python -m cachetrace.engines.followup build
```

The pass ran on 2026-12-26 from 17:32 to 20:07 (times in UTC-5). The registered verdict stands: the timing part of
H5 failed. Every number below that is not in a "registered" column is a follow-up number.

**Result: the fit does not meet the criterion in the follow-up, on either engine.** Both held-out R^2 values are
below 0.95 and below the kill line of 0.8 again, so TTFT is not predictable from prefill tokens alone on this
hardware. Both beat the prompt-length baseline. The power split and the light use do not explain the
registered failure (the design's wording for this outcome; its limits are listed below the table).

| | mlx-lm registered | mlx-lm follow-up | slipstream registered | slipstream follow-up |
|---|---|---|---|---|
| Held-out R^2, prefill tokens | 0.7978 | 0.7959 | 0.7597 | 0.7533 |
| Held-out MAPE | 0.2561 | 0.2584 | 0.3150 | 0.3203 |
| Baseline R^2, prompt tokens | 0.0225 | 0.0216 | 0.0361 | 0.0395 |
| Slope, ms per token | 0.9606 | 1.1206 | 0.9568 | 1.0196 |
| Predicted over measured saving | 0.9709 | 0.9884 | 1.0234 | 0.9962 |
| Median spread of 3 repetitions, cache off | 0.0434 | 0.0989 | 0.0288 | 0.0416 |
| Median spread of 3 repetitions, cache on | 0.0113 | 0.0728 | 0.0253 | 0.1566 |
| Median TTFT over registered, cache off | 1 | 1.1314 | 1 | 1.0885 |
| Median TTFT over registered, cache on | 1 | 1.1137 | 1 | 1.0650 |

Same calls, same split (90 calls to fit, 46 from 3 sessions held out), same code. Prefill tokens equal the
registered ones on every call.

What limits this result:

- The follow-up was on one power source but it was not a steadier measurement. The repetitions of a call differ
  more than in the registered run, most of all with the cache on, and the median call was slower on both engines.
  The cause was not found. slipstream was on AC both times, so battery against AC does not explain its
  slowdown. R^2 moved by less than 0.01 all the same.
- The Mac was not untouched. There was input during three runs, and during mlx-lm off 2 the power log shows a
  browser holding a video wake lock for 49 s in total between 18:12 and 18:16. Load stayed inside the gate, so by the
  design these runs count and are not repeated.
- It is the same 152 calls again. It says nothing about other prompts, and one more pass cannot tell power
  source, use and chance apart.

Conditions of the kept runs, from the direct readings before and after each run and the power log:

| Run | Start | Power | Lid | Sleep, wake or lid events | Load before, after | Input | Attempts |
|---|---|---|---|---|---|---|---|
| mlx off-1 | 17:50 | AC | open | none | 1.99, 1.12 | no | 2 |
| mlx on-1 | 18:08 | AC | open | none | 1.12, 1.46 | no | 1 |
| mlx off-2 | 18:11 | AC | open | none | 1.46, 1.59 | yes | 1 |
| mlx on-2 | 18:31 | AC | open | none | 1.59, 1.25 | no | 1 |
| mlx off-3 | 18:34 | AC | open | none | 1.25, 0.98 | yes | 1 |
| mlx on-3 | 18:55 | AC | open | none | 1.06, 1.12 | no | 1 |
| slipstream off-1 | 18:57 | AC | open | none | 1.12, 1.58 | no | 1 |
| slipstream on-1 | 19:16 | AC | open | none | 1.58, 1.53 | yes | 1 |
| slipstream off-2 | 19:19 | AC | open | none | 1.65, 1.54 | no | 1 |
| slipstream on-2 | 19:43 | AC | open | none | 1.96, 1.18 | no | 2 |
| slipstream off-3 | 19:46 | AC | open | none | 1.17, 0.81 | no | 1 |
| slipstream on-3 | 20:04 | AC | open | none | 0.81, 1.09 | no | 1 |

Low Power Mode was off and the charge 100% before and after every run. The power log names the source only now and
then: its last line before the runs is at 17:28 and the next one at 20:12, both AC, with none in between, so
inside a run the source rests on the direct readings on both sides of it. The log has no sleep, wake or lid line
from 17:28 to 20:12, and the kernel's last sleep before the check on 12-27 was on 12-25 (`sysctl kern.sleeptime`).
Two attempts were repeated because the load after them was above 2.0: mlx-lm off 1 (2.37) and slipstream on 2
(3.53). No run is marked.

## Commands

```
uv run cachetrace replay-export --set rs1 --split dev --cut 6000 --token-budget 400000 \
    --out ~/.cache/cachetrace/replay/rs1_dev.jsonl.gz
uv run --extra engine cachetrace replay-run --engine mlx --trace ~/.cache/cachetrace/replay/rs1_dev.jsonl.gz
uv run cachetrace replay-compare --engine mlx --negative-controls
uv run python figures/f8_engine.py --split dev --engine mlx
```

`replay-run` writes `<trace>.<name>.report.jsonl` and `<trace>.<name>.summary.json` next to the
trace. The name keeps runs apart: `mlx`, `stub`, `slipstream-fake`, `slipstream-mlx`, with `-off` for a
cache-off run, `-cap<blocks>` for RS2 and `-pilotN` for the first N sessions only. `replay-compare`
writes `results/<split>/e7_replay_<name>.json` with the
token check, mismatch classes, the entry-bytes check (mlx), negative controls, the timing fit
(`provisional: true`) and compact per-call columns for F8.
