# Experiments

How each experiment works, its commands and its checks. Results are summarized in the README; every
main-split number with its evidence is in `paper/claims.md`. Commands run from the repository root.
Each analysis takes `--split dev` or `--split main`; numbers quoted below are from the dev split
unless they say otherwise.

First fetch the data the experiment needs (`docs/datasets.md` has sources, sizes and licenses):

```
uv sync
uv run cachetrace fetch-tokenizer all      # pinned tokenizer files, sha256 checked
uv run cachetrace fetch mini_v2 --plan     # list and plan only
make fetch-d1 normalize-d1                 # D1, about 1.6 GB
uv run cachetrace ledger                   # denominators
uv run cachetrace split-check              # no task in both splits
make verify-tokens SPLIT=dev DATASETS=mini_v2
```

Data never enters the repository. Downloads, the manifest (url, ETag, bytes, sha256), the
normalized store and the ledger live under `~/.cache/cachetrace/` (override with
`CACHETRACE_HOME`). Sources, revisions and licenses are in `docs/datasets.md`.

## Reuse census (E1)

After the steps above, prepare Exgentic and run the census.

```
make fetch-d2 normalize-d2
make verify-tokens SPLIT=dev DATASETS=exgentic_v2
uv run cachetrace census --split dev --datasets mini_v2,exgentic_v2 --tokenizers qwen3,o200k
uv run python figures/f1_census.py --split dev
```

`results/dev/e1_census.json` groups trajectories by dataset, scaffold, model entry and tokenizer.
Each cell lists its benchmark counts. The grid compares the preceding call, the last call on
the same thread and the best earlier call. Prefix ties go to the most recent call. Each grid
row gives the block size in tokens, the reusable share of all prompt tokens (`R`) and total
uncached prefill tokens (`U`). The first call contributes its full length to prefill.
Intervals use whole trajectories and are null below the preregistered sample threshold.

E1 requires Qwen3 verification for each dataset and split, including on resume. Rerun
`make verify-tokens` for the affected dataset if its normalized inputs, tokenizer or renderer
settings change. E1 uses whole-call encoding if verification found any mismatches.

The dev run checks both tokenizers against an exhaustive Python implementation on the same
seeded sample. E1 saves each cell under `~/.cache/cachetrace/work/e1_census/` only after
its measured trajectories match the input fingerprint from the indexing pass.
Use the first full run for the provisional runtime estimate. Each cell also counts the calls whose
input starts with the whole previous input (`prev_full_prefix`); the census prints that share per
cell. A rerun on some datasets replaces only their cells in the results file; every cell records
the source hash it was computed with.

SWE-agent (D3) and LMCache (D5) data:

```
uv run cachetrace fetch sweagent lmcache
uv run cachetrace normalize sweagent lmcache --split all
make verify-tokens SPLIT=dev DATASETS=sweagent,lmcache
uv run cachetrace census --split dev --datasets sweagent,lmcache --tokenizers qwen3
make tables                                # counts to results/ledger.json, then T1 and T2
```

F1 plots the best earlier input with no minimum length and writes PDF and PNG files under
`results/dev/fig/`.

## Append-only gap (E2)

E2 compares the exact per-call inputs of a trajectory with the append-only reconstruction of its
final transcript (`reconstruct.py`: one call per assistant message, each sending every message
before it). The transcript is `published` when the scaffold wrote it (SWE-agent `history`) and
`derived` otherwise: the input of the last call of the thread with the most calls, plus that
call's output. When that output is unknown (every LMCache session), the reconstruction ends with
one call that sends the whole transcript.

```
uv run cachetrace gap --split dev              # D3, D2 and D5; needs make verify-tokens for each
uv run python figures/f2_gap.py --split dev
```

Both arms use the primary setting: `chatml_generic`, `qwen3`, input only, best earlier call,
B = 1, no minimum. `results/<split>/e2_gap.json` holds, per model entry (and per harness for
Exgentic, whose entries are pooled within a harness; SWE-agent entries are never pooled because
they differ in history processing): the transcript kind, the U ratio `U_exact / U_appendonly`,
the cost ratio `(U + r * cached)` at r in {0, 0.1, 0.25}, `R_appendonly - R_exact` in percentage
points, the ratio of total prompt tokens, paired trajectory-bootstrap intervals (n >= 30), and the
decomposition of `U_exact - U_appendonly` into three parts that sum to it exactly:

- `side_thread`: uncached tokens of exact calls the transcript does not show (other threads,
  calls whose output was discarded or superseded).
- `prefix_break`: for calls whose exact input does not extend the previous paired call's input,
  exact minus reconstructed uncached tokens.
- `content_delta`: the rest, including reconstructed calls with no exact call (for example
  SWE-agent autosubmission turns).

An exact call whose input holds j assistant messages is paired with reconstructed call j; among
consecutive calls of the transcript's thread with the same j only the last is paired, and pairs
must increase. The command asserts the identity on every trajectory. For SWE-agent cells it also
reports exact prompt tokens over the run's own `model_stats.tokens_sent` (a different tokenizer,
so a consistency check), and for the two `cache_control` entries it prints
`control cells within 1%: yes` or `no` (U ratio and cost ratio at r = 0.1 within 1% of 1).

### H1 follow-up: paired sums on files outside the registered selection

This is a follow-up after the registered study, not part of it. Its design, pass lines and the
wording of every outcome are in `docs/followup_h1.md`, committed before any follow-up file was
downloaded. The registered verdict of H1 stays "not claimed: control failed". Every number in
this section is a follow-up number.

```
uv run python tools/followup_h1.py plan       # listing only
uv run python tools/followup_h1.py fetch      # 260 files, kept in normalized form only
uv run python tools/followup_h1.py run        # controls first; results/main/followup_h1.json
uv run python tools/followup_h1.py report     # the rows of the tables below
```

The paired instrument sums only calls that have a partner in the other arm; everything else is as
in E2. The files are the next ones after the registered selection in the same order, main-split
tasks only.

| Cell | Trajectories | Paired U ratio (95% CI) | Paired cost ratio, r = 0.1 (95% CI) | All calls, same files: U ratio | All calls, same files: cost ratio | Registered U ratio | Registered cost ratio |
|---|---|---|---|---|---|---|---|
| kimi control | 88 | 1.0000 (1.0000 to 1.0000) | 1.0000 (1.0000 to 1.0000) | 0.9984 (0.9973 to 0.9994) | 0.9928 (0.9900 to 0.9964) | 0.9932 | 0.9897 |
| sonnet control | 36 | 1.0000 (1.0000 to 1.0000) | 1.0000 (1.0000 to 1.0000) | 1.0080 (1.0054 to 1.0109) | 1.0131 (1.0086 to 1.0183) | 0.9902 | 1.0033 |
| lm_32b, elision | 104 | 3.7259 (3.5775 to 3.8658) | 1.0015 (0.9475 to 1.0650) | 3.6578 (3.4786 to 3.8196) | 0.9845 (0.9304 to 1.0475) | 3.6940 | 0.9610 |

The registered columns are the registered instrument on the registered files (`e2_gap.json`).

| Cell | Paired calls | Exact calls without a partner (prompt tokens) | Reconstructed calls without a partner (prompt tokens) | Of those, closing notes | Coverage, exact arm | Coverage, reconstructed arm |
|---|---|---|---|---|---|---|
| kimi control | 2,550 | 1 (9,914) | 12 (432,591) | 12 | 0.9998 | 0.9905 |
| sonnet control | 1,842 | 18 (618,095) | 0 (0) | 0 | 0.9855 | 1.0000 |
| lm_32b, elision | 4,301 | 0 (0) | 38 (2,283,195) | 38 | 1.0000 | 0.9833 |

| Cell | Follow-up files | Bytes | Kept | Main split (measured) | Dev split (not measured) |
|---|---|---|---|---|---|
| kimi control | 100 | 307,125,831 | 100 | 88 | 12 |
| sonnet control | 40 | 307,583,558 | 40 | 36 | 4 |
| lm_32b, elision | 120 | 378,000,784 | 120 | 104 | 16 |

Follow-up outcome, in the words fixed beforehand: **H1(a) not met as stated: U clause met, cost
clause not met.**

- Controls pass. Both paired control ratios are exactly 1 in both entries, and coverage is at
  least 0.9833 against a line of 0.95. A paired control of exactly 1 says that pairing and loader
  are right on these files and that the published transcript holds what was sent. It is close to
  1 by design and says nothing beyond that.
- U clause met: with the paired sums the exact inputs hold 3.7259 times the uncached tokens of the
  reconstruction (criterion: at least 2).
- Cost clause not met: the cost ratio at r = 0.1 is 1.0015 and its interval includes 1 (criterion:
  above 1 with an interval excluding 1). The interval is not below 1 either, so the follow-up does
  not show that the reconstruction overstates cost. Elision sends more uncached tokens and fewer
  tokens in total, and at r = 0.1 the two cancel within the interval.
- Every reconstructed call without a partner is a closing note (12 of 12, none, 38 of 38), as in
  the diagnostic on the registered files.
- The registered instrument fails a control on these files as well, and not the same one: summed
  over all calls the sonnet control reads a cost ratio of 1.0131, the kimi control 0.9928. The
  sonnet miss comes from the other side: 18 exact calls whose response the transcript does not
  hold. These are real model calls that a transcript misses. The paired instrument leaves them
  out and reports them here: 618,095 prompt tokens (coverage of the exact arm 0.9855).
- Scope: same model, scaffold and configuration as the registered cell, other tasks. It is not a
  second configuration.

## Prefix breaks by cause (E3)

E3 finds the calls whose input does not extend the previous call of the same conversation and
names the cause (`breaks.py`). A call breaks when its token common prefix with the previous call
of its thread is shorter than that call; the lost tokens are the difference. A call that opens a
new thread but sends the same task message as the call before it is compared with that call
(otherwise an early change, such as a new system message, would always open a new thread and
never count). Each break is classified on the two message lists, first match:

| Cause | Rule |
|---|---|
| `metadata_only` | messages differ but render to the same tokens |
| `tools_changed` | the tools message differs (`reordered` when the parsed tool lists hold the same items) |
| `system_dynamic` | a system message differs (`timestamp`, `env_state` or `other`, from the changed lines) |
| `history_elided` | no message removed, a user or tool message at the divergence is shorter or is an elision marker (`marker`) |
| `history_truncated` | a contiguous run of earlier messages is gone and the rest follows in order |
| `compaction` | at least 4 fewer messages and a new message before the last one |
| `reasoning_dropped` | an assistant message loses its reasoning field or think block |
| `retry_or_fork` | the input equals an earlier input or is a strict prefix of the previous one |
| `unknown` | none of the above |

```
uv run cachetrace breaks --split dev           # D3, D2 and D5, plus injection on D1
uv run python tools/make_tables.py T4 --split dev
uv run python figures/f3_breaks.py --split dev
```

`results/<split>/e3_breaks.json` holds per model entry (and per Exgentic harness) the breaks,
lost tokens by cause and sub-cause, the `unknown` share, unknown breaks whose message list does
extend the previous one (the loss is in the generation prompt), and the thread starts that are
new conversations. The injection validation rewrites the append-only D1 trajectories with one
known cause at a time (elision, window truncation, compaction, a clock line in the system message,
tool reordering, dropped reasoning, retries) and classifies every break that appears: precision
and recall per cause are in the file and in T4. A cause under 0.95 recall is listed in
`merged_into_unknown` (`config/experiments.toml`) and reported as `unknown`. The command also
checks that at least 90% of lost tokens in the SWE-agent `last_n_observations` entry are
`history_elided`.

## Counterfactual transforms (E4)

`transforms.py` rewrites the input of every call of a fixed trajectory as a scaffold with another
context policy would have sent it; the recorded assistant outputs stay as they are, so only the
cache-side cost changes (no claim about task success). Settings:

- `elide_observations(keep_last, batch)`: SWE-agent's `last_n_observations` processor (v1.0.1):
  the content of all but the last `keep_last` observations becomes
  `Old environment output: (<n> lines omitted)`; the task message is never elided. `batch` is the
  processor's `polling`: the elision boundary moves only when the observation count crosses a
  multiple of `batch`, so calls in between extend the previous one.
- `truncate_window(max_tokens)`: per call, drop the oldest whole turns after the system and task
  messages until the call fits; the newest turn is kept.
- `compact(trigger_tokens, summary_ratio)`: when a call would pass the trigger, everything between
  the head and the newest turn becomes one placeholder summary of `summary_ratio` times the
  replaced tokens (filler words; no model is called, so only the summary length is modeled).
- `dynamic_system(where)`: a clock line that changes every 60 s of the call clock, at the start or
  end of the system message or appended to the newest observation of each call.
- `reorder_tools(seed)`: tool definitions shuffled per call (skipped where tools are not rendered).

```
uv run cachetrace transform-check --dataset sweagent --entry 20250511_sweagent_lm_32b --split dev
uv run cachetrace counterfactual --split dev --datasets mini_v2
uv run python figures/f4_counterfactual.py --split dev
```

`transform-check` applies the elision transform with the run's own processor settings to the
append-only reconstruction (`reconstruct.py`) of each published `history` and compares every call
with the exact per-step input, message by message; it writes `results/<split>/transform_check.json`
with `transform_validated` (at least 99% of calls message-exact). `counterfactual` measures every
trajectory under the identity and each setting of the grid (input only, best earlier call, m = 0,
all five block sizes) and writes `results/<split>/e4_counterfactual.json`: per model entry and per
harness (entries pooled within one dataset and scaffold), total and uncached prompt tokens, and
against the identity the relative change in both, the cost ratio `(U + r * cached)` at
r in {0, 0.1, 0.25, 0.5, 1}, and the break-even cached-price ratio
`r* = (U_t - U_0) / (cached_0 - cached_t)` (the setting is cheaper only for r above r*). Intervals
resample trajectories. The run checks that the identity reproduces the E1 census exactly and needs
the same token verification as E1. Finished cells are kept under
`~/.cache/cachetrace/work/e4_counterfactual/`.

### Open-SWE-Traces (D4) and the elision sensitivity bound

D4 publishes final message lists only, so its calls are the append-only reconstruction and every
trajectory is labeled `reconstructed`. The fetch reads seeded random row groups per harness and
teacher with HTTP range requests (selected columns only; the plan is in `docs/datasets.md`).

```
make fetch-d4 normalize-d4
make verify-tokens SPLIT=dev DATASETS=open_swe_traces
uv run cachetrace census --split dev --datasets open_swe_traces --tokenizers qwen3
uv run cachetrace counterfactual --split dev --datasets open_swe_traces --transforms elide
```

`normalize` prints per (harness, teacher) entry the kept trajectories, calls, `resolved` count and
whether any known elision marker appears in observation messages, then the number of tasks each
harness shares with `minisweagent` for the same teacher. For reconstructed datasets
`verify-tokens` encodes the last call of each trajectory as a whole string and checks that every
earlier call's chunk list is a prefix of it (cut at a message boundary) plus the same
generation-prompt chunks; a call that is not such a prefix is encoded whole as well. The
counterfactual run applies the elision grid that `transform-check` validated on SWE-agent to the
five harnesses; on D4 that is a sensitivity bound, not a measurement of what these harnesses sent.

D4 can also be measured with the teacher's own chat template and tokenizer (Qwen/Qwen3.8-27B,
pinned as `qwen38`; see Rendering and tokenization), and T3 sets the tokenizers side by side:

```
make verify-tokens SPLIT=dev DATASETS=open_swe_traces TOKENIZER=qwen38   # renderer native_jinja
uv run cachetrace census --split dev --datasets open_swe_traces --tokenizers qwen38 --renderer native_jinja
uv run python tools/make_tables.py T3 --split dev   # results/dev/tables/t3_sensitivity.tex
```

T3 gives R (best earlier call, input only) per cell and tokenizer at every block size with m = 0,
and at B = 1 for m = 1024 and 4096. D1, D2 and D5 rows pool the model entries of one harness as a
ratio of sums; D3 rows (scaffold configurations) and D4 rows (harness and teacher) are entries.

## Provider delivery (E5)

`provider.py` compares, for consecutive calls t and t+1 of a mini-swe-agent run, the cache read the
provider reported for call t+1 with the reusable prefix (`prompt_t`, up to `prompt_t + completion_t`),
all in the provider's own reported tokens, so no tokenizer is involved. Transitions with missing
fields, reads above the upper bound, or a shrinking prompt are counted as anomalies and left out;
an entry with anomalies on more than 5% of transitions is flagged `usage_unreliable`. Lost tokens
get the first matching cause: `below_min`, `ttl`, `route_change`, `rounding`, `stale_prefix`,
`full_miss`, `partial_other`. Profile values (minimum cacheable length, read granularity, TTL) live
in `config/provider_profiles.toml`: documented values carry the provider page and fetch date,
the rest are inferred on the dev split only (`--infer-profiles`) and labeled `inferred-dev`.

```
uv run cachetrace provider --infer-profiles --split dev   # writes inferred values
uv run cachetrace provider --split dev                    # results/dev/e5_provider.json
uv run python figures/f5_provider.py --split dev          # results/dev/fig/f5_provider.{pdf,png}
```

## Cache simulator (reference)

`sim/reference.py` defines what a simulated engine cache does with a stream of requests; its module
docstring lists the rules and is the definition every simulated count inherits. It is written to be
read, not to be fast: a block is a tree node holding its own raw tokens, lookups scan child lists,
eviction and expiry scan every block, and nothing is hashed. Each request has an ARRIVE and a DONE
event, ordered by (time, DONE before ARRIVE, session, idx). The hit is the longest cached prefix of
the first `(n_prompt - min_prefill) // B` blocks; hit blocks are pinned until DONE. New blocks become
visible at arrival or at DONE (`publish`), every block a request held is stamped with its DONE time,
and victims are unpinned leaves (`lru`: oldest stamp, deeper first; `clairvoyant`: farthest next
reference). Capacity counts either every block or only unpinned ones (`capacity_counts`).

`sim/profile.py` holds the request, outcome and profile types and three profiles: `ideal` (one-token
blocks, unbounded, nothing recomputed, blocks visible at arrival), `vllm_like` (B = 16, one shared
pool, blocks cached at allocation) and `slipstream` (B = 16, blocks shared once committed, capacity
bounding only unreferenced blocks). Tests: hand-computed scenarios for every rule
(`tests/test_sim_reference.py`), hypothesis properties (`tests/test_sim_properties.py`), and an
exhaustive search over victim choices on tiny instances that bounds `clairvoyant` from above
(`tests/sim_optimum.py`).

On real data the simulator is checked against the census: with `ideal` and `cache_output=False`,
one fresh cache per trajectory and calls issued one at a time, every call's simulated hit must equal
its `lcp_best`. The check does not run or rewrite the census. `--limit N` takes the first N
trajectories of each dataset in store order.

```
uv run cachetrace census --split dev --datasets mini_v2 --check-sim reference --limit 50
```

On the first 50 dev trajectories of mini_v2 (two model entries, both fully append-only, so this
exercises the append path; branching histories are covered by a hypothesis test on random token
sequences in `tests/test_sim_census_check.py`) it prints `sim vs census: 0 differences` over 2,568
calls per tokenizer for `qwen3` and `o200k`.

## Fast simulator and fleets (E6)

`sim/cache.py` applies the same rules as the reference with data structures that scale: blocks are
named by chain-hash ids mapped to dense slots, cache state is a set of numpy arrays, a lookup is one
vectorized scan of the request's chain (the cache is prefix-closed, so present blocks form a prefix),
and victims come from heaps of evictable leaves with lazy deletion. `sim/clairvoyant.py` indexes the
next use of every block. The differential test (`tests/test_sim_cache.py`) requires the fast and
reference simulators to return identical outcomes, field for field, on generated fleets (up to six
sessions and eight calls over a 3-symbol alphabet, capacities 0 to 40, TTLs, both policies, both
scopes, both `capacity_counts` and `publish` modes, B in {1, 2, 4}): 2,000 examples in `pytest`,
50,000 in `make test-long`.

`sim/fleet.py` builds a fleet from one cell: up to `max_sessions` sessions (2,000; 1,000 for
synthetic timing), one per task, started as a Poisson process with rate
`concurrency / mean session duration`, each keeping its own call spacing. mini-swe-agent records
only a completion stamp per call, so a call is taken to arrive one service time
(`n_prefill / 5000 + n_out / 50` s) before its stamp, but not before the previous stamp. W is the
time average of the summed prompt length of live sessions; capacities are multiples of W.

The grid is not a full product of its axes. Tier rules in `config/experiments.toml` choose the
cells, and every result row carries its `tier`:

| tier | rows | B | concurrency | seeds | gap scale (synthetic timing) |
|---|---|---|---|---|---|
| core | capacity sweep (both policies) and the unbounded row | 64 | 1, 4, 16, 64, 256 | 3 | 1 |
| sensitivity | finite TTLs and session scope | 64 | 64 | 1 | 1 |
| sensitivity | lru capacity sweep and the unbounded row | 16 | 64 | 1 | 1 |
| sensitivity | lru capacity sweep and the unbounded row | 64 | 64 | 1 | 0.25, 4 |

Every row runs under both `publish` settings. Core cells are the scored ones; sensitivity cells are
reported only. Per dataset cell that is 330 core and 20 sensitivity cells with recorded timing, and
330 and 44 with synthetic timing (`tests/test_e6_tiers.py` checks these counts). Command-line
options replace an axis and so can only remove cells.

```
uv run cachetrace fleet --split dev --dataset mini_v2
uv run cachetrace fleet --split dev --dataset mini_v2 --concurrency 16 --capacity-x 0.5,1,2,inf --policy lru,clairvoyant --block 64
uv run python figures/f6_capacity.py --split dev
uv run python figures/f7_ttl.py --split dev
```

E6 uses the census rules (input-only reference, nothing recomputed), so two checks with tolerance 0
run on every fleet: the unbounded global row with `publish="arrive"` must equal each prompt's
longest match with any earlier prompt of the fleet (computed from tokens by a sorted-neighbour
search, not by the simulator), and the unbounded session row must equal the E1 best-scope count. On
the dev split a fleet without one of those rows simulates it for the check only; on main the session
check runs on the fleets that hold session rows. When a fleet holds a whole cell,
the session row is also compared with `results/dev/e1_census.json`. On dev the second command
above passes all three on its 36 fleets (`results/dev/e6_fleet.json`); the first, the whole tiered
grid on mini_v2, passes them on all 192 fleets, but its result file (1.9 MB) is over the size limit
for committed files and is not committed. The command prints simulated
requests per second and `est_main_s`, the estimated main-split runtime of the tiered grid by tier
(core, sensitivity, and the shared tokenization) and in total, against a budget of 14,400 s with 2
workers (`results/dev/e6_fleet.json`, `estimate_main`). All timings are PROVISIONAL.

## Engine replay (E7)

E7 replays real agent prompts on an inference engine and checks, call by call, that the engine's
cached token count equals the prediction for that engine. `replay-export` writes the RS1 set in
slipstream's `slipstream.replay/v1` line format (prompts cut at 6,000 tokens on a shared machine,
a budget in new prompt tokens, the first 8 output tokens forced) plus a meta file with calls per
cell. `replay-run` replays it on mlx-lm's `LRUPromptCache` with Qwen3-0.6B-4bit (`--engine mlx`),
on the stub (`--engine stub`, the reference simulator under the slipstream profile; it tests the
format and the adapter and is never evidence of agreement), or through the slipstream adapter.
`replay-compare` predicts every call with `MlxLmTrieModel` (mlx-lm's trie search, fetch, insert
and eviction rules, read from the pinned source) and reports mismatches by class, the entry-bytes
check, four negative controls that must each disagree on at least one call, and a held-out TTFT
fit. Engine rules, the adapter and the selection rules are in `docs/engines.md`.

```
uv sync --extra engine
uv run cachetrace fetch-model qwen3_0_6b_4bit
make replay SPLIT=dev
```

On dev (`results/dev/e7_replay_mlx.json`, `results/dev/fig/f8_engine.pdf`) the set holds 95
sessions and 493 calls (1,589,098 prompt tokens). mlx-lm's cached counts equal the prediction on
all 493 calls (`calls: 493, exact matches: 493, mismatches: 0`) and its entry bytes match on all
493. The negative controls disagree on 481 (block size 32), 352 (output not cached), 11 (a call
may reuse its whole prompt) and 101 (session scope) of 493 calls. The TTFT fit on prefill tokens
gives held-out R^2 0.699 and MAPE 0.261 against R^2 0.081 for prompt length (PROVISIONAL: shared
machine). Limits of this set: at cut 6,000 every Exgentic Claude Code and
tool-calling-with-shortlisting cell and both Open-SWE-Traces opencode cells contribute no calls
(their first prompt is longer; calls per cell are in the meta file), and the SWE-agent elision
cell has 53 calls and 1 prefix break, so its rule (200 calls, 50 breaks) is `met: false` in the
meta file; that rule applies to the 12,000-token quiet-machine export.

slipstream, an inference engine with its own block pool and prefix cache, is replayed through the
adapter. Its cached counts follow the `slipstream` simulator profile with two rules found on dev: the last
output token is never cached, and cached and running blocks share one pool (`docs/deviations.md`, 7).
Its simulated runner, whose token columns are exact and whose times are not measurements, agrees with
the prediction on 1,948 of 1,948 calls of the dev set at cut 12,000.

The reported numbers of E7 come from one detached run on a quiet machine (`cachetrace replay-quiet`): RS1
on both engines, a timing subset with the cache off and on 3 times each, and RS2, a fleet of 64
sessions on slipstream at three cache limits. Each timed run waits for a 1-minute load average of at most
2.0. Its settings, fixed on dev before any engine ran on the main split, are in `docs/engines.md`
("Quiet run").

Main result (`results/main/e7_replay.json`, `results/main/fig/f8_engine.pdf`, `paper/tables/t5_engine.tex`),
RS1 with 155 sessions, 1,960 calls and 13,153,644 prompt tokens:

| | mlx-lm | slipstream |
|---|---|---|
| calls where engine and simulator agree exactly | 1,960 of 1,960 | 1,960 of 1,960 |
| control: block size 32, calls that disagree | 1,909 | 913 |
| control: output not cached | 1,527 | 639 |
| control: a call may reuse its whole prompt | 31 | 4 |
| control: no reuse across sessions | 155 | 3 |
| TTFT on prefill tokens, held-out R^2 (MAPE) | 0.798 (0.256) | 0.760 (0.315) |
| TTFT on prompt tokens, held-out R^2 | 0.022 | 0.036 |
| predicted over measured TTFT saving, held out | 0.971 | 1.023 |
| spread of 3 repetitions, median over calls, cache off / on | 4.3% / 1.1% | 2.9% / 2.5% |
| power source of the timed runs | battery | AC |

H5 is met for token counts and fails for time. Both simulators match their engine on every call and each
wrong rule is caught, two of them on only 3 and 4 slipstream calls. The registered criterion for TTFT was a
held-out R^2 of at least 0.95; both engines are below it and below the kill line of 0.8, so TTFT is reported
as not predictable from prefill tokens alone on this machine, although prefill tokens do far better than
prompt length. The summed saving is predicted within 3%, but that is a total over 46 (mlx-lm) and 43
(slipstream) held-out calls from 3 sessions, not a per-call result. The two engines' times are not
comparable with each other: they ran on different power sources, one after the other, and define TTFT
differently (`docs/engines.md`, "The main run of 2026-12-25").

RS2 on slipstream (250 calls): the engine's cached tokens lie between the predictions for publishing at
the end and at the start of a call on 233 calls (0.932) without a cache limit, 239 (0.956) at half the
working set and 244 (0.976) at a quarter. No call was preempted.

## Rendering and tokenization

`render.py` turns each call into chunks: one text chunk per message (`role\n` + body) between
`<|im_start|>` and `<|im_end|>` framing tokens. `tokens.py` tokenizes each chunk once and memoizes
it by message hash, so a trajectory whose calls resend the same history costs one tokenization per
distinct message. For `qwen3` the framing tokens are real special tokens, and `verify-tokens`
checks on every call of a split that the chunk-wise ids equal tokenizing the whole rendered string
(the result goes to `results/<split>/verify_tokens.json`; on a mismatch the fallback is
`--whole-call`). For `o200k` a message start is `<|endoftext|>`, a message end is no token, and
text is encoded with `encode_ordinary`.

`native_jinja` (D4 only, `native_template = "qwen38"` in `config/datasets.toml`) renders each call
with the pinned `chat_template.jinja` of Qwen/Qwen3.8-27B and cuts the string at the framing tokens
into chunks, so memoization and the chunk-wise check work as above. The template is treated as
data: it runs in a Jinja `ImmutableSandboxedEnvironment` that raises `SecurityError` on any unsafe
attribute access (such as `__class__`), with only the names the Hugging Face renderer defines
(`raise_exception`, a non-escaping `tojson`, the `generation` tag, loop controls) and no clock.
Tool definitions are passed as `tools`, reasoning as `reasoning_content`, tool-call arguments
parsed into objects; no template options are set, so the template's defaults apply (reasoning
effort `xhigh` instruction in the system turn, reasoning kept on every assistant turn, generation
prompt `<|im_start|>assistant\n<think>\n`). Census cells and verification runs record the
renderer, the template sha256 and the options.

## Split and freeze

Tasks are split into `dev` (about 10%) and `main` by `sha1(benchmark + ":" + task_id)`. All code is
developed on `dev`. Analysis commands refuse `--split main` until `results/FREEZE` exists.

The freeze is mechanical and checkable from git history:

```
make dev-all        # every experiment on dev at the code to be frozen; prints est_main_s
make freeze         # tags prereg-freeze, writes and commits results/FREEZE (the tagged commit)
make results-part1  # E5, E2, E3, E1 on main; resumable, a rerun prints `cells computed: 0`
make figures-part1  # F1, F2, F3, F5 into results/main/fig
make tables-part1   # T1 to T4 into paper/tables
uv run python tools/make_claims.py --check-freeze
```

`--check-freeze` fails unless `results/FREEZE` names the tagged commit, the tag holds no
`results/main/` file, every main result carries `"split": "main"` and the freeze hash, and every
file under `src/cachetrace` and `config` is unchanged since the tag or listed in
`docs/deviations.md` with its reason and the numbers before and after. The engine check
(`src/cachetrace/engines/`, `experiments/e7_replay.py`) is exempt. E2, E3 and E5 store one work
unit per dataset under `~/.cache/cachetrace/work/<experiment>/<split>/`, keyed by the package
source and the normalized store, as E1, E4 and E6 store cells.

The plan is frozen at commit `90c2b2e` (tag `prereg-freeze`). The part 1 main results (E1, E2, E3,
E5 and the main token checks in `verify_tokens.json`) are in `results/main/`, their figures in
`results/main/fig/` and tables T1 to T4 in `paper/tables/`.

Part 2 runs the two grid experiments on main:

```
make results-part2  # transform check, E4, then E6 as two shard workers and one collecting run
make figures-part2  # F4, F6, F7 into results/main/fig
make claims         # make_claims.py --check --check-freeze
```

E6 on main runs `cachetrace fleet --split main --shard k/2` twice in parallel: each worker takes
the cells that a longest-first assignment (requests per fleet, from the E1 main census) gives it
and stores them in the work cache; a run without `--shard` then collects every cell. The main
rows are written as CSV, one file per dataset and tier under `results/main/e6/` (split by
concurrency when a file would pass 1 MB), one row per setting and seed. `results/main/e6_fleet.json`
holds everything else: cells, fleets, the exact checks and the P4 summary (LRU and clairvoyant at
W and 2W relative to the unbounded row, and the cross-trajectory share of saved tokens, at
concurrency 16 and B = 64, per cell and per scaffold). `e6_fleet.load_result` and `read_tables`
rebuild the rows with their seed ranges.

`paper/claims.yaml` holds one entry per number for H1 to H5: a text template, the main-split
evidence file and a JSON pointer (a `[key=value]` segment selects a list element).
`make_claims.py --check` fails unless every pointer names a number. Changes made to frozen files
after the freeze are listed in `docs/deviations.md`.
