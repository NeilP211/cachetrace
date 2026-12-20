# Pre-registered analysis plan

Committed 2026-12-15, before any results file exists in this repository. Any later change to the
analysis code or configuration after the freeze tag is listed in `docs/deviations.md` with the
reason and the before and after numbers.

## What was looked at before this plan

- Single trajectory files opened during design, review and loader development. Their task ids are
  listed in `config/probe_exclusions.txt` and are forced into the dev split in every dataset.
  The one file per mini-swe-agent v2 entry read by the design probe is instance
  `astropy__astropy-13033` (identified by matching its call count and first prompt-token counts).
- Aggregate message-level counts on the first file of the Exgentic v2 dataset (150 sessions, no
  token-level outcome).
- Loader development for Exgentic v2 (2026-12-15) read every row of all 9 files for structure
  only: session counts per (harness, benchmark, model), message roles and part types, span status
  codes and error types, which attributes are present, and a search for SWE-bench instance ids in
  first prompts (none found). No reuse, gap or token-level outcome was computed.
- Listings and file sizes of the SWE-bench bash-only and SWE-agent leaderboard entries (sizes
  only, no outcomes).
- Loader development for SWE-agent (D3) and LMCache (D5), 2026-12-17, read every fetched file for
  structure only: per-step message counts, roles, message keys, content part types, history
  processors, autosubmission steps, and for D3 how many files grow by exactly two messages per
  step. The D5 structural pass also checked, at message level on every row of both shards, whether
  each request's message list starts with the previous request's list (it did for every
  consecutive pair). No token-level reuse number, gap ratio or cost was computed on main.
  Single D3 files whose message text was printed during that work (instance ids
  astropy__astropy-13453, django__django-11815, django__django-16139, astropy__astropy-14096,
  astropy__astropy-14598, django__django-14787, astropy__astropy-14365) are disclosed here; they
  were not added to the probe exclusions, so the split fixed in M1 is unchanged.
- Loader development for Open-SWE-Traces (D4), 2026-12-17: the shard footers of every listed
  file (row counts and column sizes), and the structure of one row of one claudecode row group
  (message roles, field types and lengths, metadata keys; no message text was printed and no
  instance id was read). The normalize pass over all fetched rows (main included) counts
  trajectories, calls, `resolved`, shared task ids between harnesses and marker matches in
  observation messages. No token-level reuse number or transform result was computed on main.
- A dev-only diagnostic of calls that do not extend the previous prompt (D3 and D5, qwen3), which
  found the renderer newline rule described in `docs/datasets.md` and the README.
- When this plan was committed no token-level reuse number, gap ratio or delivery ratio had been computed on any split; since then such numbers are computed on dev only.

## Split

- Key: the task, `sha1(benchmark + ":" + task_id)`; first byte below 26 means `dev` (about 10%),
  else `main`. Trajectories without a task id use `sha1(dataset + ":" + traj_id)`.
- SWE-bench ids use one benchmark name (`swe-bench`) in every dataset.
- Tasks in `config/probe_exclusions.txt` are always `dev`.
- All code is developed on `dev`. Analysis commands refuse `--split main` (and `all`) until
  `results/FREEZE` exists. The freeze records the commit hash and is tagged `prereg-freeze`; the
  main split is then run once.
- After the tag, every file under `src/cachetrace` and `config` must be unchanged or named in
  `docs/deviations.md`. Exempt: `engines/` and `experiments/e7_replay.py` (engine validation).
  `sim/` is not exempt. Provider profile values inferred from data are inferred on dev and frozen.
- The results pack reports main-split numbers only.

## Hypotheses and kill criteria

- H1 (primary). A final transcript does not determine the per-call inputs.
  - (a) SWE-agent with `last_n_observations` (entry lm_32b): `U_exact / U_appendonly >= 2` and the
    cost ratio at r = 0.1 above 1 with a CI excluding 1. Kill: upper CI bound of the U ratio below
    1.10, reported as a null that validates the append-only assumption for this configuration.
  - (b) Control: SWE-agent with `cache_control` only (two entries): both ratios within 1% of 1.
    Kill: off by more than 1% means the instrument is wrong and is fixed before any claim.
  - (c) Secondary: cells whose final transcript is derived from the last call (Exgentic, lmcache):
    ratio above 1 with a CI excluding 1. Never enters the headline on its own.
  - Scope limit: (a) is one model and one configuration.
- H2 (primary). On mini-swe-agent v2, hosted caches deliver less than the reusable prefix, and
  delivery differs between the 4 explicit-breakpoint entries and the 8 implicit or routed entries
  on the same 200 tasks. For documented-profile entries at least 80% of lost tokens match a
  documented rule; for routed entries a measurable share coincides with an upstream change.
  Kill: usage fields missing or unreliable in more than half the entries, or more than 50% of lost
  tokens unexplained for documented-profile entries: descriptive table only, no cause claims.
  Group difference CI including 0: delivery reported as uniform.
- H3 (supporting). Per-step observation elision lowers total prompt tokens but raises uncached
  prefill; batching every k steps recovers most of the loss; per-scaffold break-even ratio r*.
  Kill: the transform reproduces fewer than 99% of lm_32b calls message for message without an
  explanation (Z dropped, E4 labeled unvalidated); batching under 10% relative improvement in U
  (one supporting figure, no claim).
- H4 (supporting). LRU at capacity W reaches at least 95% of the unbounded hit ratio; the gap to
  the clairvoyant heuristic closes by 2W; the cross-trajectory share of saved tokens differs by
  more than 3x between scaffolds. Kill: scaffold-independent curves matching prior work within CI
  are reported as a replication.
- H5 (validation). The simulator equals mlx-lm and slipstream call for call under closed replay
  with concurrency 1; perturbed profiles produce mismatches; prefill tokens explain TTFT with
  held-out R^2 at least 0.95 and beat a prompt-length baseline. Kill: an unexplained mismatch
  means the simulator is wrong (fix it or publish the rate); a negative control with 0 mismatches
  means the replay set cannot tell profiles apart; R^2 below 0.8 is reported as not predictable.

## Definitions (reuse core)

- Reference of an earlier call p: its input `x_p` (primary mode) or `x_p ++ gen(o_p)` (secondary,
  only where the output is known).
- `cached_B(c) = floor(max_p lcp(x_c, ref_p) / B) * B`, set to 0 below a minimum cacheable length
  m, and capped at `n_c - min_prefill` rounded down to a block.
- `R = sum_c cached(c) / sum_c n_c` over all calls including the first; `U = sum_c (n_c -
  cached(c))`. Both are ratio-of-sums statistics per cell.
- Threads: call c joins the thread of the earlier call with the longest message-level common prefix
  if that prefix has at least 2 messages and covers at least half of the earlier call's messages;
  otherwise it starts a thread.
- Cost: `C_r = U + r * cached`, r the price of a cached token relative to an uncached one.

## Primary outcomes (everything else is exploratory)

- P1 (H1): per SWE-agent cell, renderer `chatml_generic`, tokenizer `qwen3`, B = 1, input-only
  reference, best-prior-call scope: `U_exact / U_appendonly`, `C_exact / C_appendonly` at r = 0.1,
  and `R_appendonly - R_exact` in percentage points, always reported together.
- P2 (H2): per model entry, delivery ratio `sum delivered / sum ideal_lo` over all transitions and
  over eligible transitions (`prompt_t >= m`), anomalies excluded and counted; the difference
  between the explicit-breakpoint group and the rest, bootstrap over tasks; the share of lost tokens
  per cause.
- P3 (H3): relative change in U and in total prompt tokens for `elide_observations(keep_last=5,
  batch=1)` vs identity, per harness, and r*.
- P4 (H4): LRU hit ratio relative to ideal at capacity W and 2W, concurrency 16, B = 64, per
  scaffold, under both `publish` settings.
- P5 (H5): count of calls where simulator and engine cached tokens differ under closed replay with
  concurrency 1; negative-control mismatch counts; held-out R^2 of TTFT on prefill tokens and on
  prompt tokens alone.

## Append-only gap rules (E2)

Added during dev development (2026-12-19, before any main-split E2 number); the section 4.6 rules
of the design left these open.

- Reconstruction: one call per assistant message of the final transcript, input = every message
  before it. A `published` transcript is the scaffold's own (SWE-agent `history`); a `derived` one
  is the input of the last call of the thread with the most calls (ties: the thread whose last
  call is latest) plus that call's output. When that output is unknown, the reconstruction ends
  with one call whose input is the whole derived transcript.
- Pairing: an exact call whose input holds j assistant messages is paired with reconstructed call
  j. Candidates are all calls for a published transcript and the transcript's thread for a derived
  one, in issue order; among consecutive candidates with the same j only the last is paired; pairs
  must be strictly increasing in j.
- Decomposition of `U_exact - U_appendonly` (exact identity, asserted per trajectory):
  `side_thread` = uncached tokens of unpaired exact calls; `prefix_break` = exact minus
  reconstructed uncached tokens of paired calls whose input does not start with the previous paired
  call's input (message level); `content_delta` = the same difference for the other paired calls
  minus the uncached tokens of unpaired reconstructed calls.
- Control: the two `cache_control` SWE-agent entries pass when the U ratio and the cost ratio at
  r = 0.1 are both within 1% of 1.

## Break classifier rules (E3)

Added during dev development (2026-12-19, before any main-split E3 number); the section 4.6 rules
of the design left these open or did not fit the data.

- Detection: a call breaks when its token common prefix with the previous call of its thread is
  shorter than that call; lost tokens = previous call's prompt tokens minus the common prefix
  (input only, `chatml_generic`, `qwen3`). The thread rule opens a new thread whenever inputs
  diverge in their first messages or before half of the earlier input, so a changed tools or
  system message, a truncation or a compaction would never count. A call that opens a new thread
  but sends the same first user message as the call just before it is therefore compared with
  that call. Other thread starts are new conversations and never breaks; their number and their
  token difference to the previous call are reported.
- Classification on the two message lists, first match, in the order metadata_only,
  tools_changed (reordered or changed), system_dynamic (timestamp, env_state, other, from the
  changed lines), history_elided, history_truncated, compaction, reasoning_dropped,
  retry_or_fork, unknown. `history_elided` needs the current input to keep at least as many
  messages as the previous one and a user or tool message at the divergence that is shorter or
  matches a known elision template (sub-cause `marker`); `history_truncated` needs at least one
  later message of the previous input to follow the gap in order; `compaction` needs a drop of at
  least 4 messages and a new message at or after the divergence, before the last message.
- Injection validation (oracle 7) on the append-only D1 trajectories of the split: elision
  (keep_last 5), window truncation (32,768 tokens), compaction (trigger 32,768, ratio 0.2), a
  clock line at the start and at the end of the system message (60 s), tool reordering, dropping
  the reasoning of all but the newest assistant message, and a retry of the previous request
  after every fourth call. Trajectories that already break without an injection are skipped.
  Precision and recall per cause go to T4. A cause with recall under 0.95 on dev is listed in
  `merged_into_unknown` in `config/experiments.toml` and reported as `unknown`.
- Real-data check: in the SWE-agent entry with the `last_n_observations` processor at least 90%
  of lost tokens must be `history_elided`.

## Provider delivery rules (E5)

- All quantities in provider-reported tokens. For consecutive calls t, t+1 of a trajectory that
  passes the message-prefix check: `ideal_lo = prompt_t`, `ideal_hi = min(prompt_{t+1}, prompt_t +
  completion_t)`, `delivered = cached_{t+1}`, `gap = timestamp_{t+1} - timestamp_t` (an upper bound
  on idle time).
- Profiles (m, g, TTL) are documented values with URL and fetch date, or inferred on dev only
  (g = gcd of nonzero cached values, m = smallest `prompt_t` followed by a hit), labeled and frozen.
  Cause claims only for entries whose m, g and TTL are all documented.
- Anomalies first, excluded from ratios and counted: `over`, `nonmonotone`, `missing`; more than 5%
  of transitions flags the entry `usage_unreliable`.
- Attribution, first match: `below_min`, `ttl`, `route_change`, `rounding`, `stale_prefix(k)`,
  `full_miss`, `partial_other`. First-call reads are a separate `cross_session_read` row.
- Added during dev development (2026-12-15, before any main-split number): a transition that spans
  a hidden call (a response the scaffold discarded after a tool-call format error) uses
  `ideal_hi = prompt_{t+1}`, because the hidden call sent the same prefix and may have written it;
  a null read whose provider split puts every prompt token in uncached text is read as 0 (loader
  rule, see `docs/datasets.md`); anomalies are checked in the order missing, over, nonmonotone;
  per-entry CIs are computed on dev but marked not reportable below 30 trajectories.

## Statistics

- The unit is the trajectory. Cell statistics are ratios of sums; CIs are percentile bootstrap with
  2,000 resamples of trajectories within a cell, seed 20261214. Paired contrasts resample pairs.
- Cells with fewer than 30 trajectories are listed without CI and never support a claim.
- Fleet results repeat over 5 seeds and report the range. Changed 2026-12-18, see "E6 grid tiers"
  below: 3 seeds for core cells, 1 for sensitivity cells.
- Numbers are per dataset and per scaffold cell, never pooled across datasets.
- Denominators come from the ledger: listed, fetched, parsed, kept, and each drop reason;
  `listed == kept + sum(dropped)` is checked.

## E6 grid tiers (dated change, 2026-12-18)

Reason: compute budget. Decided from dev-split timing estimates only; no main-split E6 result
existed. The cells are written in `config/experiments.toml` (`[[e6.tiers]]`) and every result row
carries its `tier`.

- Fleet size follows the concurrency axis, not the budget: at most 2,000 sessions per fleet, 1,000
  for synthetic timing (D4), whose rows at concurrency 256 are labeled "short steady state".
- Core cells (scored: H4 and the concurrency statements): every finite capacity of the sweep and
  the unbounded row, both policies, both publish settings, B = 64, concurrency 1, 4, 16, 64 and 256,
  3 seeds (20261214, 20261215, 20261216), gap scale 1 for synthetic timing.
- Sensitivity cells (reported, never scored), each at B = 64, concurrency 64, seed 20261214, gap
  scale 1 and both publish settings unless stated: (a) the finite-TTL rows and the session-scope
  rows; (b) B = 16: the lru capacity sweep and the unbounded row; (c) gap scales 0.25 and 4,
  synthetic timing only: the lru capacity sweep and the unbounded row.
- Not run: seeds 20261217 and 20261218, and every combination not listed above.
- Main-split budget for E6: 4 hours of wall time with 2 workers.

## H4 cross-trajectory clause: session rows in the core tier (dated change, 2026-12-19)

Reason: the clause "the cross-trajectory share of saved tokens differs by more than 3x between
scaffolds" rests on the session-scope rows, which the 2026-12-18 tiers put in sensitivity only, so
it could not be scored. Decided from dev-split results and timing only; no main-split E6 result
existed. Written in `config/experiments.toml` as the core rule `session_core`, before the freeze.

- The unbounded session-scope rows at the cell P4 names are core: concurrency 16, B = 64, seeds
  20261214, 20261215 and 20261216, gap scale 1, both publish settings, every dataset. The
  cross-trajectory share is scored there.
- The session rows at concurrency 64 stay in sensitivity.
- If the exact within-session prefix computation that the dev check compares against gives the
  same cached-token counts as the simulator's session rows (the dev check must pass first), the
  main run may fill these rows from it instead of building session slot tables, and the result
  file says so.
- The estimate gate of 14,400 s applies to the 2026-12-18 grid; these rows are estimated and
  printed separately. A measured main E6 run counts as an overrun only past 6 hours of wall time.

## E4 call clock for datasets without call times (dated change, 2026-12-20)

Reason: D4 (open_swe_traces) records no call times, so `dynamic_system` could not run on it and
the E4 dev run stopped. Decided before the freeze from the dev failure only; no main-split E4
result existed.

- On datasets without call times (D4) the clock of `dynamic_system` is `idx * g`, with `g` the
  median interval between consecutive calls of mini_v2 on the dev split (start time, else end
  time), computed by `e4_counterfactual.median_call_interval` at run time and written into every
  D4 cell (`synthetic_gap_s`, `synthetic_clock_from`). D1 keeps its recorded times.
- The D4 `dynamic_*` rows therefore rest on an assumed call rhythm, like the synthetic timing of
  E6, and are reported as such.

## Subsampling (R9 of the design, dated decision, 2026-12-20)

Decided before the freeze from dev-split timing only.

- No trajectory subsampling in any experiment. The 1,500-trajectory cap that R9 allows for the E4
  and E6 grids would only change D4 cells (every D1, D2, D3 and D5 cell is smaller); E6 fleets
  are already capped at 1,000 sessions for D4 by the 2026-12-18 tiers, and the 2026-12-19 lead
  decision forbids cutting the E6 grid to fit time. The `est_main_s` values printed by
  `make dev-all` before the freeze are recorded with the run.
