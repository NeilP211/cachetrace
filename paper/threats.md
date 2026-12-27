# Threats to validity

Notes for writing, not prose. Generated from `paper/threats.in.md` by `tools/make_threats.py`, which
computes every number from the files under `results/`. Edit the template, not `threats.md`. V1 to V14
are the threats listed in the study plan; V15 to V18 were found while running it; V19 and V20 belong to
the two follow-ups.

- **V1. Proxy tokenizers.** The models behind D1 to D3 and D5 are tokenized with `qwen3`, not with their
  own tokenizers. Measured: over 49 census cells, the reuse fraction with `o200k` differs from
  `qwen3` by a median of 0.027 and at most 1.44 percentage points; with the
  teacher's own tokenizer and chat template on the 10 D4 cells by at most
  0.012. E5 uses the providers' own token counts and no tokenizer. Chunk-wise encoding
  equals whole-string encoding on 1,995,928 checked calls (0 mismatches).
- **V2. D4 hides its per-call inputs.** All 19,618 D4 trajectories are reconstructed from
  final message lists and labeled so. No public exact-input data exists here for opencode, so its
  reconstruction is unchecked. E2 measured the error of such a reconstruction only on other scaffolds.
- **V3. Behavior is held fixed under a transform.** An agent that sees less context acts differently, for
  example by reading a file again. E4 is a statement about cache cost at equal behavior. The transform
  itself is checked: 1.0000 of 7,488 real calls match message
  for message. Compaction uses a placeholder summary: with a 32,768-token trigger, the cost at r = 0.1
  relative to no compaction is 0.45 to 0.79 across harnesses for a 5%
  summary and 0.50 to 0.83 for a 20% summary, and the cost of
  writing the summary is not counted.
- **V4. Selection.** D4 is filtered teacher output, D5 keeps sessions of at least 5 turns and 10,000 tokens,
  D1 to D3 are leaderboard or benchmark runs. Results are per dataset and never pooled across datasets.
  D4 results are not split by whether the run resolved its task.
- **V5. Provider usage fields.** They pass through aggregators and are taken as reported. 1 of
  12 entries (deepseek-3-2-high) has anomalies on 24.0% of transitions
  and is left out of the group contrast; the largest share elsewhere is 4.2%, close to
  the 5% limit. 5,336 Gemini calls report a null read next to a full uncached count and are read
  as 0. Provider rules were read in December 2026 and the runs are from February 2026. The planned
  test-retest does not exist: the later upload of the same model has identical usage sequences on
  169 of 169 tasks, so it is the same run published twice, and no claim uses it.
- **V6. No human think time.** Benchmark agents call again within seconds: the largest share of lost
  tokens attributed to an expired cache in any entry is 0.25%. In the fleet simulation with
  recorded gaps a 5-minute TTL keeps at least 98.8% of the unbounded hit ratio. Neither says
  anything about interactive use. D4 has no timestamps (its gaps are synthetic), and D2 timestamps were
  shifted by its publisher after retries were collapsed.
- **V7. Threads and break causes are heuristics.** Against the best earlier call, comparing with the
  previous call only changes the reuse fraction by up to 58.9 points
  (tool_calling_with_shortlisting) and comparing within a thread by up to 6.4. Recall is at
  least 0.9974 on the 6 injected causes, but `tools_changed` could not be injected
  (D1 renders no tool definitions) and it is the main cause for claude_code
  (87.5% of its lost tokens). The `unknown` share reaches 12.1%
  for tool_calling_with_shortlisting, where most of the loss is not in breaks at all: thread starts lose
  84,128,316 tokens against 311,137 in breaks.
- **V8. The engine check is small.** One 0.6B model, prompts cut at 12,000 tokens. 6 of
  48 cells contribute no call because every session drawn from them starts with a longer prompt. Token counts do not depend
  on model size; the timing statement holds for this model and machine only.
- **V9. Timing noise.** Only the TTFT numbers of the quiet run (1-minute load at most 1.94
  before and 1.98 after a timed run) and of its follow-up (V20) are reported as measurements.
  Every other duration in the repository is provisional.
- **V10. Analysis choices.** The plan was tagged before any main-split result. 9 deviations
  followed; `docs/deviations.md` gives the reason of each and the numbers before and after.
- **V11. The clairvoyant policy is a heuristic.** It evicts the farthest next use among leaves and is not
  the optimum; tests bound it by an exhaustive search on tiny instances only.
- **V12. One elision configuration.** The only public runs with both the full history and the exact inputs
  under elision are 175 main-split trajectories of one model with one SWE-agent
  configuration. The H1 follow-up adds 104 trajectories of the same
  configuration, not a second one.
- **V13. D2 dominates the exact-input data.** It holds 93.8% of the exact-input
  trajectories, and its final transcripts are derived from the last call, not published.
- **V14. Size rules.** 1 D1 task was dropped for all 12 models by the 16 MB file rule. The
  replay cut removes long contexts, which are the calls where caching matters most.
- **V15. The H1 control failed.** The kimi control is off by more than 1% (cost ratio
  0.9897), so H1 is not claimed. Diagnostic, not pre-registered, run after the
  result was known (`tools/diag_control.py`): 16 of its 16 unpaired reconstructed
  calls come from a closing note that SWE-agent writes itself when a run ends on a cost limit or an API
  error, and the append-only reconstruction gives that note a model call. Over paired calls the ratios are
  1.0000 and 1.0000 (sonnet control: 1.0000 and
  1.0000). The verdict stays as registered: the reconstruction was not changed and the
  main split was not rerun. V19 is the follow-up on other files.
- **V16. TTFT runs of the two engines are not comparable.** mlx-lm ran on battery, slipstream on AC, one
  after the other, and they define TTFT differently. The held-out fits rest on 46 calls of 3
  sessions, and the summed saving on 46 (mlx-lm) and 43 (slipstream) of them.
  slipstream's repository moved to another commit between the timed runs and the token-count runs; its
  engine source is identical in both (`docs/deviations.md`, 9). The follow-up put both engines on AC and
  still compares each engine with itself only (V20).
- **V17. Two slipstream controls are thin.** Reusing a whole prompt is caught on
  4 calls and reuse across sessions on
  3, out of 1,960. The two slipstream rules in the simulator
  were found on the dev split. Elision is covered by 227 calls with 175
  prefix breaks. Under concurrency the engine is inside the predicted bracket on
  93.2% to 97.6% of calls, not on all of them.
- **V18. Fleets are small.** The cap of 2,000 sessions is never reached with recorded timing: the largest
  such fleet has 633 sessions and a D1 fleet 175, so at concurrency 256
  D1 never reaches a steady state. 10 of 46 cells (D4) use synthetic timing and
  at most 1,000 sessions. No queueing or latency under load is modeled.

## Follow-ups

Both were designed after the registered results were known. Every number here that is not called
registered is a follow-up number.

- **V19. The H1 follow-up does not make H1 a claim.** Its paired sums leave out calls without a partner, so
  its controls (1.0000 and 1.0000) are close
  to 1 by design: they test the pairing and the loader, not the size of an effect. A difference that sits
  only in unpaired calls is invisible to them; paired calls hold at least 98.33% of each
  arm's prompt tokens. On the same files the registered sums over all calls miss the control again, on the
  other entry: sonnet reads 1.0131, because the published
  transcripts lack the response of 18 real calls
  (618,095 prompt tokens). The sonnet control has
  36 trajectories. In the elision cell the interval of the cost ratio
  (0.9475 to 1.0650) includes 1,
  so no direction of the cost is shown. The downloaded files were not kept; the result file has a checksum
  per entry.
- **V20. The timing follow-up was not a steadier measurement.** Both engines ran on AC and no run had a sleep
  or lid event, but the median spread of the repetitions with the cache on went from 0.0113 to
  0.0728 (mlx-lm) and from 0.0253 to
  0.1566 (slipstream), and with the cache on the median call took
  1.11 and 1.07 times the registered
  time. The cause was not found; slipstream was on AC both times, so power does not explain its slowdown.
  There was input during 3 of 12 runs (load at most 1.99 before
  and 1.59 after a run). So it shows that the low R^2 repeats, not whether the conditions
  of the registered run played a part. The 152 calls are the registered ones, so it says nothing
  about other prompts.
