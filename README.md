<h1><img src="demo/logo.svg" alt="cachetrace" width="330"></h1>

<!-- generated: hook -->
**AI agents resend their whole history at every call. Hosted caches served 99.2% of the repeated tokens for models where the agent marks what to cache, and 85.7% for the rest.**
<!-- end -->

![One agent run drawn call by call: each row is a prompt, grey was served from the cache, pink was computed](demo/hero.gif)

One real agent run, call by call: grey was served from the cache, pink had to be computed. `make demo`
opens this page with more runs and the results behind the line above, at <http://127.0.0.1:8765>.

A measurement study of prompt-prefix (KV cache) reuse in LLM agent workloads, built only from public
agent trajectories. No new agent runs, no paid APIs, no GPU.

An agent sends its whole history again at every call, and a prefix cache decides how much of it is
computed again. Published studies report that most of an agent's input can be reused. This one checks
the two things such a number rests on: how the per-call inputs were reconstructed, and whether a real
cache delivers what could be reused. It also asks what common ways of trimming the history cost under
a cache, and checks its simulator call by call against two inference engines.

The analysis plan (`docs/preregistration.md`) was tagged before any main-split result existed. Each
hypothesis is scored by the rule written there, including the ones that failed.

## Results

<!-- generated: results -->
|  | Question | Main-split result | Verdict |
|---|---|---|---|
| H1 | Does a final transcript understate uncached tokens when a scaffold elides old observations? | U ratio 3.69 and cost ratio 0.961 at r = 0.1 in the one elision cell, but a control that must be within 1% of 1 reads 0.9897 | not claimed: control failed |
| H2 | Do hosted caches deliver the reusable prefix? | 99.2% with explicit cache breakpoints, 85.7% without; difference 0.135 (95% CI 0.125 to 0.146, 172 tasks) | holds |
| H3 | What does eliding old observations cost with behavior held fixed? | Every step, mini-swe-agent: total prompt tokens -43%, uncached +335%; every 20 steps: uncached +46%; break-even cached price 0.14 to 0.18 over six harness cells | holds, as support and replication |
| H4 | Is LRU at the working set W enough for a fleet? | Median cell at W, mini-swe-agent: 0.695 of the unbounded hit ratio (0.95 was registered); at 2W: 0.996 | not met as stated: first clause fails |
| H5 | Does the simulator match real engines? | 0 mismatches in 1,960 calls on mlx-lm and 0 in 1,960 on slipstream; TTFT from prefill tokens, held-out R^2 0.798 and 0.760 (0.95 was registered) | split: token counts agree, timing fails |
<!-- end -->

Reading the table:

- H1 is not a claim. The plan says that if a control is off by more than 1% the instrument is wrong and
  no H1 number may be used. A diagnostic written afterwards traces the miss to closing notes that
  SWE-agent adds to its own transcript (`paper/threats.md`, V15); the verdict stays.
- H3 repeats published findings on fixed public data. What is new is that the transform was checked
  against a real history processor, message for message.
- H4 varies by scaffold: a minority of the 12 scaffold groups reach 95% at W (`paper/claims.md`).
- H5 validates the simulator. Token counts agree on every call; time to first token is not predictable
  from prefill tokens alone on this machine. The two engines' times are not comparable with each other:
  one ran on battery, the other on AC.

Share of the reusable prefix that hosted caches delivered, in the providers' own reported tokens, on the
same SWE-bench tasks through one append-only harness. Causes are consistent with a rule, not proven:

<!-- generated: delivery -->
| Model entry | Breakpoints | Delivered share (95% CI) | Largest cause of loss |
|---|---|---|---|
| claude-4-5-sonnet-high | explicit | 0.9999 (0.9998 to 0.9999) | `rounding` (100%) |
| claude-4-5-haiku-high | explicit | 0.9936 (0.9926 to 0.9944) | `below_min` (97%) |
| claude-4-5-opus-high | explicit | 0.9900 (0.9880 to 0.9915) | `below_min` (94%) |
| minimax-2-5-high | implicit or routed | 0.9687 (0.9595 to 0.9758) | `route_change` (45%) |
| claude-4-6-opus | explicit | 0.9673 (0.9569 to 0.9747) | `below_min` (99%) |
| kimi-k2-5-high | implicit or routed | 0.9463 (0.9332 to 0.9579) | `route_change` (56%) |
| glm-5-high | implicit or routed | 0.9015 (0.8854 to 0.9161) | `route_change` (41%) |
| gemini-3-pro-high | implicit or routed | 0.8652 (0.8531 to 0.8758) | `partial_other` (53%) |
| gpt-5-2-high | implicit or routed | 0.8574 (0.8416 to 0.8710) | `full_miss` (54%) |
| deepseek-3-2-high (unreliable) | implicit or routed | 0.7684 (0.7535 to 0.7825) | `partial_other` (60%) |
| gemini-3-flash-high | implicit or routed | 0.7421 (0.7206 to 0.7631) | `full_miss` (57%) |
| gpt-5-mini | implicit or routed | 0.4857 (0.4549 to 0.5167) | `full_miss` (75%) |
<!-- end -->

`below_min`: the prefix was shorter than the provider's minimum. `route_change`: the upstream provider
changed between two calls. `rounding`: reads come in fixed steps. `full_miss` and `partial_other` are
unexplained from the trace. "Unreliable" means that over 5% of the entry's usage records contradict
themselves; it is left out of the group comparison.

## Follow-ups

Two follow-ups were run after the registered results were known. Each design was committed before its first
number, and no verdict above changes. Neither one meets its criterion:

<!-- generated: followups -->
| Follow-up to | Question | Follow-up result | Outcome |
|---|---|---|---|
| H1 | Counting only calls that exist on both sides, on runs the study had not used: do the controls pass, and does elision meet both parts of the criterion? | Both controls pass. Elision, 104 new runs: 3.73 times the uncached tokens (95% CI 3.58 to 3.87, at least 2 needed) and 1.002 times the cost with cached tokens at a tenth of the price (0.948 to 1.065, an interval above 1 needed) | H1(a) not met as stated: U clause met, cost clause not met |
| H5 | With both engines on AC, do computed tokens predict the time to first token? | Held-out R^2 0.796 on mlx-lm and 0.753 on slipstream for the same calls (0.95 needed). With the cache on, first tokens took 1.11 and 1.07 times as long as in the registered run (median call) | the fit does not meet the criterion in the follow-up, below the kill line again |
<!-- end -->

- H1 is still not a claim. The follow-up sums only calls that exist on both sides, so its controls are close
  to 1 by design. More uncached tokens under elision shows up again on new runs of the same model and setup;
  a higher cost does not, because elision also makes the prompts shorter. Design: `docs/followup_h1.md`,
  report: `docs/experiments.md`.
- The timing follow-up was on one power source but was not a steadier measurement: repetitions of a call
  differed more than before, and the cause was not found. It shows that the poor fit repeats, not whether
  the conditions of the first run played a part. Design: `docs/followup_timing.md`, report:
  `docs/engines.md`.

Their limits are V19 and V20 in `paper/threats.md`, and the numbers next to the registered ones are in
`paper/tables/t7_followups.tex`.

Every number with its evidence file is in `paper/claims.md`. Figures are in `results/main/fig/`, tables
in `paper/tables/`.

## Data

<!-- generated: data -->
| Id | Source | Per-call inputs | Trajectories | Calls | License |
|---|---|---|---|---|---|
| D1 | SWE-bench experiments, bash-only mini-swe-agent v2 runs | append only by design | 2,397 | 117,990 | no license file (local use, aggregates only) |
| D1b | SWE-bench experiments, bash-only mini-swe-agent v2 rerun | append only by design | 196 | 10,165 | no license file (local use, aggregates only) |
| D2 | Hugging Face Exgentic/agent-llm-traces-v2 | exact | 10,053 | 219,194 | CDLA-Permissive-2.0 |
| D3 | SWE-bench experiments, verified SWE-agent runs | exact | 400 | 17,506 | no license file (local use, aggregates only) |
| D4 | Hugging Face nvidia/Open-SWE-Traces | reconstructed | 19,618 | 928,580 | CC BY 4.0 |
| D5 | Hugging Face sammshen/lmcache-agentic-traces | exact | 267 | 9,946 | CC BY 4.0 |
<!-- end -->

"Exact" means the dataset publishes the input of every call; "reconstructed" means that only the final
message list is public. D1b was meant as a second run of one D1 model, but it is the same run uploaded
again, so nothing rests on it. About 10% of the tasks form the dev split, on which all code was written.
No text from a dataset is committed here, only token counts and aggregate numbers. Sources, revisions,
selection rules and layouts are in `docs/datasets.md`.

## Reproduce

Needs `uv` and Python 3.12. The tests need the pinned tokenizer files (28 MB), nothing else:

```
uv sync --frozen
uv run cachetrace fetch-tokenizer all
uv run pytest -q
```

Three levels, from quick to complete:

```
make smoke      # every step on ten dev tasks in a temporary folder: about 27 MB, under a minute
make pack       # tables, claims, threats and the README tables again from the committed results
make paper      # the paper skeleton with figures and tables (needs tectonic)
```

`make demo` serves the demo page on this machine only. It is one file, `demo/index.html`, that loads nothing
else and also opens straight from disk. `make demo-check` fails if a number on the page or in the first
line of this README differs from the committed results.

`make pack` leaves `git status` clean. `make claims` checks that every claim resolves to a number, that
every verdict agrees with its numbers, and that every change after the freeze is listed in
`docs/deviations.md`.

The registered study downloads 6 GB into `~/.cache/cachetrace/` (set `CACHETRACE_HOME` to move it). Every step
resumes where it stopped:

```
make fetch-tok fetch-d1 fetch-d2 fetch-d3d5 fetch-d4
make normalize-d1 normalize-d2 normalize-d3d5 normalize-d4 tables
make results-part1 figures-part1 tables-part1    # E5, E2, E3, E1
make results-part2 figures-part2                 # E4, E6: the largest cells take hours
```

The engine check needs a Mac with Apple silicon, and slipstream (a separate inference engine) for its
second half: `docs/engines.md`. The follow-ups have their own commands, in the reports named above; the H1
one downloads 1 GB more. What each experiment does, with its commands and checks, is in
`docs/experiments.md`.

## Limits

- Benchmark runs have no human think time, so nothing here speaks to cache lifetimes in interactive use.
- Transforms hold the agent's behavior fixed. They measure cache cost, not task success.
- Elision with both the full history and the exact inputs is public for one model and one SWE-agent
  configuration only.
- The five-harness dataset publishes final message lists, so its results bound a sensitivity; they do not
  describe what those harnesses sent.
- Models behind the trajectories are tokenized with open tokenizers. The provider results use no
  tokenizer.
- The engine check covers one 0.6B model with prompts of at most 12,000 tokens.
- The fleet simulation counts tokens. It has no queueing and does not predict latency.

The full list with magnitudes is `paper/threats.md`. Work that overlaps with this study is in
`paper/prior_work.csv`.

## Layout

| Path | Content |
|---|---|
| `src/cachetrace/` | loaders, rendering and tokenization, reuse core, simulator, engines, experiments |
| `config/` | dataset selection, provider cache rules, experiment grid |
| `docs/` | plan, deviations, follow-up designs, datasets, experiments, engines |
| `results/` | aggregate results per split; `FREEZE` names the tagged plan |
| `figures/`, `tools/` | figures, tables, claims, threats, smoke run |
| `demo/` | the demo page, its template, logo and image |
| `paper/` | generated outline and tables, skeleton with empty prose slots |

## License

MIT for the code. The datasets keep their own terms (`docs/datasets.md`).
