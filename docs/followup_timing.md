# Follow-up: the timing part of H5 on one power source, idle machine

Written and committed 2026-12-26, before any run of this follow-up. It comes after the registered
study. Nothing here changes `docs/preregistration.md`, `results/main/e7_replay.json` or a verdict:
the timing part of H5 failed and stays failed, whatever this follow-up shows. Every number from
it is called a follow-up number wherever it appears, and it is reported whichever way it comes out.

## Why

The registered run of 2026-12-25 gave a held-out R^2 of 0.7978 (mlx-lm) and 0.7597 (slipstream) for
TTFT on prefill tokens, against a criterion of 0.95 and a kill line of 0.8. Its 12 timed runs were
split by power source: mlx-lm ran on battery while the Mac was in light use, slipstream on AC. The
question is whether the same fit meets the same criterion under cleaner conditions.

## What was known when this was written

- All registered numbers, per call. This is a repeated measurement of the same calls, not a new
  sample: a change in the result can come from the machine only, and the result says nothing
  about other prompts.
- The 3 registered repetitions of a call differ by 1.1% (mlx-lm) and 2.5% (slipstream) of its median
  time with the cache on (median call), while the fit misses held-out calls by 26% and 31% on average.
- The 8 held-out calls farthest from the line are the same 8 calls in both engines, off in the same
  direction, although the engines ran on different power sources.
- So the expected outcome is that the criterion is not met again: the misses look like a property of
  the model (one slope for every prompt length), not noise. This is written down so that a second
  failure is not presented as a surprise, and a pass not as an expected confirmation.

## What is run

The 12 timed runs of the registered plan, in its order: mlx-lm cache off, on, off, on, off, on, then
slipstream the same way. Nothing else.

| Item | Value |
|---|---|
| Settings | `quiet.Settings()` unchanged; `settings.json` must be byte-identical to the registered run's |
| Trace | the registered timing subset (152 calls, 11 sessions, 1,023,585 prompt tokens), sha256 `0f3a9f2a1cc8...`, checked against `e7_replay.json` |
| mlx-lm engine | mlx-lm 0.32.2, mlx 0.33.0, the same pinned model files |
| slipstream engine | a separate checkout of commit 3f4c638, the commit of the registered timed runs, with its locked dependencies |
| Output folder | `~/.cache/cachetrace/replay/followup-timing-main/` |
| Result | `results/main/e7_followup_timing.json`, next to the registered file and never over it |

## Conditions of a run

The registered load gate stays: 1-minute load at most 2.0 before and after a run. Added here, for
each timed run:

- Before the run the Mac is on AC, the lid is open and Low Power Mode is off. If not, the job waits
  under the rules of the load gate: 30 s steps, 3 hours at most, then it stops and can be resumed.
- After the run the power log (`pmset -g log`) is read for the time of the run: the last reading of
  the power source at or before the start and every reading inside must say AC, and there must be no
  sleep, wake or lid event inside. Source, lid and Low Power Mode are also read directly before
  and after the run and must be AC, open and off both times.
- A run that breaks a condition is repeated at most twice, the registered number of repeats, whether it
  was load, power, sleep or lid. If the last attempt still breaks one it is kept and marked, and the
  whole follow-up result is marked `provisional`: its numbers are shown with the mark, and no outcome
  (met or not met) is stated from it.
- Keyboard, mouse or trackpad input during a run is recorded (time since the last input event) and
  reported per run. It does not repeat a run; the load gate is the registered test for an idle machine.

No rule looks at a TTFT. Every attempt is listed with its load, power readings and events.

## Analysis

The registered code (`protocol_timing`) without a change: median of 3 repetitions per call, first
session left out as warmup, sessions split by the parity of a hash of their id (90 calls to fit, 46
from 3 sessions held out), `ttft = a + b * prefill_tokens` on the cache-on runs, and the baseline on prompt
tokens. No other model of TTFT is fitted. The cache-off and pooled fits that the code also prints stay
exploratory, as they were.

## Criterion and wording

Per engine, on the held-out calls:

| Outcome | Rule | What is written |
|---|---|---|
| Met | R^2 at least 0.95 and above the baseline's | the fit meets the criterion in the follow-up |
| Not met | R^2 below 0.95, or not above the baseline's | the fit does not meet the criterion in the follow-up |
| Kill line | R^2 below 0.8 | also: below the kill line again, TTFT is not predictable from prefill tokens alone on this hardware |

The follow-up counts as met only if both engines meet it. One engine meeting it is reported as one of
two. In every case the registered H5 verdict is printed first and unchanged.

- If it is met: the conditions of the registered run are a possible reason for the registered failure.
  Power source, light use and chance are not told apart by one repetition of the run.
- If it is not met: the power split and the light use do not explain the registered failure.

Reported next to the registered numbers: R^2, MAPE, baseline R^2, slope, saving ratio and spread of
repetitions per engine. Descriptive only: the median ratio of follow-up to registered TTFT over the
calls, cache off and on, which shows how much the conditions changed the times. No comparison between
the engines is claimed.

## Stopping rule

One pass of 12 kept runs. It may be stopped and resumed; kept runs are not run again. The result is built
once all 12 are there. There is no second pass after a follow-up number has been seen. A mismatch in
cached tokens against the registered run (they are deterministic) or a different engine or trace makes
the result invalid, and it is reported as invalid.

A rehearsal of the same code on the dev split's 53-call timing set checks the mechanics only. Its
numbers come from a shared machine, are not committed and are not a result.
