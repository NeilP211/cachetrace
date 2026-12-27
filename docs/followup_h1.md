# Follow-up: H1 with a paired instrument, on files the study did not use

Written and committed 2026-12-27, before any file of this follow-up was downloaded. It comes after
the registered study. Nothing here changes `docs/preregistration.md`, `results/main/e2_gap.json`
or a verdict: H1 is "not claimed: control failed" and stays so, whatever this follow-up shows.
Every number from it is called a follow-up number wherever it appears, and it is reported
whichever way it comes out.

## Why

H1 asks whether a final transcript determines the per-call inputs. The registered run compared the
exact calls of three SWE-agent leaderboard entries with an append-only reconstruction of each
run's published transcript. One of the two controls (same scaffold, no elision) read a cost ratio
of 0.9897 at r = 0.1, 1.03% from 1 against a line of 1%, so no H1 number is a claim.

A diagnostic written after that result (`tools/diag_control.py`, not pre-registered) found the
cause in the instrument: it sums every call of each arm, and the arms differ in their calls. When
a run stops on a cost limit, a context limit or an error, SWE-agent ends its transcript with an
assistant turn that no model call produced ("Exit due to ..."), and the reconstruction gives that
turn a call. All 16 reconstructed calls without an exact partner in the failed control are such
closing notes. The question here is what H1 reads with an instrument that handles those calls, on
data the registered analysis did not touch.

## What was known when this was written

- Every registered number of the three cells, main split: elision cell U ratio 3.6940 and cost
  ratio 0.9610 (95% CI 0.9234 to 1.0022); sonnet control 0.9902 and 1.0033; kimi control 0.9932 and
  0.9897.
- The diagnostic on the registered main split: over paired calls the control ratios are 1.0000 and
  1.0000 (sonnet) and 1.0000 and 1.0000 (kimi, to four digits). Paired calls hold 98.6% to 99.8%
  of each arm's prompt tokens in the two controls.
- A rehearsal of the code of this follow-up on the registered dev split (`followup_h1.py rehearse`;
  dev numbers are not results): its all-calls arm gives back the committed dev numbers of E2
  exactly; the paired arm reads 1.0000 and 1.0000 in both controls and U ratio 3.4594, cost ratio
  0.9596 in the elision cell (25 trajectories, no interval). Coverage was 0.983 to 1.000.
- The bucket listing of all 500 files per entry: names, sizes, ETags. No content of a follow-up
  file: none was ever downloaded.
- So the expected outcome is: controls pass, the U clause of H1(a) is met, the cost clause is not
  met (the cost ratio is below 1 in every number seen so far). This is written down so that this
  outcome is not presented as a surprise and a different one is not explained away.

## The instrument change

Unchanged from E2: renderer `chatml_generic`, tokenizer qwen3, input-only reference, best earlier
call, B = 1, no minimum; the append-only reconstruction; the rule that pairs an exact call with a
reconstructed call (`reconstruct.match_calls`); ratios of sums; the trajectory bootstrap (same
seed, same number of resamples, no interval under 30 trajectories). Within an arm every call can
still serve as the cached prefix of a later call of that arm, paired or not.

Changed: the sums. The registered instrument sums every call of each arm. The paired instrument
sums only calls that have a partner in the other arm. Calls without a partner are not dropped
silently. Per cell the result reports:

- exact calls without a reconstructed call (calls whose response the transcript does not hold):
  count, prompt tokens, uncached tokens;
- reconstructed calls without an exact call: count, prompt tokens, uncached tokens, and how many
  of them answer with a closing note (the message text starts with "Exit due to");
- coverage: the share of each arm's prompt tokens that paired calls hold;
- the registered all-calls numbers on the same follow-up trajectories, next to the paired ones.

One technical difference: tokens are counted by encoding each rendered call whole. That is the
definition the registered chunk-wise path is verified against, and it lets the follow-up run
without reading or writing `verify_tokens.json`.

What the paired instrument can and cannot show. On a scaffold that sends its history unprocessed,
a paired call and its reconstruction should be the same token sequence, so the paired control is
close to 1 by design. It still fails if the pairing rule pairs the wrong calls, if the published
transcript differs from what was sent, or if the loader misreads a layout. What it cannot see is
a difference that lives only in unpaired calls. The coverage line below exists for that reason.

## Data, and why it is unseen

Source: the three D3 entries of the registered study, same bucket, same per-file rule (40 MB).
Within an entry the registered study took the first files in sha1 order of the instance id (200,
100 and 100). The follow-up takes the next files in the same order. The plan refuses to run unless
the listing reproduces the registered selection, and no file can be in both.

| Entry | Role | Registered files (not used here) | Follow-up files | Bytes |
|---|---|---|---|---|
| `20250804_codesweep_sweagent_kimi_k2_instruct` | control | 100 | 100 | 307,125,831 |
| `20250522_sweagent_claude-4-sonnet-20250514` | control | 100 | 40 | 307,583,558 |
| `20250511_sweagent_lm_32b` | H1(a) | 200 | 120 | 378,000,784 |

Total 992,710,173 bytes (listing of 2026-12-27). The file counts were fixed before the listing was
read for sizes. They are limited by the 8 GB download limit of this project; the sonnet files are
the largest, so that control gets the fewest.

Unseen means: the registered analysis, the dev split work, the structural passes and the
diagnostic all read only the 400 registered files. Of the follow-up files only name, size and ETag
were known.

Split: the registered task split applies. Only main-split trajectories are measured; follow-up
files whose task is in the dev split are parsed and counted, not measured. Trajectory counts are
whatever the split and the loader's drop rules leave, and are reported, not promised.

Storage: each file is downloaded into memory, checked against the listed size and ETag, parsed by
the registered loader and stored in normalized form in the data cache. The raw files are not kept,
because they do not fit under the cache limit next to the registered data. The result records the
sha256 of every downloaded file.

Not covered: H1(c). The closing-note problem is specific to published SWE-agent transcripts, and
H1(c) never enters the headline on its own. Unused shards of D5 exist; they are not fetched.

## Controls and pass lines

Controls are computed and printed before the H1(a) cell. All lines are on main-split trajectories
of the follow-up files.

1. Control ratios (the H1(b) line, unchanged): in each of the two `cache_control` entries the
   paired U ratio and the paired cost ratio at r = 0.1 are within 1% of 1.
2. Coverage (new, because the instrument leaves calls out): in each of the three cells paired
   calls hold at least 95% of the prompt tokens of the exact arm and of the reconstructed arm. The
   value 95% was chosen knowing the 98.3% to 100% seen on registered data.

If any of these fails, the follow-up makes no H1 claim and all numbers are reported.

## The H1 criterion, unchanged

On the elision cell (lm_32b), with the paired sums:

- U clause: `U_exact / U_appendonly` is at least 2.
- Cost clause: the cost ratio at r = 0.1 is above 1 with a 95% CI excluding 1.
- Kill: an upper CI bound of the U ratio below 1.10 is a null.

Both clauses are needed. The scope limit of H1(a) stays: one model and one configuration. The
follow-up adds tasks, not a second configuration.

## Outcomes and their wording

| What is measured | Wording |
|---|---|
| A control ratio or a coverage line fails | "no H1 follow-up claim: a control failed" |
| Fewer than 30 trajectories in the elision cell | "not scorable: fewer than 30 trajectories in the H1(a) cell" |
| Controls pass, upper CI bound of the U ratio below 1.10 | "null: the U ratio is below 1.10 in the H1(a) cell" |
| Controls pass, both clauses met | "H1(a) criterion met on the follow-up data" |
| Controls pass, U clause met, cost clause not met | "H1(a) not met as stated: U clause met, cost clause not met" |
| Controls pass, cost clause met, U clause not met | "H1(a) not met as stated: cost clause met, U clause not met" |
| Controls pass, neither clause met | "H1(a) not met: neither clause met" |

If the cost clause is not met and the whole interval of the cost ratio is below 1, that is stated
as well: in this cell the reconstruction overstates cache-priced cost at r = 0.1 while it
understates uncached tokens.

In every case the registered verdict of H1 stays "not claimed: control failed". A follow-up
outcome is a statement about the follow-up data and the paired instrument only.

## Stopping rule

One run. No second selection of files, no change of a line, a count or the instrument after a
follow-up number exists. An interrupted download is resumed for the same files. A file that fails
to parse is dropped and counted. If the listing no longer reproduces the registered selection,
nothing is run.

## Commands

    uv run python tools/followup_h1.py plan
    uv run python tools/followup_h1.py rehearse
    uv run python tools/followup_h1.py fetch
    uv run python tools/followup_h1.py run

Result: `results/main/followup_h1.json`, next to the registered files and never over them.
