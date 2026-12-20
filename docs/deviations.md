# Deviations after the freeze

The analysis was frozen at the commit named in `results/FREEZE` (tag `prereg-freeze`). Any later
change to a file under `src/cachetrace` or `config` is listed here with its reason and the numbers
before and after it; `uv run python tools/make_claims.py --check-freeze` fails on a change that is
not listed. `src/cachetrace/engines/` and `src/cachetrace/experiments/e7_replay.py` are exempt
(the engine check is validation and may adapt to an engine).

Each entry is a `## ` section with four lines, all required:

- Files: the changed paths, each in backticks
- Reason: why the change was made after the freeze
- Before: the affected numbers before the change (with their result file)
- After: the same numbers after the change

## 1. E6 main-split runner, CSV result files and the split estimate (2026-12-20)
- Files: `src/cachetrace/experiments/e6_fleet.py`, `src/cachetrace/cli.py`
- Reason: the lead decisions of 2026-12-18 (item 3: the main E6 run as resumable shards with 2 workers) and 2026-12-19 (item 3: the rows added in item 2 estimated and printed apart, and the estimate reprinted with the measured open_swe_traces cost; item 4: main E6 rows as CSV per dataset and tier). Changes: `fleet --shard k/n` (longest-first assignment of cells, work cache only), main rows written to `results/main/e6/*.csv` and a P4 summary in `results/main/e6_fleet.json` (no rows), one calibration per dataset on dev, no calibration on main, `estimate` reports `session_core` apart, `seed` in the result file. `transform-check` writes `freeze`, `seed` and `dataset_revisions` so its main result passes this check. No simulator, workload or cache rule changed.
- Before: dev E6 check cell (`fleet --split dev --dataset mini_v2 --concurrency 16 --capacity-x 0.5,1,2,inf --policy lru,clairvoyant --block 64`) at the freeze: 192 mini_v2 rows in `results/dev/e6_fleet.json`, checks 36/36/36 fleets ok; estimate printed by `make dev-all`: `est_main_s total: 19316.5` (core 16194.5 with the session_core rows inside, sensitivity 2027.0, prepare 1095.1; every dataset at the mini_v2 cost).
- After: the same command with `--dataset mini_v2,open_swe_traces`: the 192 mini_v2 rows are identical in every count (cached, evicted, overflow_blocks, expired, capacity_blocks, prompt_tokens, w_tokens, R, R_rel_ideal); checks ok on 66 fleets (36 mini_v2, 30 open_swe_traces). Estimate (PROVISIONAL, open_swe_traces at its own measured cost): `est_main_s total: 29511.8` for the 2026-12-18 grid (core 24534.3, sensitivity 3592.6, prepare 1384.9) plus `session_core` 630.9. Main transform check (first run): 7,488 of 7,488 lm_32b calls message-exact.

## 2. Block ids of an append-only run share one buffer in prepare_session (2026-12-20)
- Files: `src/cachetrace/sim/fleet.py`
- Reason: the lead decision of 2026-12-20 (main E6 with D4, item 1): `prepare_session` held one array of block ids per call and block size, 8 bytes x prompt tokens x (1/16 + 1/64) per cell, 3.5 to 5.1 GB for the D4 qwen38_27b main cells before any fleet was drawn. Implementation change with no effect on results: when a call's block ids extend the previous call's, the run's earlier arrays become read-only views of the latest one (`append_shared`), as the prompts already were. On the first 150 main sessions of open_swe_traces sweagent/qwen38_27b the held block ids fall from 273 MB to 6 MB at B = 16 and from 68 MB to 1 MB at B = 64. The decision named preparing only the sessions that enter a fleet; three seeds of 1,000 sessions drawn from about 2,400 cover about 80% of a cell, so that would save about a fifth, while shared buffers save about 98% with no change to how fleets are drawn.
- Before: dev check command of deviation 1 (`fleet --split dev --dataset mini_v2,open_swe_traces --concurrency 16 --capacity-x 0.5,1,2,inf --policy lru,clairvoyant --block 64`) at commit 7381146: 22 cells in `results/dev/e6_fleet.json` (192 mini_v2 rows, 160 open_swe_traces rows), checks ok on 66/66/66 fleets, maximum resident set size 3,116,662,784 bytes.
- After: the same command at commit 2b03335: all 22 cells identical byte for byte (rows, fleets and checks; 192 mini_v2 rows and 160 open_swe_traces rows, 0 differ), checks ok on 66/66/66 fleets, maximum resident set size 2,773,123,072 bytes. Only `source_sha256` and the timing fields of the file changed.
