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
