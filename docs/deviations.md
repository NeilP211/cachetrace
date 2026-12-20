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

No deviations so far.
