# cachetrace

A trace-driven measurement study of prompt-prefix (KV cache) reuse in LLM agent workloads, built
only from public agent trajectories.

Status: data layer. The repository currently holds the canonical trajectory schema, a
listing-planned downloader with byte caps, the denominator ledger, the loader for
mini-swe-agent v2 runs from the SWE-bench bash-only leaderboard, and the pre-registered analysis
plan (`docs/preregistration.md`). No results exist yet.

## Quick start

```
uv sync
uv run pytest -q
uv run cachetrace fetch mini_v2 --plan     # list and plan only
uv run cachetrace fetch mini_v2            # download into ~/.cache/cachetrace/raw
uv run cachetrace normalize mini_v2 --split all
uv run cachetrace ledger
uv run cachetrace split-check
```

Data never enters the repository. Downloads, the manifest (url, ETag, bytes, sha256), the
normalized store and the ledger live under `~/.cache/cachetrace/` (override with
`CACHETRACE_HOME`). Sources, revisions and licenses are in `docs/datasets.md`.

## Split and freeze

Tasks are split into `dev` (about 10%) and `main` by `sha1(benchmark + ":" + task_id)`. All code is
developed on `dev`. Analysis commands refuse `--split main` until `results/FREEZE` exists.

## License

MIT for the code. The datasets keep their own terms (see `docs/datasets.md`); only aggregate
numbers are ever written out.
