# cachetrace

A trace-driven measurement study of prompt-prefix (KV cache) reuse in LLM agent workloads, built
only from public agent trajectories.

Status: data layer and tokenization. The repository holds the canonical trajectory schema, a
listing-planned downloader with byte caps, the denominator ledger, loaders for mini-swe-agent v2
runs from the SWE-bench bash-only leaderboard and for the Exgentic v2 spans, the pre-registered
analysis plan (`docs/preregistration.md`), and the rendering and tokenization layer: a generic
ChatML renderer and a memoized chunk tokenizer for two tokenizers (`qwen3`, `o200k`). Result files
so far: the tokenization check and the provider delivery analysis (E5), both on the dev split.

## Quick start

```
uv sync
uv run pytest -q
uv run cachetrace fetch mini_v2 --plan     # list and plan only
uv run cachetrace fetch mini_v2            # download into ~/.cache/cachetrace/raw
uv run cachetrace normalize mini_v2 --split all
uv run cachetrace ledger
uv run cachetrace split-check
uv run cachetrace fetch-tokenizer all      # pinned tokenizer files, sha256 checked
make verify-tokens SPLIT=dev DATASETS=mini_v2
uv run cachetrace tokens --dataset mini_v2 --split dev --tokenizer qwen3 --stats
```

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

## Rendering and tokenization

`render.py` turns each call into chunks: one text chunk per message (`role\n` + body) between
`<|im_start|>` and `<|im_end|>` framing tokens. `tokens.py` tokenizes each chunk once and memoizes
it by message hash, so a trajectory whose calls resend the same history costs one tokenization per
distinct message. For `qwen3` the framing tokens are real special tokens, and `verify-tokens`
checks on every call of a split that the chunk-wise ids equal tokenizing the whole rendered string
(the result goes to `results/<split>/verify_tokens.json`; on a mismatch the fallback is
`--whole-call`). For `o200k` a message start is `<|endoftext|>`, a message end is no token, and
text is encoded with `encode_ordinary`.

Data never enters the repository. Downloads, the manifest (url, ETag, bytes, sha256), the
normalized store and the ledger live under `~/.cache/cachetrace/` (override with
`CACHETRACE_HOME`). Sources, revisions and licenses are in `docs/datasets.md`.

## Split and freeze

Tasks are split into `dev` (about 10%) and `main` by `sha1(benchmark + ":" + task_id)`. All code is
developed on `dev`. Analysis commands refuse `--split main` until `results/FREEZE` exists.

## License

MIT for the code. The datasets keep their own terms (see `docs/datasets.md`); only aggregate
numbers are ever written out.
