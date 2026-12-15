# Datasets

Everything is fetched by `cachetrace fetch <dataset>` into `~/.cache/cachetrace/` and never
committed. Every file gets a row in `~/.cache/cachetrace/manifest.jsonl` with url, ETag or revision,
bytes, sha256 and fetch time. Hard cap for the whole cache: 7.5 GB. Requests send a generic
User-Agent. Plans are built from public listings before anything is downloaded
(`fetch <dataset> --plan`), and no file larger than its per-file cap is ever opened.

## D1 `mini_v2`: mini-swe-agent v2 on the SWE-bench bash-only leaderboard

- Source: `https://swe-bench-submissions.s3.amazonaws.com/bash-only/<entry>/trajs/<iid>/<iid>.traj.json`,
  listed with `?list-type=2&prefix=`.
- Revision: the S3 ETag of each file, recorded in the manifest.
- License: the source repository has no license file. Local use only; only aggregate numbers are
  written out; no excerpts in fixtures or figures.
- Entries (12): `20260217_mini-v2.0.0_` + claude-4-5-haiku-high, claude-4-5-opus-high,
  claude-4-5-sonnet-high, claude-4-6-opus, deepseek-3-2-high, gemini-3-flash-high,
  gemini-3-pro-high, glm-5-high, gpt-5-2-high, gpt-5-mini, kimi-k2-5-high, minimax-2-5-high.
- Selection: ids present in all 12 entries with every file at most 16,000,000 bytes (sizes from the
  listing); the 200 with the lowest `sha1(iid)`. An id over the size rule in any entry is excluded
  for all 12 so the task set stays matched; the excluded ids are printed by `fetch --plan` and kept
  in the ledger selection record. Cap 1.8 GB.
- Plan of 2026-12-15 (`cachetrace fetch mini_v2 --plan`): 495 common ids, 494 eligible, 1 excluded
  by the size rule (`sphinx-doc__sphinx-9320`, also the only exclusion among the first 210
  candidates), 2,400 files, 1,409,606,513 bytes.
- Exactness: `append_only_by_design`. mini-swe-agent sends the whole message list on every step,
  so the input of model call k is every message before the k-th model response.

### Layouts handled by `loaders/mini_v2.py`

- Chat completions (all non-GPT entries): roles system, user, assistant, tool, exit. Usage is
  `extra.response.usage`. Cached tokens are `cache_read_input_tokens` when present, else
  `prompt_tokens_details.cached_tokens`; cache writes are `cache_creation_input_tokens`. Routed
  entries record the upstream provider as `extra.response.provider` (kept as `Usage.route`).
- Responses API (gpt-5-2-high, gpt-5-mini): model turns are items with `object == "response"`
  (usage `input_tokens`, `output_tokens`, `input_tokens_details.cached_tokens`), observations are
  `function_call_output` items, and format-error feedback is a `type == "message"` user item.
  Reasoning summaries become `Message.reasoning`. These entries echo the tool definitions on every
  response, so they get a `tools` message; the chat entries do not record tool definitions
  (`flags.tools_recorded` is false).
- `extra.timestamp` of a model turn is recorded after the response and is stored as `Call.t_end`;
  no start time exists.
- `info.model_stats.api_calls` can exceed the number of model turns in the list: a response that
  failed the tool-call format is not kept, only the error message that follows it. The difference
  is stored per trajectory as `flags.hidden_calls`, and format-error user messages are counted in
  `flags.format_error_msgs`.
- `info.config.model.set_cache_control` records whether the harness set cache breakpoints.

### Message-prefix check

A trajectory passes when its final list is consistent with the append-only loop: it starts with a
system then a user message, no system message appears later, every tool output answers a tool call
issued earlier in the list, all recorded timestamps are non-decreasing in list order, and an `exit`
message, if present, is last. Failing trajectories are dropped with reason `not_append_only`.

## D1b `mini_v2_retest`

- Entry `20260226_mini-v2.0.0_gemini-3-pro-high`, same source and terms as D1, the 200 ids selected
  for D1. Used only for the exploratory test-retest of delivery in E5, and only for trajectories
  whose `info.config` (excluding the per-instance environment) equals the 20260217 gemini-3-pro-high
  run of the same id (`normalize` prints the count). Cap 0.3 GB.
