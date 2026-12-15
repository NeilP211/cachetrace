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
  When both read fields are null but `prompt_tokens_details.text_tokens == prompt_tokens`
  (the Gemini entries write null when nothing was read), the read count is stored as 0: the
  provider's own split says every prompt token was uncached. Such calls are counted per
  trajectory in `flags.cached_null_text_split`; a null read with any other split stays null.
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

## D2 `exgentic_v2`: Exgentic agent LLM traces v2

- Source: Hugging Face dataset `Exgentic/agent-llm-traces-v2`, revision
  `a66623128fe567c67c3cc467642c671a465f8fc2`, all 9 files `data/train/0000.parquet` to
  `0008.parquet`, 231,705,307 bytes. Planned from the tree API at that revision; each file's LFS
  oid is its sha256 and is checked after download. Cap 0.3 GB, per-file cap 100 MB (largest file
  77,126,974 bytes).
- License: CDLA-Permissive-2.0.
- Exactness: `exact`. Each chat span records the request as sent.
- Content (2026-12-15 normalize): 10,056 sessions, all with distinct `session_id`; harnesses
  claude_code, openai_solo, smolagents_code, tool_calling, tool_calling_with_shortlisting;
  benchmarks appworld, browsecompplus, swebench, tau2_airline, tau2_retail, tau2_telecom; models
  DeepSeek-V3.2, Kimi-K2.5, claude-opus-4-5, gemini-3-pro-preview, gpt-5.2-2025-12-11; 109
  (harness, benchmark, model) cells. Every session has one `gen_ai.conversation.id`.
- The dataset card states that failed-retry spans were collapsed and timestamps shifted, so
  inter-call gaps are approximate.

### Mapping in `loaders/exgentic_v2.py`

- One parquet row is one session and one trajectory (`traj_id = session_id`, `scaffold = harness`,
  `model` = the `models` list joined by `+`). Ledger entries are the
  (harness, benchmark, model) cells. One part file per parquet file.
- A span with `gen_ai.operation.name == "chat"` is one request. Call input, in order: the tools
  message from `gen_ai.tool.definitions` (JSON re-serialized compactly, source key order kept), a
  system message from `gen_ai.system_instructions` (text parts joined), then the converted
  `gen_ai.input.messages`. Calls are ordered by span `start_time` (ties by span order);
  `t_start` and `t_end` are the span times in epoch seconds. The output is the first message of
  `gen_ai.output.messages`.
- Usage: `gen_ai.usage.input_tokens` and `output_tokens`. There is no cached-token field.
- Messages: text parts are joined; assistant `thinking` parts become `reasoning` (signatures are
  dropped and counted in `flags.thinking_signatures`); `tool_call` parts become
  `(name, arguments)` with arguments re-serialized compactly in source key order; every
  `tool_call_response` part becomes its own `tool` message with its call id, also when the source
  puts tool results inside a `user` message (claude_code does this; `flags.user_tool_results`);
  text around such parts stays `user` text in part order. The `developer` role is stored as
  `system` (`flags.developer_role`). Other part types become `[nontext:<sha8>]`.
- Tool definitions can change between calls of one session (`flags.tools_sets` counts the distinct
  sets), so a trajectory may hold several `tools` messages; each call sends at most one, first.
- A chat span with neither an output message nor input-token usage is a request that failed
  before the model ran (rate limit, gateway or request errors). It is not a call; it is counted in
  `flags.failed_spans` by `error.type` (22,279 such spans in the 2026-12-15 normalize). A span
  with usage but status ERROR is kept as a call (`flags.errored_calls`).
- Drops: `no_calls` (no chat span survives; 3 sessions on 2026-12-15), `duplicate` (a session id
  seen in an earlier file; none), `parse_error` (none).
- Task ids: the dataset publishes none. `session_id` is `<run_id>_<conversation id>` and the second
  half never repeats across runs, and SWE-bench instance ids do not appear in the first prompt of
  any swebench session. All six benchmarks therefore use the trajectory key for the split
  (`split-check` prints the key per benchmark). Consequences: no task-paired contrast across
  harnesses or models within D2, and a SWE-bench task can be `dev` in D1 and `main` in D2.
- `final_transcript` is left empty; the derived final transcript (`final_kind = derived`) is built
  by the reconstruction step.
- Memory: rows are read one at a time with `iter_batches(batch_size=1, use_threads=False)`;
  normalize peaked at 1,737,670,656 bytes RSS (whole 10-row groups peaked at 2,927,378,432).

## Tokenizers

Fetched by `cachetrace fetch-tokenizer all` into `~/.cache/cachetrace/tok/<name>/`; each file gets
a manifest row, and every load re-checks the pinned sha256.

| Name | Source | Revision | Files | sha256 | License |
|---|---|---|---|---|---|
| `qwen3` | Hugging Face `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | `tokenizer.json` (11,422,654 bytes), `tokenizer_config.json` | `tokenizer.json`: `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` | Apache-2.0 |
| `o200k` | tiktoken `o200k_base`, `https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken` | ETag at fetch time | the BPE file, stored under tiktoken's cache name so `TIKTOKEN_CACHE_DIR` finds it offline | `446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d` (the hash tiktoken pins) | MIT |

The `qwen3` `tokenizer.json` has the same sha256 as the one in `mlx-community/Qwen3-0.6B-4bit`,
the replay model, so analysis token ids are the ids that model sees.

Rendering choices that touch the datasets:
- D1 (`mini_v2`, `mini_v2_retest`) sets `render_tools = false`: only the two GPT entries record
  tool definitions, so every D1 render leaves them out and renders stay comparable across the
  twelve entries. The static tool-definition prefix is therefore not part of D1 token counts.
- D2 renders its tool definitions (they are recorded per call).
