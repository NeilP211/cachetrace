# Datasets

Everything is fetched by `cachetrace fetch <dataset>` into `~/.cache/cachetrace/` and never
committed. Every file gets a row in `~/.cache/cachetrace/manifest.jsonl` with url, ETag or revision,
bytes, sha256 and fetch time. Hard cap for the whole cache: 8.0 GB (raised from 7.5 GB on 2026-12-19 for the replay model). Requests send a generic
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
- It is not a second run. On all 169 main-split tasks both uploads have the same usage sequence
  (`results/main/e5_provider.json`, `retest`), so the comparison says nothing about how much delivery
  moves between runs and no claim uses it.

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

## D3 `sweagent`: SWE-agent runs with exact per-step inputs

- Source: public bucket `https://swe-bench-submissions.s3.amazonaws.com/`, prefix
  `verified/<entry>/trajs/` (flat `<iid>.traj` or nested `<iid>/<iid>.traj`; both are listed and
  the key is kept as listed). Revision: S3 ETag per file, in the manifest.
- Entries and selection (each entry selected on its own): `20250511_sweagent_lm_32b` 200 ids,
  `20250522_sweagent_claude-4-sonnet-20250514` 100, `20250804_codesweep_sweagent_kimi_k2_instruct`
  100; the lowest `sha1(iid)` among listed ids whose file is at most 40,000,000 bytes. The size rule
  excluded one claude-4-sonnet id (ledger `selection.over_cap_in_entry`). Planned and fetched
  2026-12-17: 400 files, 2,064,543,279 bytes. Dataset cap 2.2 GB (raised from 1.6 GB on
  2026-12-15 because the specified selection plans 2.06 GB).
- License: no license file. Local use only; aggregates only.
- Exactness: `exact`. Final transcript: the published unprocessed `history`
  (`flags.final_kind = "published"`).

### Layouts handled by `loaders/sweagent_traj.py`

- `query` (claude-4-sonnet, kimi; history processor `cache_control`): step i holds the input of
  model call i as sent. Cache markers (`cache_control` on a message and on its text parts) are
  removed, list content is joined, so a moved marker is not a content change; marker positions are
  kept per call in `flags.cache_control_positions`.
- `messages` (lm_32b; history processor `last_n_observations`, n = 5): step i holds the processed
  history after step i, which already ends with step i's own action and observation. So call 0's
  input is the system and task messages (the first two of step 0's list, which must hold exactly
  four) and call i's input is the list stored at step i-1. Checked on all 200 files: step 0 holds 4
  messages, and the list grows by 2 per step except where the scaffold did not append a response.
- Steps written by an autosubmission after an error (thought `Exit due to ...`; in the `query`
  layout their input is `[{}]`) are not model calls (`flags.autosubmit_steps`). `hidden_calls` is
  `info.model_stats.api_calls` minus the calls kept.
- The output of call i is the assistant message right after its input in the next stored list or
  in `history`, when its thought and action equal the step's; otherwise (`messages` layout) the
  step's raw `response`, which is what the history stores as content for that scaffold.
- Unknown message keys or roles fail the file (`parse_error`). `normalize` exits 1 if an entry has
  no file with `messages` or `query`.
- Normalize 2026-12-17: 400 listed, 400 kept; calls lm_32b 8,498, claude-4-sonnet 6,068, kimi
  2,940; autosubmit steps 78, 4, 18; hidden calls 71, 3, 10.

## D4 `open_swe_traces`: Open-SWE-Traces, five harnesses, final message lists

- Source: Hugging Face `nvidia/Open-SWE-Traces`, revision
  `ff9795fd83e47a856aacbbe8c3775ba5ec3100c8`, license CC BY 4.0.
- Directories: `data/<harness>/qwen38_27b/scale-swe/` (teacher Qwen3.8-27B) for the harnesses
  claudecode, minisweagent, opencode, openhands and sweagent, and the files directly under
  `data/<harness>/qwen38_flash_next/scale-swe/`. The flash_next directories also hold
  `thinking-low/` and `thinking-medium/` subfolders; the plan lists them and does not fetch them.
- Exactness: `reconstructed`. Rows carry the final `messages` list (role, content,
  reasoning_content, tool_calls; tool messages have no call id) and `tools` (a list of JSON tool
  definitions). There are no per-call inputs, timestamps or token counts, so calls come from
  `reconstruct.append_only` and every trajectory is labeled `reconstructed`
  (`final_kind = published`).
- Scaffold configuration: neither the dataset card at this revision nor `metadata` (category,
  teacher_model, reference_patch, model_patch) states harness versions or history processing; the
  loader records `metadata_keys` and `scaffold_config_in_metadata` per trajectory.
- Split key: task, `sha1("scale-swe:" + instance_id)`.

### Row-group plan (`cachetrace fetch open_swe_traces --plan`)

The planner lists each directory at the pinned revision, reads every shard footer with range
requests, enumerates all (shard, row group) pairs in path order, shuffles them with
`random.Random("20261214:<harness>/<teacher>")` and takes them in that order until at least 12
row groups (qwen38_27b; 4 for flash_next) and, for qwen38_27b, 2,600 rows are selected. Only the
columns `instance_id, trajectory_id, repo, license, language, messages, tools, resolved,
metadata.category, metadata.teacher_model, hf_dataset_name` are read (the patch columns are about
17% of a shard and are not needed). Planned bytes are the compressed sizes of those column chunks;
each row group is stored as one local parquet file (zstd level 9) under
`raw/open_swe_traces/<harness>/<teacher>/`, and its manifest row records the source bytes, row
count and the sha256 of the local file. Total planned 1,188,448,712 bytes (cap 1,400,000,000);
local files 946,236,168 bytes.

| Entry | Shards | Row groups listed | Rows listed | Picked | Rows | Planned bytes | Picks (shard/row group) |
|---|---|---|---|---|---|---|---|
| `claudecode/qwen38_27b` | 7 | 71 | 15081 | 13 | 2631 | 166611267 | 00000-of-00007/rg00, 00000-of-00007/rg01, 00000-of-00007/rg06, 00001-of-00007/rg02, 00001-of-00007/rg06, 00001-of-00007/rg09, 00002-of-00007/rg00, 00002-of-00007/rg08, 00003-of-00007/rg03, 00003-of-00007/rg12, 00004-of-00007/rg05, 00004-of-00007/rg11, 00006-of-00007/rg00 |
| `minisweagent/qwen38_27b` | 22 | 216 | 53553 | 12 | 2929 | 171753734 | 00002-of-00022/rg01, 00003-of-00022/rg07, 00004-of-00022/rg04, 00005-of-00022/rg08, 00007-of-00022/rg05, 00008-of-00022/rg04, 00008-of-00022/rg06, 00011-of-00022/rg06, 00016-of-00022/rg01, 00019-of-00022/rg01, 00019-of-00022/rg06, 00019-of-00022/rg09 |
| `opencode/qwen38_27b` | 7 | 61 | 15562 | 12 | 3076 | 181739762 | 00000-of-00007/rg00, 00000-of-00007/rg03, 00000-of-00007/rg07, 00000-of-00007/rg09, 00001-of-00007/rg02, 00001-of-00007/rg09, 00002-of-00007/rg00, 00002-of-00007/rg06, 00004-of-00007/rg02, 00004-of-00007/rg03, 00006-of-00007/rg00, 00006-of-00007/rg01 |
| `openhands/qwen38_27b` | 6 | 67 | 12541 | 14 | 2721 | 191000515 | 00000-of-00006/rg07, 00000-of-00006/rg09, 00001-of-00006/rg09, 00002-of-00006/rg00, 00002-of-00006/rg10, 00002-of-00006/rg11, 00002-of-00006/rg14, 00003-of-00006/rg02, 00004-of-00006/rg01, 00004-of-00006/rg04, 00004-of-00006/rg05, 00004-of-00006/rg08, 00004-of-00006/rg09, 00004-of-00006/rg10 |
| `sweagent/qwen38_27b` | 7 | 70 | 15727 | 13 | 2762 | 187400198 | 00000-of-00007/rg01, 00000-of-00007/rg07, 00002-of-00007/rg03, 00002-of-00007/rg08, 00003-of-00007/rg01, 00003-of-00007/rg07, 00003-of-00007/rg10, 00004-of-00007/rg08, 00005-of-00007/rg03, 00005-of-00007/rg06, 00005-of-00007/rg07, 00006-of-00007/rg01, 00006-of-00007/rg03 |
| `claudecode/qwen38_flash_next` | 7 | 63 | 15382 | 4 | 859 | 57598317 | 00000-of-00007/rg06, 00001-of-00007/rg09, 00002-of-00007/rg02, 00005-of-00007/rg09 |
| `minisweagent/qwen38_flash_next` | 7 | 63 | 16063 | 4 | 1094 | 62051107 | 00000-of-00007/rg04, 00000-of-00007/rg07, 00001-of-00007/rg07, 00002-of-00007/rg02 |
| `opencode/qwen38_flash_next` | 7 | 40 | 16171 | 4 | 1436 | 51391738 | 00001-of-00007/rg01, 00003-of-00007/rg03, 00005-of-00007/rg05, 00005-of-00007/rg06 |
| `openhands/qwen38_flash_next` | 6 | 53 | 13271 | 4 | 1074 | 59607718 | 00000-of-00006/rg04, 00000-of-00006/rg07, 00001-of-00006/rg01, 00001-of-00006/rg03 |
| `sweagent/qwen38_flash_next` | 7 | 63 | 15593 | 4 | 1036 | 59294356 | 00001-of-00007/rg05, 00004-of-00007/rg00, 00005-of-00007/rg07, 00006-of-00007/rg00 |

### Markers recorded by `loaders/open_swe_traces.py`

Observation messages (tool turns and user turns after the task) are searched for two kinds of
marker, by name:
- history elision (an earlier observation replaced by a placeholder): `sweagent_last_n`
  (SWE-agent `last_n_observations` marker), `tool_result_cleared`, `earlier_output_omitted`;
  stored in `flags.elision_markers_seen`;
- truncation of one long observation when it was produced (append-only safe):
  `response_clipped`, `output_truncated`, `n_omitted`; stored in `flags.truncation_markers_seen`.

`normalize` prints per entry whether any elision marker was seen. The patterns are a search list,
not a classifier: no match means none of these templates appears, not that no history processing
happened.

## D5 `lmcache`: LMCache agentic traces

- Source: Hugging Face dataset `sammshen/lmcache-agentic-traces`, revision
  `6e043b9e89865df3aec19fd5679286b683bfd70e`, files `data/train-00000-of-00005.parquet` and
  `data/train-00001-of-00005.parquet` (502,376,957 + 555,802,662 bytes, LFS sha256 checked). Cap
  1.1 GB.
- License: CC BY 4.0.
- Exactness: `exact`: each row is one request with its full message list (`input`).
- Columns `session_id, model, input, output_length, pre_gap`; `pre_gap` is seconds of idle time
  before the request (stored per call in `flags.pre_gap_s`; 0 on every first request).
  `output_length` becomes `Usage.completion`. No timestamps, no prompt or cached counts.
- Content of the two shards: 9,952 rows, 268 sessions, all rows of a session contiguous, one model
  (`minimax-m2.5`), system prompt of OpenHands (`scaffold = "openhands"`, detected from the system
  prompt). Session ids are `swebench__<instance id>__minimax`, so the SWE-bench instance id is the
  task id and D5 shares the task split with D1 and D3.
- Incomplete sessions: the last session of the last fetched shard may continue in the next shard
  and is dropped as `incomplete_session` (1 session). A session spanning the two fetched shards is
  kept whole. 267 sessions and 9,946 calls are kept. Rows are read 16 at a time.
- The output of request k is the assistant message request k+1 appends after request k's input;
  the last request's output text is not published.

## Tokenizers

Fetched by `cachetrace fetch-tokenizer all` into `~/.cache/cachetrace/tok/<name>/`; each file gets
a manifest row, and every load re-checks the pinned sha256.

| Name | Source | Revision | Files | sha256 | License |
|---|---|---|---|---|---|
| `qwen3` | Hugging Face `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | `tokenizer.json` (11,422,654 bytes), `tokenizer_config.json` | `tokenizer.json`: `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` | Apache-2.0 |
| `qwen38` | Hugging Face `Qwen/Qwen3.8-27B` (the D4 teacher) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `tokenizer.json` (12,809,320 bytes), `tokenizer_config.json`, `chat_template.jinja` (9,004 bytes) | `tokenizer.json`: `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`; `chat_template.jinja`: `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` | Apache-2.0 |
| `o200k` | tiktoken `o200k_base`, `https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken` | ETag at fetch time | the BPE file, stored under tiktoken's cache name so `TIKTOKEN_CACHE_DIR` finds it offline | `446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d` (the hash tiktoken pins) | MIT |

The `qwen3` `tokenizer.json` has the same sha256 as the one in `mlx-community/Qwen3-0.6B-4bit`,
the replay model, so analysis token ids are the ids that model sees.

Rendering choices that touch the datasets:
- D1 (`mini_v2`, `mini_v2_retest`) sets `render_tools = false`: only the two GPT entries record
  tool definitions, so every D1 render leaves them out and renders stay comparable across the
  twelve entries. The static tool-definition prefix is therefore not part of D1 token counts.
- D2 renders its tool definitions (they are recorded per call).
- D4 renders its tool definitions (one `tools` message first in every reconstructed call).
- D4 is also rendered with `native_jinja`, the teacher's own `chat_template.jinja` with the
  template's default options, tokenized with `qwen38` (Census and T3 label these cells). Every D4
  tool-call argument string in the dev split parses to a JSON object, as the template requires;
  any other value stops the render with an error.
