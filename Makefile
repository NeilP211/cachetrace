.PHONY: demo demo-check demo-hero dev-all freeze results-part1 figures-part1 tables-part1 results-part2 e6-main figures-part2 claims pack paper smoke test test-long lint style check fetch-d1 normalize-d1 fetch-d2 normalize-d2 fetch-d3d5 normalize-d3d5 fetch-d4 normalize-d4 fetch-tok verify-tokens provider tables counterfactual breaks fetch-model replay replay-main-export replay-main-build

SPLIT ?= dev
DATASETS ?= mini_v2
TOKENIZER ?= qwen3
# qwen38 is the D4 teacher's tokenizer and is checked with its own chat template by default.
RENDERER ?= $(if $(filter qwen38,$(TOKENIZER)),native_jinja,chatml_generic)

test:
	uv run pytest -q

# Oracle 4 at 50,000 generated fleets: the fast simulator against the reference.
test-long:
	CACHETRACE_DIFF_EXAMPLES=50000 uv run pytest -q tests/test_sim_cache.py -k differential

lint:
	uv run ruff check .
	uv run ruff format --check .

style:
	uv run python tools/check_style.py

check: lint style test

# Every step of the pipeline on ten dev tasks, in a temporary workspace (tools/smoke.py).
smoke:
	uv run python tools/smoke.py

fetch-d1:
	uv run cachetrace fetch mini_v2
	uv run cachetrace fetch mini_v2_retest

normalize-d1:
	uv run cachetrace normalize mini_v2 --split all
	uv run cachetrace normalize mini_v2_retest --split all

fetch-d2:
	uv run cachetrace fetch exgentic_v2

normalize-d2:
	uv run cachetrace normalize exgentic_v2 --split all

fetch-d3d5:
	uv run cachetrace fetch sweagent lmcache

normalize-d3d5:
	uv run cachetrace normalize sweagent lmcache --split all

fetch-d4:
	uv run cachetrace fetch open_swe_traces

normalize-d4:
	uv run cachetrace normalize open_swe_traces --split all

# T1 and T2 from the ledger in the data cache; the snapshot is committed.
tables:
	uv run python tools/make_tables.py snapshot
	uv run python tools/make_tables.py T1 T2

fetch-tok:
	uv run cachetrace fetch-tokenizer all

verify-tokens:
	uv run cachetrace verify-tokens --split $(SPLIT) --datasets $(DATASETS) --tokenizer $(TOKENIZER) --renderer $(RENDERER)

provider:
	uv run cachetrace provider --split $(SPLIT)
	uv run python figures/f5_provider.py --split $(SPLIT)

counterfactual:
	uv run cachetrace transform-check --dataset sweagent --entry 20250511_sweagent_lm_32b --split $(SPLIT)
	uv run cachetrace counterfactual --split $(SPLIT) --datasets $(DATASETS)
	uv run python figures/f4_counterfactual.py --split $(SPLIT)

breaks:
	uv run cachetrace breaks --split $(SPLIT)
	uv run python tools/make_tables.py T4 --split $(SPLIT)
	uv run python figures/f3_breaks.py --split $(SPLIT)

fetch-model:
	uv run cachetrace fetch-model qwen3_0_6b_4bit

# E7 on the mlx-lm oracle (needs the engine extra and the replay model).
replay:
	uv run cachetrace replay-export --set rs1 --split $(SPLIT) --cut 6000 --token-budget 400000 --out ~/.cache/cachetrace/replay/rs1_$(SPLIT).jsonl.gz
	uv run --extra engine cachetrace replay-run --engine mlx --trace ~/.cache/cachetrace/replay/rs1_$(SPLIT).jsonl.gz
	uv run cachetrace replay-compare --engine mlx --trace ~/.cache/cachetrace/replay/rs1_$(SPLIT).jsonl.gz --negative-controls
	uv run python figures/f8_engine.py --split $(SPLIT) --engine mlx

# The quiet run of E7 on the main split (docs/engines.md): export the sets, start the detached job
# with `cachetrace replay-quiet launch`, and once `replay-quiet status` says complete, build.
replay-main-export:
	uv run cachetrace replay-export --set rs1 --split main --cut 12000 --token-budget 2000000
	uv run cachetrace replay-export --set rs2 --split main

replay-main-build:
	uv run cachetrace replay-quiet build --split main
	uv run python figures/f8_engine.py --split main
	uv run python tools/make_tables.py T5

# ---------------------------------------------------------------- freeze and main run (part 1)

# E1 runs qwen3 and o200k on every dataset, and qwen38 with the teacher's template on D4 only.
E1_DATASETS = mini_v2,exgentic_v2,sweagent,lmcache,open_swe_traces
FLEET_CHECK = --dataset mini_v2 --concurrency 16 --capacity-x 0.5,1,2,inf --policy lru,clairvoyant --block 64

# Every experiment on dev at the code about to be frozen; each prints est_main_s (PROVISIONAL).
# E6 runs the M7 check cell, which prints the estimate for the whole tiered grid.
dev-all:
	uv run cachetrace census --split dev --datasets $(E1_DATASETS) --tokenizers qwen3,o200k
	uv run cachetrace census --split dev --datasets open_swe_traces --tokenizers qwen38 --renderer native_jinja
	uv run cachetrace gap --split dev
	uv run cachetrace breaks --split dev
	uv run cachetrace provider --split dev
	uv run cachetrace counterfactual --split dev --datasets mini_v2,open_swe_traces
	uv run cachetrace fleet --split dev $(FLEET_CHECK)

# Tag the committed plan, then write and commit results/FREEZE with the tagged commit.
freeze:
	@test -z "$$(git status --porcelain)" || { echo "commit everything before the freeze"; exit 1; }
	@test ! -e results/FREEZE || { echo "results/FREEZE exists already"; exit 1; }
	@test -z "$$(git ls-files results/main)" || { echo "main results exist already"; exit 1; }
	git tag prereg-freeze
	git rev-list -n1 prereg-freeze > results/FREEZE
	git add results/FREEZE
	git commit -m "Freeze the analysis plan"
	git push origin HEAD prereg-freeze

# E5, E2, E3 and E1 on the main split, cheapest first. Every step is resumable: token checks
# whose recorded run is current are skipped and finished cells come from the work cache.
VERIFY_MAIN = uv run cachetrace verify-tokens --split main --skip-verified
results-part1:
	$(VERIFY_MAIN) --datasets mini_v2,sweagent,lmcache,exgentic_v2 --tokenizer qwen3
	uv run cachetrace provider --split main
	uv run cachetrace gap --split main
	uv run cachetrace breaks --split main
	$(VERIFY_MAIN) --datasets open_swe_traces --tokenizer qwen3
	uv run cachetrace census --split main --datasets $(E1_DATASETS) --tokenizers qwen3,o200k
	$(VERIFY_MAIN) --datasets open_swe_traces --tokenizer qwen38 --renderer native_jinja
	uv run cachetrace census --split main --datasets open_swe_traces --tokenizers qwen38 --renderer native_jinja

figures-part1:
	uv run python figures/f1_census.py --split main
	uv run python figures/f2_gap.py --split main
	uv run python figures/f3_breaks.py --split main
	uv run python figures/f5_provider.py --split main

tables-part1:
	uv run python tools/make_tables.py T1 T2 T3 T4

# ---------------------------------------------------------------- main run (part 2)

# E4, then E6 as two worker processes (one shard each, cells assigned longest first), then one
# run without shards that collects every cell from the work cache and writes the result files.
# Every step is resumable: finished cells come from the work cache. `make e6-main
# E6_DATASETS=mini_v2,exgentic_v2,lmcache` runs the recorded-timing datasets alone, before D4.
E6_DATASETS = mini_v2,exgentic_v2,lmcache,open_swe_traces
FLEET_MAIN = uv run cachetrace fleet --split main --dataset $(E6_DATASETS)
results-part2:
	uv run cachetrace transform-check --dataset sweagent --entry 20250511_sweagent_lm_32b --split main
	uv run cachetrace counterfactual --split main --datasets mini_v2,open_swe_traces
	$(MAKE) e6-main

e6-main:
	$(FLEET_MAIN) --shard 1/2 & w1=$$!; $(FLEET_MAIN) --shard 2/2; s2=$$?; wait $$w1; s1=$$?; \
		test $$s1 -eq 0 && test $$s2 -eq 0
	$(FLEET_MAIN)

figures-part2:
	uv run python figures/f4_counterfactual.py --split main
	uv run python figures/f6_capacity.py --split main
	uv run python figures/f7_ttl.py --split main

claims:
	uv run python tools/make_claims.py --check --check-freeze

# ---------------------------------------------------------------- results pack

# Every table, the claim outline, the threats list and the README results table, from committed
# files only (no data cache needed). `git status` is clean after it when nothing changed.
pack:
	uv run python tools/make_tables.py T1 T2 T3 T4 T5 T6 T7 README
	uv run python tools/make_claims.py --write
	uv run python tools/make_threats.py
	uv run python tools/make_demo.py

# The skeleton with figures, tables and empty prose slots (needs tectonic).
paper:
	cd paper && tectonic main.tex

# ---------------------------------------------------------------- demo page

# Checks the page against the results, then serves it on http://127.0.0.1:8765.
demo:
	uv run python tools/make_demo.py --serve

demo-check:
	uv run python tools/make_demo.py --check

# The README image, captured from the served page (needs Google Chrome).
demo-hero:
	uv run python tools/capture_hero.py
