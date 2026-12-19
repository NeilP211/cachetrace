.PHONY: test test-long lint style check fetch-d1 normalize-d1 fetch-d2 normalize-d2 fetch-d3d5 normalize-d3d5 fetch-d4 normalize-d4 fetch-tok verify-tokens provider tables counterfactual breaks fetch-model replay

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

tables:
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
