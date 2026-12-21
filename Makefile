PYTHON ?= python
EXP ?= sw_ranking_embedllm
# Fast end-to-end check on a 2000-question sample of EmbedLLM with the small English embedder.
SMOKE_SET = --set data.sample_questions=2000 \
	--set embedder.params.model=BAAI/bge-small-en-v1.5 --set embedder.params.dim=384
# Benchmark groups rotated by `make lobo` (names from eval.benchmark_groups).
LOBO_GROUPS ?= mmlu gpqa medmcqa mathqa asdiv social_iqa piqa gsm8k truthfulqa logiqa
# Extra overrides for every step, e.g. LOBO_SET="$(SMOKE_SET)" for a quick pass.
LOBO_SET ?=

.PHONY: test lint run smoke lobo api ui

test:
	$(PYTHON) -m pytest -q -m "not slow and not network"

lint:
	ruff check --fix . && ruff format .

# Full router cycle for one experiment: make run EXP=logreg_embedllm
run:
	$(PYTHON) -m llmrouter fit --config configs/experiments/$(EXP).yaml
	$(PYTHON) -m llmrouter calibrate --config configs/experiments/$(EXP).yaml
	$(PYTHON) -m llmrouter evaluate --config configs/experiments/$(EXP).yaml

smoke:
	for exp in random sw_ranking logreg; do \
	  cfg=configs/experiments/$${exp}_embedllm.yaml; \
	  $(PYTHON) -m llmrouter fit --config $$cfg $(SMOKE_SET) --set name=$${exp}_smoke && \
	  $(PYTHON) -m llmrouter calibrate --config $$cfg $(SMOKE_SET) --set name=$${exp}_smoke && \
	  $(PYTHON) -m llmrouter evaluate --config $$cfg $(SMOKE_SET) --set name=$${exp}_smoke || exit 1; \
	done
	$(PYTHON) -m llmrouter gate-fit --config configs/experiments/gate_embedllm.yaml $(SMOKE_SET) --set name=gate_smoke
	$(PYTHON) -m llmrouter gate-evaluate --config configs/experiments/gate_embedllm.yaml $(SMOKE_SET) --set name=gate_smoke

# Leave-one-benchmark-out (ADR 0007): one experiment per held-out group,
# named <EXP>_lobo_<group>. make lobo EXP=sw_ranking_embedllm LOBO_GROUPS="gsm8k gpqa"
lobo:
	for group in $(LOBO_GROUPS); do \
	  cfg=configs/experiments/$(EXP)_lobo.yaml; \
	  over="--set data.holdout_groups=[$$group] --set name=$(EXP)_lobo_$$group $(LOBO_SET)"; \
	  $(PYTHON) -m llmrouter fit --config $$cfg $$over && \
	  $(PYTHON) -m llmrouter calibrate --config $$cfg $$over && \
	  $(PYTHON) -m llmrouter evaluate --config $$cfg $$over || exit 1; \
	done

# Router API + Streamlit UI (ADR 0008); start `make api` first, then `make ui` in another shell.
APP_CONFIG ?= configs/serving/app.yaml
api:
	$(PYTHON) -m llmrouter.api --config $(APP_CONFIG)

ui:
	LLMROUTER_CONFIG=$(APP_CONFIG) $(PYTHON) -m streamlit run src/llmrouter/ui/app.py \
	  --server.address 127.0.0.1 --browser.gatherUsageStats false
