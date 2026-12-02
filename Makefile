# Thin wrapper around `zig build` and the squid5090 CLI. Override any variable:
#   make serve PORT=9000 CTX=524288
#   make serve ARGS="--ablation /path/to/ablation.safetensors"

# CUDA toolkit root: derived from nvcc on PATH, else the documented default.
NVCC      := $(shell command -v nvcc 2>/dev/null)
CUDA_PATH ?= $(if $(NVCC),$(patsubst %/bin/nvcc,%,$(realpath $(NVCC))),/usr/local/cuda)
ZIG       ?= zig

MODEL          ?= $(HOME)/models/inkling-2-mini
HOST           ?= 0.0.0.0
PORT           ?= 8000
# Accuracy-first serving for agentic coding: FP8 weights (official MoE precision) and FP8 KV
# at 256K context (~0.006 long-context KLD vs BF16, against ~0.027 for nvfp4/q4). 256K is
# plenty for a coding agent (Switchboard compacts at 85% of the window), and decode stays
# fast: speed falls steeply past ~128K. Max speed / 1M: make serve MODE=nvfp4 KV=q4 CTX=1048576
MODE           ?= fp8
KV             ?= fp8
CTX            ?= 262144
# Thinking effort for requests that don't send reasoning_effort (the engine's own default is
# "none" = thinking level 0). Clients that send one win. "low" is what OpenCode sends itself;
# on agentic coding tasks "high" measured worse (2-3x the tool calls, more wandering, more
# false "fixed" claims), so keep low unless a task needs deep single-shot reasoning.
EFFORT         ?= low
MTP            ?= 7
SPEC_THRESHOLD ?= 0.80
EXACT_CTX      ?= 65536
PROMPT         ?= Write a Python LRU cache with tests.
RUNS           ?= 3
ARGS           ?=

BIN := ./zig-out/bin/squid5090
RUN := LD_LIBRARY_PATH=$(CUDA_PATH)/lib64 $(BIN)

.DEFAULT_GOAL := help
.PHONY: help build serve serve-exact bench health omp clean

help: ## Show targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## /{printf "  %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

build: ## Build zig-out/bin/squid5090
	$(ZIG) build -Dcuda-path=$(CUDA_PATH)

serve: ## Start the OpenAI-compatible API server
	$(RUN) serve $(MODEL) --host $(HOST) --port $(PORT) --mode $(MODE) --kv $(KV) --ctx $(CTX) --mtp $(MTP) --spec-threshold $(SPEC_THRESHOLD) --effort $(EFFORT) $(ARGS)

serve-exact: ## Start the full-precision (exact BF16, mtp=0) API server
	$(RUN) serve $(MODEL) --host $(HOST) --port $(PORT) --mode exact --kv bf16 --ctx $(EXACT_CTX) --mtp 0 $(ARGS)

bench: ## Run the decode benchmark
	$(RUN) bench $(MODEL) --prompt "$(PROMPT)" --mode $(MODE) --kv $(KV) --mtp $(MTP) --max-tokens 1024 --runs $(RUNS) $(ARGS)

health: ## Check the running server
	@curl -fsS http://127.0.0.1:$(PORT)/health && echo

omp: ## Open omp on the served model (needs the squid5090 provider in omp's models.yml)
	omp --model squid5090/inkling-2-mini $(ARGS)

clean: ## Remove build output and cache
	rm -rf zig-out .zig-cache
