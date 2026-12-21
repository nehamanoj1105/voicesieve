# voicesieve
UV      ?= uv
CONFIG  ?= configs/default.yaml
# CUDA 12.8 wheels if an NVIDIA GPU is visible, CPU wheels otherwise
TORCH   ?= $(shell command -v nvidia-smi >/dev/null 2>&1 && echo cu128 || echo cpu)
# plain `uv run` would re-sync to default extras (dropping torch); always run without syncing
RUN     := $(UV) run --no-sync

.PHONY: help install lint format test test-slow smoke run report clean docker

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-10s %s\n", $$1, $$2}'

install: ## uv sync (torch extra auto-detected; adds ray + elevenlabs sdk)
	$(UV) sync --extra $(TORCH) --extra ray --extra elevenlabs

lint: ## ruff lint + format check
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format: ## auto-fix lint and formatting
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

test: ## fast unit tests (no network)
	$(RUN) pytest

test-slow: ## tests that download models
	$(RUN) pytest -m slow

smoke: ## end-to-end on the 73-clip sample (what CI runs)
	$(RUN) voicesieve run --config configs/ci.yaml

run: ## full pipeline + evaluation + report
	$(RUN) voicesieve run --config $(CONFIG)

report: ## re-render report from an existing run
	$(RUN) voicesieve report --config $(CONFIG)

docker: ## CPU image
	docker build -t voicesieve:latest .

clean: ## remove run outputs (keeps downloaded/prepared data)
	rm -rf runs/*
