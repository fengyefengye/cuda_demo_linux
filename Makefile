SHELL := /bin/bash

PYTHON_BIN ?= /home/feng/miniconda3/envs/disappearing-tensor/bin/python
BENCH_ARGS ?= --device cuda --batch-sizes 1 --warmup 1 --iters 3 --enable-cudagraph
BUILD_EXTENSION ?= 1
SKIP_TESTS ?= 0

.PHONY: help install env-check build-ext bench plot test run

help:
	@echo "Targets:"
	@echo "  make install      Install Python dependencies"
	@echo "  make env-check    Run benchmark environment checks"
	@echo "  make build-ext    Build CUDA extension in place"
	@echo "  make bench        Run benchmark with BENCH_ARGS"
	@echo "  make plot         Generate benchmark bar chart from results/summary.json"
	@echo "  make test         Run pytest"
	@echo "  make run          End-to-end run via run_wsl_end_to_end.sh"
	@echo "Variables:"
	@echo "  PYTHON_BIN='$(PYTHON_BIN)'"
	@echo "  BENCH_ARGS='$(BENCH_ARGS)'"
	@echo "  BUILD_EXTENSION='$(BUILD_EXTENSION)'"
	@echo "  SKIP_TESTS='$(SKIP_TESTS)'"

install:
	$(PYTHON_BIN) -m pip install -r requirements.txt

env-check:
	$(PYTHON_BIN) -m bench.env_check

build-ext:
	$(PYTHON_BIN) setup.py build_ext --inplace

bench:
	$(PYTHON_BIN) -m bench.benchmark $(BENCH_ARGS)

plot:
	$(PYTHON_BIN) -m bench.plot_comparison --input results/summary.json --output results/latency_throughput_comparison_1_1024.png --analysis-md results/bar_analysis.md

test:
	$(PYTHON_BIN) -m pytest -q

run:
	chmod +x ./run_wsl_end_to_end.sh
	PYTHON_BIN="$(PYTHON_BIN)" BUILD_EXTENSION="$(BUILD_EXTENSION)" SKIP_TESTS="$(SKIP_TESTS)" BENCH_ARGS="$(BENCH_ARGS)" ./run_wsl_end_to_end.sh
