#!/usr/bin/env bash
set -euo pipefail

# End-to-end runner for Linux/WSL.
# Usage:
#   PYTHON_BIN=/home/feng/miniconda3/envs/disappearing-tensor/bin/python ./run_wsl_end_to_end.sh
# Optional env vars:
#   BUILD_EXTENSION=1      # try building CUDA extension (default: 1)
#   BENCH_ARGS="..."      # override benchmark args
#   SKIP_TESTS=1           # skip pytest

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
BUILD_EXTENSION="${BUILD_EXTENSION:-1}"
SKIP_TESTS="${SKIP_TESTS:-0}"
BENCH_ARGS="${BENCH_ARGS:---device cuda --batch-sizes 1,32,128 --warmup 20 --iters 100}"

cd "$ROOT_DIR"

echo "[1/5] Installing dependencies"
"$PYTHON_BIN" -m pip install -r requirements.txt

echo "[2/5] Running environment check"
"$PYTHON_BIN" -m bench.env_check

if [[ "$BUILD_EXTENSION" == "1" ]]; then
  echo "[3/5] Building CUDA extension (optional)"
  if "$PYTHON_BIN" setup.py build_ext --inplace; then
    echo "[OK] CUDA extension build succeeded"
  else
    echo "[WARN] CUDA extension build failed, benchmark will continue with fallback"
  fi
else
  echo "[3/5] Skipping CUDA extension build"
fi

echo "[4/5] Running benchmark"
"$PYTHON_BIN" -m bench.benchmark $BENCH_ARGS

if [[ "$SKIP_TESTS" == "1" ]]; then
  echo "[5/5] Skipping tests"
else
  echo "[5/5] Running tests"
  "$PYTHON_BIN" -m pytest -q
fi

echo "[DONE] Results: $ROOT_DIR/results/summary.json and $ROOT_DIR/results/summary.md"
