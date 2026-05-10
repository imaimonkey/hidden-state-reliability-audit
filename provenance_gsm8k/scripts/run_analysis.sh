#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="${CONFIG_PATH:-provenance_gsm8k/configs/default.yaml}"
RUN_DIR="${RUN_DIR:-}"

if [[ -z "$RUN_DIR" ]]; then
  echo "RUN_DIR is required for run_analysis.sh"
  exit 1
fi

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "python/python3 not found on PATH"
  exit 1
fi

"$PYTHON_BIN" -m provenance_gsm8k.src.analysis.within_bin --config "$CONFIG_PATH" --run-dir "$RUN_DIR"
"$PYTHON_BIN" -m provenance_gsm8k.src.analysis.predictive_models --config "$CONFIG_PATH" --run-dir "$RUN_DIR"
"$PYTHON_BIN" -m provenance_gsm8k.src.analysis.build_report --run-dir "$RUN_DIR"
