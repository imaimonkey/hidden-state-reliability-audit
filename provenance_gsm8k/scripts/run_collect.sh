#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="${CONFIG_PATH:-provenance_gsm8k/configs/default.yaml}"
RUN_DIR="${RUN_DIR:-}"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "python/python3 not found on PATH"
  exit 1
fi

if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$("$PYTHON_BIN" - "$CONFIG_PATH" <<'PY'
import sys
from provenance_gsm8k.src.utils.io import load_yaml, init_run_dir
cfg = load_yaml(sys.argv[1])
print(init_run_dir(cfg))
PY
)"
fi

echo "[run_collect] RUN_DIR=$RUN_DIR"
"$PYTHON_BIN" -m provenance_gsm8k.src.collect.collect_hidden --config "$CONFIG_PATH" --run-dir "$RUN_DIR"
