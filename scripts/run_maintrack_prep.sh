#!/bin/bash
#SBATCH --job-name=provenance_mainprep
#SBATCH --output=logs/maintrack_prep_%j.out
#SBATCH --error=logs/maintrack_prep_%j.err
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=9999:00:00
#SBATCH --nodelist=server2

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

find_repo_root() {
  local start_dir="$1"
  local dir="$start_dir"
  local remaining=8
  while ((remaining > 0)); do
    if [[ -f "$dir/pyproject.toml" && -d "$dir/provenance_gsm8k" ]]; then
      echo "$dir"
      return 0
    fi
    local parent
    parent="$(cd -- "$dir/.." && pwd)"
    [[ "$parent" == "$dir" ]] && break
    dir="$parent"
    remaining=$((remaining - 1))
  done
  return 1
}

ROOT_CANDIDATE="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}"
ROOT_DIR="$(find_repo_root "$ROOT_CANDIDATE")" || {
  echo "Could not locate repo root from '$ROOT_CANDIDATE'."
  exit 1
}
cd "$ROOT_DIR"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "python not found on PATH"
  exit 1
fi

MAINTRACK_PREP_MODE="${MAINTRACK_PREP_MODE:-report}"
FINAL_STATE_DIR="${MAINTRACK_FINAL_STATE_DIR:-results/final_state}"
STATE_DIR="${MAINTRACK_STATE_DIR:-results/maintrack_state}"

echo "[maintrack] refresh final-state bundle"
"$PYTHON_BIN" scripts/proof_ready.py final-state-report \
  --output-dir "$FINAL_STATE_DIR"

echo "[maintrack] build pre-batch state report"
"$PYTHON_BIN" scripts/proof_ready.py maintrack-state \
  --output-dir "$STATE_DIR"

READY_FOR_GPU_BATCH="$("$PYTHON_BIN" - "$STATE_DIR/maintrack_state_summary.json" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("1" if payload.get("ready_for_maintrack_gpu_batch") else "0")
PY
)"

echo "[maintrack] final-state: $FINAL_STATE_DIR/final_state_summary.md"
echo "[maintrack] pre-batch:  $STATE_DIR/maintrack_state_summary.md"

if [[ "$MAINTRACK_PREP_MODE" == "gate" && "$READY_FOR_GPU_BATCH" != "1" ]]; then
  echo "[maintrack] gate failed: repo is not ready for the next main-track GPU batch."
  exit 1
fi

echo "[maintrack] done"
