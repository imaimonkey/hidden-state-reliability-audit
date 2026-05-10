#!/bin/bash
#SBATCH --job-name=prov_voc_prep
#SBATCH --output=logs/value_of_compute_prep_%j.out
#SBATCH --error=logs/value_of_compute_prep_%j.err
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

VOC_PREP_MODE="${VOC_PREP_MODE:-report}"
VOC_CORE_PROTOCOL="${VOC_CORE_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_value_of_compute_core.yaml}"
VOC_SETUP_DIR="${VOC_SETUP_DIR:-results/proof_setup_value_of_compute_core}"
VOC_REPORT_DIR="${VOC_REPORT_DIR:-results/proof_value_of_compute_core}"

echo "[value-of-compute] validate setup"
"$PYTHON_BIN" scripts/proof_ready.py doctor \
  --output-dir "$VOC_SETUP_DIR" \
  --protocol "$VOC_CORE_PROTOCOL"

echo "[value-of-compute] build aggregate report"
"$PYTHON_BIN" scripts/proof_ready.py value-of-compute-report \
  --output-dir "$VOC_REPORT_DIR" \
  --protocol "$VOC_CORE_PROTOCOL"

READY_FOR_EXECUTION="$("$PYTHON_BIN" - "$VOC_SETUP_DIR/proof_setup_status.json" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("1" if payload.get("ready_for_execution") else "0")
PY
)"

echo "[value-of-compute] setup:  $VOC_SETUP_DIR/proof_setup_status.md"
echo "[value-of-compute] report: $VOC_REPORT_DIR/value_of_compute_report.md"

if [[ "$VOC_PREP_MODE" == "gate" && "$READY_FOR_EXECUTION" != "1" ]]; then
  echo "[value-of-compute] gate failed: repo is not ready for the next value-of-compute batch."
  exit 1
fi

echo "[value-of-compute] done"
