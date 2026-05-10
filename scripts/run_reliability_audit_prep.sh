#!/bin/bash
#SBATCH --job-name=hs_audit_prep
#SBATCH --output=logs/reliability_audit_prep_%j.out
#SBATCH --error=logs/reliability_audit_prep_%j.err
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

AUDIT_PREP_MODE="${AUDIT_PREP_MODE:-report}"
AUDIT_CORE_PROTOCOL="${AUDIT_CORE_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_reliability_audit_core.yaml}"
AUDIT_TRANSFER_PROTOCOL="${AUDIT_TRANSFER_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_reliability_audit_transfer.yaml}"
AUDIT_SETUP_DIR="${AUDIT_SETUP_DIR:-results/reliability_audit/core/setup}"
AUDIT_REPORT_DIR="${AUDIT_REPORT_DIR:-results/reliability_audit/report}"

echo "[audit] validate setup"
"$PYTHON_BIN" scripts/proof_ready.py doctor \
  --output-dir "$AUDIT_SETUP_DIR" \
  --protocol "$AUDIT_CORE_PROTOCOL"

echo "[audit] build aggregate report"
"$PYTHON_BIN" scripts/proof_ready.py audit-report \
  --output-dir "$AUDIT_REPORT_DIR" \
  --core-protocol "$AUDIT_CORE_PROTOCOL" \
  --transfer-protocol "$AUDIT_TRANSFER_PROTOCOL"

READY_FOR_EXECUTION="$("$PYTHON_BIN" - "$AUDIT_SETUP_DIR/proof_setup_status.json" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("1" if payload.get("ready_for_execution") else "0")
PY
)"

echo "[audit] setup:  $AUDIT_SETUP_DIR/proof_setup_status.md"
echo "[audit] report: $AUDIT_REPORT_DIR/reliability_audit_report.md"

if [[ "$AUDIT_PREP_MODE" == "gate" && "$READY_FOR_EXECUTION" != "1" ]]; then
  echo "[audit] gate failed: repo is not ready for the next audit batch."
  exit 1
fi

echo "[audit] done"
