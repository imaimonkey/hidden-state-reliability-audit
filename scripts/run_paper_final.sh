#!/bin/bash
#SBATCH --job-name=provenance_pfinal
#SBATCH --output=logs/paper_final_%j.out
#SBATCH --error=logs/paper_final_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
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

abs_path() {
  local value="$1"
  if [[ "$value" = /* ]]; then
    echo "$value"
  else
    echo "$ROOT_DIR/$value"
  fi
}

ROOT_CANDIDATE="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}"
ROOT_DIR="$(find_repo_root "$ROOT_CANDIDATE")" || {
  echo "Could not locate repo root from '$ROOT_CANDIDATE'."
  exit 1
}
cd "$ROOT_DIR"

mkdir -p "$ROOT_DIR/logs" "$ROOT_DIR/results" "$ROOT_DIR/provenance_gsm8k/outputs/runs"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "python not found on PATH"
  exit 1
fi

PAPER_FINAL_ACTION="${PAPER_FINAL_ACTION:-run}"
PAPER_FINAL_SKIP_EXISTING="${PAPER_FINAL_SKIP_EXISTING:-0}"
PAPER_FINAL_ALLOW_UNREADY="${PAPER_FINAL_ALLOW_UNREADY:-0}"
PAPER_FINAL_PROTOCOL_PATH="${PAPER_FINAL_PROTOCOL_PATH:-provenance_gsm8k/configs/proof_protocol_zeroshot_paper_final.yaml}"
PAPER_FINAL_STATUS_DIR="${PAPER_FINAL_STATUS_DIR:-results/proof_setup_paper_final}"
PAPER_FINAL_REPORT_DIR="${PAPER_FINAL_REPORT_DIR:-results/proof_zs_paper_final}"

PROTOCOL_ABS="$(abs_path "$PAPER_FINAL_PROTOCOL_PATH")"
STATUS_DIR_ABS="$(abs_path "$PAPER_FINAL_STATUS_DIR")"
REPORT_DIR_ABS="$(abs_path "$PAPER_FINAL_REPORT_DIR")"
STATUS_JSON="$STATUS_DIR_ABS/proof_setup_status.json"

echo "=========================================="
echo "Provenance Paper Final Wrapper"
echo "Action:          $PAPER_FINAL_ACTION"
echo "Protocol:        $PROTOCOL_ABS"
echo "Status dir:      $STATUS_DIR_ABS"
echo "Report dir:      $REPORT_DIR_ABS"
echo "Skip existing:   $PAPER_FINAL_SKIP_EXISTING"
echo "Job ID:          ${SLURM_JOB_ID:-local}"
echo "Host:            $(hostname)"
echo "=========================================="

echo "[paper-final] doctor"
"$PYTHON_BIN" scripts/proof_ready.py doctor \
  --output-dir "$STATUS_DIR_ABS" \
  --protocol "$PROTOCOL_ABS"

READY_FOR_EXECUTION="$("$PYTHON_BIN" - "$STATUS_JSON" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
print("1" if payload.get("ready_for_execution") else "0")
PY
)"

if [[ "$READY_FOR_EXECUTION" != "1" && "$PAPER_FINAL_ALLOW_UNREADY" != "1" ]]; then
  echo "[paper-final] doctor reported ready_for_execution=false"
  echo "[paper-final] report: $STATUS_DIR_ABS/proof_setup_status.md"
  exit 1
fi

case "$PAPER_FINAL_ACTION" in
  plan|run|submit)
    CMD=("$PYTHON_BIN" "scripts/proof_ready.py" "$PAPER_FINAL_ACTION" "--protocol" "$PROTOCOL_ABS")
    if [[ "$PAPER_FINAL_SKIP_EXISTING" == "1" ]]; then
      CMD+=("--skip-existing")
    fi
    echo "[paper-final] $PAPER_FINAL_ACTION"
    "${CMD[@]}"
    ;;
  bundle|report)
    echo "[paper-final] action=$PAPER_FINAL_ACTION (no matrix execution)"
    ;;
  *)
    echo "Unsupported PAPER_FINAL_ACTION: $PAPER_FINAL_ACTION"
    exit 1
    ;;
esac

echo "[paper-final] report"
"$PYTHON_BIN" scripts/proof_ready.py report \
  --output-dir "$REPORT_DIR_ABS" \
  --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
  --protocol "$PROTOCOL_ABS"

echo "[paper-final] paper-final-report"
"$PYTHON_BIN" scripts/proof_ready.py paper-final-report \
  --output-dir "$REPORT_DIR_ABS" \
  --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
  --protocol "$PROTOCOL_ABS"

echo "[paper-final] done"
echo "[paper-final] status: $STATUS_DIR_ABS/proof_setup_status.md"
echo "[paper-final] report: $REPORT_DIR_ABS/proof_status.md"
echo "[paper-final] summary: $REPORT_DIR_ABS/paper_final_summary.md"
