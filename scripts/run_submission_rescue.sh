#!/bin/bash
#SBATCH --job-name=provenance_rescue
#SBATCH --output=logs/submission_rescue_%j.out
#SBATCH --error=logs/submission_rescue_%j.err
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

SUBMISSION_RESCUE_ACTION="${SUBMISSION_RESCUE_ACTION:-report}"
SUBMISSION_RESCUE_SKIP_EXISTING="${SUBMISSION_RESCUE_SKIP_EXISTING:-1}"
SUBMISSION_RESCUE_PROTOCOL_PATH="${SUBMISSION_RESCUE_PROTOCOL_PATH:-provenance_gsm8k/configs/proof_protocol_submission_rescue.yaml}"
SUBMISSION_RESCUE_REPORT_DIR="${SUBMISSION_RESCUE_REPORT_DIR:-results/submission_rescue}"
SUBMISSION_RESCUE_RUN_REPORT="${SUBMISSION_RESCUE_RUN_REPORT:-1}"

PROTOCOL_ABS="$(abs_path "$SUBMISSION_RESCUE_PROTOCOL_PATH")"
REPORT_DIR_ABS="$(abs_path "$SUBMISSION_RESCUE_REPORT_DIR")"

echo "=========================================="
echo "Provenance Submission Rescue"
echo "Action:          $SUBMISSION_RESCUE_ACTION"
echo "Protocol:        $PROTOCOL_ABS"
echo "Report dir:      $REPORT_DIR_ABS"
echo "Skip existing:   $SUBMISSION_RESCUE_SKIP_EXISTING"
echo "Job ID:          ${SLURM_JOB_ID:-local}"
echo "Host:            $(hostname)"
echo "=========================================="

case "$SUBMISSION_RESCUE_ACTION" in
  plan|run|submit)
    CMD=("$PYTHON_BIN" "scripts/proof_ready.py" "$SUBMISSION_RESCUE_ACTION" "--protocol" "$PROTOCOL_ABS")
    if [[ "$SUBMISSION_RESCUE_SKIP_EXISTING" == "1" ]]; then
      CMD+=("--skip-existing")
    fi
    echo "[submission-rescue] $SUBMISSION_RESCUE_ACTION"
    "${CMD[@]}"
    ;;
  report)
    echo "[submission-rescue] report only"
    ;;
  *)
    echo "Unsupported SUBMISSION_RESCUE_ACTION: $SUBMISSION_RESCUE_ACTION"
    exit 1
    ;;
esac

if [[ "$SUBMISSION_RESCUE_RUN_REPORT" == "1" ]]; then
  echo "[submission-rescue] report"
  "$PYTHON_BIN" scripts/submission_rescue_report.py \
    --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
    --output-dir "$REPORT_DIR_ABS"
fi

echo "[submission-rescue] done"
echo "[submission-rescue] report: $REPORT_DIR_ABS/submission_rescue_report.md"
