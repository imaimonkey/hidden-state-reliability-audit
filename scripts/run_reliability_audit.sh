#!/bin/bash
#SBATCH --job-name=hs_audit
#SBATCH --output=logs/reliability_audit_%j.out
#SBATCH --error=logs/reliability_audit_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=9999:00:00
#SBATCH --nodelist=server2

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"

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

ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

if [[ -z "${SLURM_JOB_ID:-}" && "${AUDIT_RUN_LOCAL:-0}" != "1" ]]; then
  mkdir -p "$ROOT_DIR/logs"
  echo "[audit] submitting via sbatch"
  echo "[audit] logs: $ROOT_DIR/logs/reliability_audit_<jobid>.out/.err"
  exec sbatch --export=ALL "$SCRIPT_PATH"
fi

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

AUDIT_ACTION="${AUDIT_ACTION:-plan}"
AUDIT_SKIP_EXISTING="${AUDIT_SKIP_EXISTING:-1}"
AUDIT_CORE_PROTOCOL="${AUDIT_CORE_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_reliability_audit_core.yaml}"
AUDIT_TRANSFER_PROTOCOL="${AUDIT_TRANSFER_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_reliability_audit_transfer.yaml}"
AUDIT_SETUP_DIR="${AUDIT_SETUP_DIR:-results/reliability_audit/core/setup}"
AUDIT_CONFIG_OUT_DIR="${AUDIT_CONFIG_OUT_DIR:-results/reliability_audit/core/configs}"
AUDIT_MANIFEST_PATH="${AUDIT_MANIFEST_PATH:-results/reliability_audit/core/matrix_manifest.json}"
AUDIT_REPORT_DIR="${AUDIT_REPORT_DIR:-results/reliability_audit/report}"

echo "=========================================="
echo "Hidden-State Reliability Audit"
echo "Action:            $AUDIT_ACTION"
echo "Core protocol:     $AUDIT_CORE_PROTOCOL"
echo "Transfer protocol: $AUDIT_TRANSFER_PROTOCOL"
echo "Skip existing:     $AUDIT_SKIP_EXISTING"
echo "Setup dir:         $AUDIT_SETUP_DIR"
echo "Config dir:        $AUDIT_CONFIG_OUT_DIR"
echo "Manifest path:     $AUDIT_MANIFEST_PATH"
echo "Report dir:        $AUDIT_REPORT_DIR"
echo "=========================================="

run_state() {
  bash "$ROOT_DIR/scripts/run_reliability_audit_prep.sh"
}

run_plan() {
  echo "[audit] core plan"
  "$PYTHON_BIN" scripts/run_proof_matrix.py \
    --executor print \
    --protocol "$AUDIT_CORE_PROTOCOL" \
    --config-out-dir "$AUDIT_CONFIG_OUT_DIR" \
    --manifest-path "$AUDIT_MANIFEST_PATH"
}

run_core() {
  echo "[audit] core run"
  local cmd=(
    "$PYTHON_BIN" scripts/run_proof_matrix.py
    --executor local
    --protocol "$AUDIT_CORE_PROTOCOL"
    --config-out-dir "$AUDIT_CONFIG_OUT_DIR"
    --manifest-path "$AUDIT_MANIFEST_PATH"
  )
  if [[ "$AUDIT_SKIP_EXISTING" == "1" ]]; then
    cmd+=(--skip-existing)
  fi
  "${cmd[@]}"
}

run_transfer() {
  echo "[audit] frozen transfer"
  "$PYTHON_BIN" scripts/run_transfer_matrix.py \
    --protocol "$AUDIT_TRANSFER_PROTOCOL"
}

run_report() {
  echo "[audit] aggregate report"
  "$PYTHON_BIN" scripts/proof_ready.py audit-report \
    --output-dir "$AUDIT_REPORT_DIR" \
    --core-protocol "$AUDIT_CORE_PROTOCOL" \
    --transfer-protocol "$AUDIT_TRANSFER_PROTOCOL"
}

case "$AUDIT_ACTION" in
  state)
    run_state
    ;;
  plan)
    run_state
    run_plan
    ;;
  core)
    AUDIT_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_reliability_audit_prep.sh"
    run_core
    ;;
  transfer)
    run_transfer
    ;;
  report)
    run_report
    ;;
  all)
    AUDIT_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_reliability_audit_prep.sh"
    run_core
    run_transfer
    run_report
    ;;
  *)
    echo "Unsupported AUDIT_ACTION: $AUDIT_ACTION"
    exit 1
    ;;
esac

echo "[audit] done"
