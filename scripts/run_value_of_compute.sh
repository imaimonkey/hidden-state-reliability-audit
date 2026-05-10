#!/bin/bash
#SBATCH --job-name=prov_voc
#SBATCH --output=logs/value_of_compute_%j.out
#SBATCH --error=logs/value_of_compute_%j.err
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

if [[ -z "${SLURM_JOB_ID:-}" && "${VOC_RUN_LOCAL:-0}" != "1" ]]; then
  mkdir -p "$ROOT_DIR/logs"
  echo "[value-of-compute] submitting via sbatch"
  echo "[value-of-compute] logs: $ROOT_DIR/logs/value_of_compute_<jobid>.out/.err"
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

VOC_ACTION="${VOC_ACTION:-plan}"
VOC_SKIP_EXISTING="${VOC_SKIP_EXISTING:-1}"
VOC_CORE_PROTOCOL="${VOC_CORE_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_value_of_compute_core.yaml}"
VOC_SETUP_DIR="${VOC_SETUP_DIR:-results/proof_setup_value_of_compute_core}"
VOC_REPORT_DIR="${VOC_REPORT_DIR:-results/proof_value_of_compute_core}"
VOC_CONFIG_OUT_DIR="${VOC_CONFIG_OUT_DIR:-results/proof_value_of_compute_core/configs}"
VOC_MANIFEST_PATH="${VOC_MANIFEST_PATH:-results/proof_value_of_compute_core/matrix_manifest.json}"

echo "=========================================="
echo "Value Of Compute Wrapper"
echo "Action:         $VOC_ACTION"
echo "Core protocol:  $VOC_CORE_PROTOCOL"
echo "Skip existing:  $VOC_SKIP_EXISTING"
echo "Setup dir:      $VOC_SETUP_DIR"
echo "Report dir:     $VOC_REPORT_DIR"
echo "Config dir:     $VOC_CONFIG_OUT_DIR"
echo "Manifest path:  $VOC_MANIFEST_PATH"
echo "=========================================="

run_state() {
  bash "$ROOT_DIR/scripts/run_value_of_compute_prep.sh"
}

run_plan() {
  echo "[value-of-compute] core plan"
  "$PYTHON_BIN" scripts/run_proof_matrix.py \
    --executor print \
    --protocol "$VOC_CORE_PROTOCOL" \
    --config-out-dir "$VOC_CONFIG_OUT_DIR" \
    --manifest-path "$VOC_MANIFEST_PATH"
}

run_core() {
  echo "[value-of-compute] core run"
  local cmd=(
    "$PYTHON_BIN" scripts/run_proof_matrix.py
    --executor local
    --protocol "$VOC_CORE_PROTOCOL"
    --config-out-dir "$VOC_CONFIG_OUT_DIR"
    --manifest-path "$VOC_MANIFEST_PATH"
  )
  if [[ "$VOC_SKIP_EXISTING" == "1" ]]; then
    cmd+=(--skip-existing)
  fi
  "${cmd[@]}"
}

run_report() {
  echo "[value-of-compute] aggregate report"
  "$PYTHON_BIN" scripts/proof_ready.py value-of-compute-report \
    --output-dir "$VOC_REPORT_DIR" \
    --protocol "$VOC_CORE_PROTOCOL"
}

case "$VOC_ACTION" in
  state)
    run_state
    ;;
  plan)
    run_state
    run_plan
    ;;
  core)
    VOC_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_value_of_compute_prep.sh"
    run_core
    ;;
  report)
    run_report
    ;;
  all)
    VOC_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_value_of_compute_prep.sh"
    run_core
    run_report
    ;;
  *)
    echo "Unsupported VOC_ACTION: $VOC_ACTION"
    exit 1
    ;;
esac

echo "[value-of-compute] done"
