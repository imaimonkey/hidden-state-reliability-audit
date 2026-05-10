#!/bin/bash
#SBATCH --job-name=provenance_main
#SBATCH --output=logs/maintrack_final_%j.out
#SBATCH --error=logs/maintrack_final_%j.err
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

if [[ -z "${SLURM_JOB_ID:-}" && "${MAINTRACK_RUN_LOCAL:-0}" != "1" ]]; then
  mkdir -p "$ROOT_DIR/logs"
  echo "[maintrack-final] submitting via sbatch"
  echo "[maintrack-final] logs: $ROOT_DIR/logs/maintrack_final_<jobid>.out/.err"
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

MAINTRACK_ACTION="${MAINTRACK_ACTION:-plan}"
MAINTRACK_SKIP_EXISTING="${MAINTRACK_SKIP_EXISTING:-1}"
MAINTRACK_CORE_PROTOCOL="${MAINTRACK_CORE_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_maintrack_core.yaml}"
MAINTRACK_BOUNDARY_PROTOCOL="${MAINTRACK_BOUNDARY_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_maintrack_boundary.yaml}"
MAINTRACK_TRANSFER_PROTOCOL="${MAINTRACK_TRANSFER_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_transfer_maintrack.yaml}"
MAINTRACK_INTERVENTION_PROTOCOL="${MAINTRACK_INTERVENTION_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_intervention_maintrack.yaml}"

echo "=========================================="
echo "Main-Track Final Wrapper"
echo "Action:                $MAINTRACK_ACTION"
echo "Core protocol:         $MAINTRACK_CORE_PROTOCOL"
echo "Boundary protocol:     $MAINTRACK_BOUNDARY_PROTOCOL"
echo "Transfer protocol:     $MAINTRACK_TRANSFER_PROTOCOL"
echo "Intervention protocol: $MAINTRACK_INTERVENTION_PROTOCOL"
echo "Skip existing:         $MAINTRACK_SKIP_EXISTING"
echo "=========================================="

run_state() {
  bash "$ROOT_DIR/scripts/run_maintrack_prep.sh"
}

run_core_plan() {
  echo "[maintrack-final] core plan"
  "$PYTHON_BIN" scripts/proof_ready.py plan --protocol "$MAINTRACK_CORE_PROTOCOL"
}

run_boundary_plan() {
  echo "[maintrack-final] boundary plan"
  "$PYTHON_BIN" scripts/proof_ready.py plan --protocol "$MAINTRACK_BOUNDARY_PROTOCOL"
}

run_core() {
  echo "[maintrack-final] core run"
  local cmd=("$PYTHON_BIN" scripts/proof_ready.py run --protocol "$MAINTRACK_CORE_PROTOCOL")
  if [[ "$MAINTRACK_SKIP_EXISTING" == "1" ]]; then
    cmd+=(--skip-existing)
  fi
  "${cmd[@]}"
}

run_boundary() {
  echo "[maintrack-final] boundary run"
  local cmd=("$PYTHON_BIN" scripts/proof_ready.py run --protocol "$MAINTRACK_BOUNDARY_PROTOCOL")
  if [[ "$MAINTRACK_SKIP_EXISTING" == "1" ]]; then
    cmd+=(--skip-existing)
  fi
  "${cmd[@]}"
}

run_transfer() {
  echo "[maintrack-final] transfer"
  "$PYTHON_BIN" scripts/proof_ready.py transfer --protocol "$MAINTRACK_TRANSFER_PROTOCOL"
}

plan_intervention() {
  echo "[maintrack-final] intervention plan"
  "$PYTHON_BIN" scripts/proof_ready.py intervention \
    --protocol "$MAINTRACK_INTERVENTION_PROTOCOL" \
    --dry-run
}

run_intervention() {
  echo "[maintrack-final] intervention"
  local cmd=(
    "$PYTHON_BIN" scripts/proof_ready.py intervention
    --protocol "$MAINTRACK_INTERVENTION_PROTOCOL"
  )
  if [[ "$MAINTRACK_SKIP_EXISTING" == "1" ]]; then
    cmd+=(--skip-existing)
  fi
  "${cmd[@]}"
}

case "$MAINTRACK_ACTION" in
  state)
    run_state
    ;;
  plan)
    run_state
    run_core_plan
    run_boundary_plan
    plan_intervention
    ;;
  core)
    MAINTRACK_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_maintrack_prep.sh"
    run_core
    ;;
  boundary)
    run_boundary
    ;;
  transfer)
    run_transfer
    ;;
  intervention)
    MAINTRACK_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_maintrack_prep.sh"
    run_intervention
    ;;
  all)
    MAINTRACK_PREP_MODE=gate bash "$ROOT_DIR/scripts/run_maintrack_prep.sh"
    run_core
    run_boundary
    run_transfer
    run_intervention
    ;;
  *)
    echo "Unsupported MAINTRACK_ACTION: $MAINTRACK_ACTION"
    exit 1
    ;;
esac

echo "[maintrack-final] done"
