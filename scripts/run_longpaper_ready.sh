#!/bin/bash
#SBATCH --job-name=provenance_lpaper
#SBATCH --output=logs/longpaper_ready_%j.out
#SBATCH --error=logs/longpaper_ready_%j.err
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

has_hf_token() {
  [[ -n "${HF_TOKEN:-}" || -n "${HUGGINGFACE_HUB_TOKEN:-}" || -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]
}

load_hf_token_from_file() {
  local token_file="${HOME}/.secrets/hf_token"
  if has_hf_token; then
    return 0
  fi
  if [[ -f "$token_file" ]]; then
    local token
    token="$(tr -d '\r\n' < "$token_file")"
    if [[ -n "$token" ]]; then
      export HF_TOKEN="$token"
      export HUGGINGFACE_HUB_TOKEN="$token"
      export HUGGING_FACE_HUB_TOKEN="$token"
    fi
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

load_hf_token_from_file

PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "python not found on PATH"
  exit 1
fi

LONGPAPER_ACTION="${LONGPAPER_ACTION:-all}"
LONGPAPER_RUN_CORE="${LONGPAPER_RUN_CORE:-1}"
LONGPAPER_SKIP_EXISTING="${LONGPAPER_SKIP_EXISTING:-1}"
LONGPAPER_FORCE_REFRESH="${LONGPAPER_FORCE_REFRESH:-0}"
LONGPAPER_SKIP_DECODE_REFRESH="${LONGPAPER_SKIP_DECODE_REFRESH:-0}"
LONGPAPER_ALLOW_UNREADY="${LONGPAPER_ALLOW_UNREADY:-0}"
LONGPAPER_CORE_PROTOCOL="${LONGPAPER_CORE_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_zeroshot_longpaper.yaml}"
LONGPAPER_TRANSFER_PROTOCOL="${LONGPAPER_TRANSFER_PROTOCOL:-provenance_gsm8k/configs/proof_protocol_transfer.yaml}"
LONGPAPER_STATUS_DIR="${LONGPAPER_STATUS_DIR:-results/proof_setup_longpaper}"
LONGPAPER_CORE_REPORT_DIR="${LONGPAPER_CORE_REPORT_DIR:-results/proof_zs_longpaper_core}"
LONGPAPER_FINAL_REPORT_DIR="${LONGPAPER_FINAL_REPORT_DIR:-results/longpaper_v1}"
LONGPAPER_RUN_DIRS="${LONGPAPER_RUN_DIRS:-proof_zs_s11_meta_llama_3_1_8b_instruct_gsm8k,proof_zs_s11_meta_llama_3_1_8b_instruct_svamp,proof_zs_s11_qwen2_5_7b_instruct_gsm8k,proof_zs_s11_qwen2_5_7b_instruct_svamp,proof_zs_s22_meta_llama_3_1_8b_instruct_gsm8k,proof_zs_s22_meta_llama_3_1_8b_instruct_svamp,proof_zs_s22_qwen2_5_7b_instruct_gsm8k,proof_zs_s22_qwen2_5_7b_instruct_svamp,proof_zs_s42_meta_llama_3_1_8b_instruct_gsm8k,proof_zs_s42_meta_llama_3_1_8b_instruct_svamp,proof_zs_s42_qwen2_5_7b_instruct_gsm8k,proof_zs_s42_qwen2_5_7b_instruct_svamp}"

CORE_PROTOCOL_ABS="$(abs_path "$LONGPAPER_CORE_PROTOCOL")"
TRANSFER_PROTOCOL_ABS="$(abs_path "$LONGPAPER_TRANSFER_PROTOCOL")"
STATUS_DIR_ABS="$(abs_path "$LONGPAPER_STATUS_DIR")"
CORE_REPORT_DIR_ABS="$(abs_path "$LONGPAPER_CORE_REPORT_DIR")"
FINAL_REPORT_DIR_ABS="$(abs_path "$LONGPAPER_FINAL_REPORT_DIR")"
STATUS_JSON="$STATUS_DIR_ABS/proof_setup_status.json"

echo "=========================================="
echo "Provenance Long-Paper Wrapper"
echo "Legacy notice: prefer scripts/run_maintrack_prep.sh for the current GSM8K-core + SVAMP-boundary main-track path."
echo "Action:             $LONGPAPER_ACTION"
echo "Core protocol:      $CORE_PROTOCOL_ABS"
echo "Transfer protocol:  $TRANSFER_PROTOCOL_ABS"
echo "Status dir:         $STATUS_DIR_ABS"
echo "Core report dir:    $CORE_REPORT_DIR_ABS"
echo "Final report dir:   $FINAL_REPORT_DIR_ABS"
echo "Run core matrix:    $LONGPAPER_RUN_CORE"
echo "Skip existing:      $LONGPAPER_SKIP_EXISTING"
echo "Force refresh:      $LONGPAPER_FORCE_REFRESH"
echo "Skip decode refresh:$LONGPAPER_SKIP_DECODE_REFRESH"
echo "Run dirs:           $LONGPAPER_RUN_DIRS"
if has_hf_token; then
  echo "HF token:           present"
else
  echo "HF token:           missing"
fi
echo "Job ID:             ${SLURM_JOB_ID:-local}"
echo "Host:               $(hostname)"
echo "=========================================="

echo "[longpaper] doctor"
"$PYTHON_BIN" scripts/proof_ready.py doctor \
  --output-dir "$STATUS_DIR_ABS" \
  --protocol "$CORE_PROTOCOL_ABS"

READY_FOR_EXECUTION="$("$PYTHON_BIN" - "$STATUS_JSON" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
print("1" if payload.get("ready_for_execution") else "0")
PY
)"

if [[ "$READY_FOR_EXECUTION" != "1" && "$LONGPAPER_ALLOW_UNREADY" != "1" ]]; then
  echo "[longpaper] doctor reported ready_for_execution=false"
  echo "[longpaper] report: $STATUS_DIR_ABS/proof_setup_status.md"
  exit 1
fi

run_core_matrix() {
  if [[ "$LONGPAPER_RUN_CORE" != "1" ]]; then
    return 0
  fi
  echo "[longpaper] core matrix"
  local cmd=(
    "$PYTHON_BIN" scripts/proof_ready.py run
    --protocol "$CORE_PROTOCOL_ABS"
  )
  if [[ "$LONGPAPER_SKIP_EXISTING" == "1" ]]; then
    cmd+=(--skip-existing)
  fi
  "${cmd[@]}"
}

refresh_analysis() {
  echo "[longpaper] refresh-analysis"
  local cmd=(
    "$PYTHON_BIN" scripts/proof_ready.py refresh-analysis
    --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs"
    --run-dirs "$LONGPAPER_RUN_DIRS"
  )
  if [[ "$LONGPAPER_FORCE_REFRESH" == "1" ]]; then
    cmd+=(--force)
  fi
  if [[ "$LONGPAPER_SKIP_DECODE_REFRESH" == "1" ]]; then
    cmd+=(--skip-decode)
  fi
  "${cmd[@]}"
}

run_core_report() {
  echo "[longpaper] core report"
  "$PYTHON_BIN" scripts/proof_ready.py report \
    --output-dir "$CORE_REPORT_DIR_ABS" \
    --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
    --protocol "$CORE_PROTOCOL_ABS"
}

run_transfer() {
  echo "[longpaper] transfer"
  "$PYTHON_BIN" scripts/proof_ready.py transfer \
    --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
    --protocol "$TRANSFER_PROTOCOL_ABS"
}

run_longpaper_report() {
  echo "[longpaper] final report"
  "$PYTHON_BIN" scripts/proof_ready.py longpaper-report \
    --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
    --core-protocol "$CORE_PROTOCOL_ABS" \
    --transfer-protocol "$TRANSFER_PROTOCOL_ABS" \
    --output-dir "$FINAL_REPORT_DIR_ABS"
}

case "$LONGPAPER_ACTION" in
  all)
    run_core_matrix
    refresh_analysis
    run_core_report
    run_transfer
    run_longpaper_report
    ;;
  core)
    run_core_matrix
    refresh_analysis
    run_core_report
    ;;
  refresh)
    refresh_analysis
    ;;
  transfer)
    run_transfer
    ;;
  report)
    run_longpaper_report
    ;;
  refresh-report)
    refresh_analysis
    run_core_report
    run_transfer
    run_longpaper_report
    ;;
  *)
    echo "Unsupported LONGPAPER_ACTION: $LONGPAPER_ACTION"
    exit 1
    ;;
esac

echo "[longpaper] done"
echo "[longpaper] status: $STATUS_DIR_ABS/proof_setup_status.md"
echo "[longpaper] core report: $CORE_REPORT_DIR_ABS/proof_status.md"
echo "[longpaper] final report: $FINAL_REPORT_DIR_ABS/longpaper_status.md"
