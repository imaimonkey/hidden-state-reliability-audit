#!/bin/bash
#SBATCH --job-name=provenance_prf
#SBATCH --output=logs/proof_ready_%j.out
#SBATCH --error=logs/proof_ready_%j.err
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

PROOF_ACTION="${PROOF_ACTION:-run}"
PROOF_ALLOW_FANOUT="${PROOF_ALLOW_FANOUT:-0}"
PROOF_REFRESH_DECODE="${PROOF_REFRESH_DECODE:-0}"
PROOF_REFRESH_STRICT="${PROOF_REFRESH_STRICT:-0}"
PROOF_RUN_REPORT="${PROOF_RUN_REPORT:-1}"
PROOF_SKIP_EXISTING="${PROOF_SKIP_EXISTING:-0}"
PROOF_ALLOW_UNREADY="${PROOF_ALLOW_UNREADY:-0}"
PROOF_PROTOCOL_PATH="${PROOF_PROTOCOL_PATH:-provenance_gsm8k/configs/proof_protocol_zeroshot_paper.yaml}"
PROOF_STATUS_DIR="${PROOF_STATUS_DIR:-results/proof_setup_paper_v2}"
PROOF_REPORT_DIR="${PROOF_REPORT_DIR:-results/proof_zs_paper_v2}"
PROOF_REGIMES="${PROOF_REGIMES:-}"
PROOF_SEEDS="${PROOF_SEEDS:-}"
PROOF_DATASETS="${PROOF_DATASETS:-}"
PROOF_MODEL_PATHS="${PROOF_MODEL_PATHS:-}"
PROOF_RUN_DIRS="${PROOF_RUN_DIRS:-}"

PROTOCOL_ABS="$(abs_path "$PROOF_PROTOCOL_PATH")"
STATUS_DIR_ABS="$(abs_path "$PROOF_STATUS_DIR")"
REPORT_DIR_ABS="$(abs_path "$PROOF_REPORT_DIR")"
STATUS_JSON="$STATUS_DIR_ABS/proof_setup_status.json"

echo "=========================================="
echo "Provenance Proof Wrapper"
echo "Profile:         paper_v2_default"
echo "Action:          $PROOF_ACTION"
echo "Protocol:        $PROTOCOL_ABS"
echo "Status dir:      $STATUS_DIR_ABS"
echo "Report dir:      $REPORT_DIR_ABS"
echo "Refresh decode:  $PROOF_REFRESH_DECODE"
echo "Refresh strict:  $PROOF_REFRESH_STRICT"
echo "Skip existing:   $PROOF_SKIP_EXISTING"
echo "Allow fan-out:   $PROOF_ALLOW_FANOUT"
if [[ -n "$PROOF_MODEL_PATHS" ]]; then
  echo "Model override:  $PROOF_MODEL_PATHS"
else
  echo "Model override:  <none>"
fi
if [[ -n "$PROOF_DATASETS" ]]; then
  echo "Dataset filter:  $PROOF_DATASETS"
else
  echo "Dataset filter:  <none>"
fi
if has_hf_token; then
  echo "HF token:        present"
else
  echo "HF token:        missing"
fi
echo "Job ID:          ${SLURM_JOB_ID:-local}"
echo "Host:            $(hostname)"
echo "=========================================="

if [[ "$PROOF_ACTION" == "submit" && "$PROOF_ALLOW_FANOUT" != "1" ]]; then
  echo "[proof-wrapper][warn] ignoring PROOF_ACTION=submit because fan-out is disabled by default"
  echo "[proof-wrapper][warn] use PROOF_ALLOW_FANOUT=1 PROOF_ACTION=submit only if you intentionally want child sbatch jobs"
  PROOF_ACTION="run"
fi

echo "[proof-wrapper] doctor"
DOCTOR_CMD=(
  "$PYTHON_BIN" scripts/proof_ready.py doctor
  --output-dir "$STATUS_DIR_ABS"
  --protocol "$PROTOCOL_ABS"
)
if [[ -n "$PROOF_MODEL_PATHS" ]]; then
  DOCTOR_CMD+=(--model-paths "$PROOF_MODEL_PATHS")
fi
if [[ "$PROOF_REFRESH_DECODE" == "1" ]]; then
  DOCTOR_CMD+=(--refresh-required)
fi
"${DOCTOR_CMD[@]}"

READY_FOR_EXECUTION="$("$PYTHON_BIN" - "$STATUS_JSON" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
print("1" if payload.get("ready_for_execution") else "0")
PY
)"

if [[ "$READY_FOR_EXECUTION" != "1" && "$PROOF_ALLOW_UNREADY" != "1" ]]; then
  echo "[proof-wrapper] doctor reported ready_for_execution=false"
  echo "[proof-wrapper] report: $STATUS_DIR_ABS/proof_setup_status.md"
  exit 1
fi

if [[ "$PROOF_REFRESH_DECODE" == "1" ]]; then
  if [[ -z "$PROOF_RUN_DIRS" && -f "$STATUS_JSON" ]]; then
    PROOF_RUN_DIRS="$("$PYTHON_BIN" - "$STATUS_JSON" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
items = payload.get("legacy_decode_refresh_targets", [])
print(",".join(str(x) for x in items))
PY
)"
  fi
  if [[ -n "$PROOF_RUN_DIRS" ]]; then
    if ! has_hf_token; then
      echo "[proof-wrapper][warn] refresh-decode skipped: HF token missing for gated model access"
      if [[ "$PROOF_REFRESH_STRICT" == "1" ]]; then
        echo "[proof-wrapper][error] PROOF_REFRESH_STRICT=1 and refresh-decode could not run without HF token"
        exit 1
      fi
    else
      echo "[proof-wrapper] refresh-decode: $PROOF_RUN_DIRS"
      set +e
      "$PYTHON_BIN" scripts/proof_ready.py refresh-decode \
        --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
        --run-dirs "$PROOF_RUN_DIRS"
      REFRESH_RC=$?
      set -e
      if [[ "$REFRESH_RC" -ne 0 ]]; then
        if [[ "$PROOF_REFRESH_STRICT" == "1" ]]; then
          echo "[proof-wrapper][error] refresh-decode failed with code $REFRESH_RC"
          exit "$REFRESH_RC"
        fi
        echo "[proof-wrapper][warn] refresh-decode failed with code $REFRESH_RC; continuing to matrix submission"
      fi
    fi
  else
    echo "[proof-wrapper] refresh-decode: no legacy runs to refresh"
  fi
fi

case "$PROOF_ACTION" in
  run|submit|plan)
    CMD=("$PYTHON_BIN" "scripts/proof_ready.py" "$PROOF_ACTION" "--protocol" "$PROTOCOL_ABS")
    if [[ "$PROOF_SKIP_EXISTING" == "1" ]]; then
      CMD+=("--skip-existing")
    fi
    if [[ -n "$PROOF_REGIMES" ]]; then
      CMD+=("--regimes" "$PROOF_REGIMES")
    fi
    if [[ -n "$PROOF_SEEDS" ]]; then
      CMD+=("--seeds" "$PROOF_SEEDS")
    fi
    if [[ -n "$PROOF_DATASETS" ]]; then
      CMD+=("--datasets" "$PROOF_DATASETS")
    fi
    if [[ -n "$PROOF_MODEL_PATHS" ]]; then
      CMD+=("--model-paths" "$PROOF_MODEL_PATHS")
    fi
    echo "[proof-wrapper] ${PROOF_ACTION}"
    if [[ "$PROOF_ACTION" == "run" ]]; then
      echo "[proof-wrapper] executing proof matrix inside current allocation (no child sbatch fan-out)"
    fi
    "${CMD[@]}"
    ;;
  report|refresh-only)
    echo "[proof-wrapper] action=$PROOF_ACTION (no matrix submission)"
    ;;
  *)
    echo "Unsupported PROOF_ACTION: $PROOF_ACTION"
    exit 1
    ;;
esac

if [[ "$PROOF_RUN_REPORT" == "1" ]]; then
  echo "[proof-wrapper] report"
  "$PYTHON_BIN" scripts/proof_ready.py report \
    --output-dir "$REPORT_DIR_ABS" \
    --runs-root "$ROOT_DIR/provenance_gsm8k/outputs/runs" \
    --protocol "$PROTOCOL_ABS"
fi

echo "[proof-wrapper] done"
echo "[proof-wrapper] status: $STATUS_DIR_ABS/proof_setup_status.md"
echo "[proof-wrapper] report: $REPORT_DIR_ABS/proof_status.md"
