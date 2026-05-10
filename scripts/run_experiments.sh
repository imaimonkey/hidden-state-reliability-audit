#!/bin/bash
#SBATCH --job-name=provenance_gsm8k_f
#SBATCH --output=logs/provenance_%j.out
#SBATCH --error=logs/provenance_%j.err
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

has_hf_token() {
  [[ -n "${HF_TOKEN:-}" || -n "${HUGGINGFACE_HUB_TOKEN:-}" || -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]
}

cache_probe_path() {
  local path="$1"
  while [[ ! -e "$path" && "$path" != "/" ]]; do
    path="$(dirname "$path")"
  done
  echo "$path"
}

cache_free_gb() {
  local probe
  probe="$(cache_probe_path "$1")"
  df -BG "$probe" 2>/dev/null | awk 'NR==2 {gsub(/G/, "", $4); print $4}'
}

resolve_hf_cache_root() {
  if [[ -n "${HF_CACHE_DIR:-}" ]]; then
    echo "$HF_CACHE_DIR"
    return 0
  fi
  if [[ -n "${HF_HOME:-}" ]]; then
    echo "$HF_HOME"
    return 0
  fi
  if [[ -n "${HF_HUB_CACHE:-}" ]]; then
    dirname "$HF_HUB_CACHE"
    return 0
  fi
  if [[ -n "${TRANSFORMERS_CACHE:-}" ]]; then
    dirname "$TRANSFORMERS_CACHE"
    return 0
  fi

  local min_free_gb="${HF_CACHE_MIN_FREE_GB:-25}"
  local candidates=("${HOME}/.cache/huggingface")
  local labels=("home")
  if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    candidates+=("${SLURM_TMPDIR}/huggingface")
    labels+=("slurm_tmpdir")
  fi
  if [[ -n "${USER:-}" && -d "/scratch/${USER}" && -w "/scratch/${USER}" ]]; then
    candidates+=("/scratch/${USER}/huggingface")
    labels+=("scratch")
  fi
  candidates+=("${ROOT_DIR}/.cache/huggingface")
  labels+=("repo")

  local best_path="${candidates[0]}"
  local best_free=-1
  local i free_gb
  for ((i = 0; i < ${#candidates[@]}; i++)); do
    free_gb="$(cache_free_gb "${candidates[$i]}")"
    free_gb="${free_gb:-0}"
    if (( free_gb > best_free )); then
      best_free="$free_gb"
      best_path="${candidates[$i]}"
    fi
    if (( free_gb >= min_free_gb )); then
      echo "${candidates[$i]}"
      return 0
    fi
  done
  echo "$best_path"
}

configure_hf_runtime() {
  export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
  local cache_root
  cache_root="$(resolve_hf_cache_root)"
  if [[ -z "${HF_CACHE_DIR:-}" && -z "${HF_HOME:-}" && -z "${HF_HUB_CACHE:-}" && -z "${TRANSFORMERS_CACHE:-}" ]]; then
    export HF_CACHE_DIR="$cache_root"
    export HF_HOME="$cache_root"
    export HF_HUB_CACHE="${cache_root}/hub"
  fi
  mkdir -p "${HF_HOME:-$cache_root}" "${HF_HUB_CACHE:-${cache_root}/hub}"
  if [[ -n "${TRANSFORMERS_CACHE:-}" ]]; then
    mkdir -p "${TRANSFORMERS_CACHE}"
  fi
  echo "[runtime] hf_cache_root=${HF_HOME:-$cache_root}"
  echo "[runtime] hf_hub_cache=${HF_HUB_CACHE:-${cache_root}/hub}"
  echo "[runtime] hf_hub_disable_xet=${HF_HUB_DISABLE_XET}"
  echo "[runtime] hf_cache_free=$(df -h "$(cache_probe_path "${HF_HOME:-$cache_root}")" | awk 'NR==2 {print $4}')"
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
configure_hf_runtime

PYTHON_BIN="$(command -v python || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "python not found on PATH"
  exit 1
fi

EXPERIMENT_MODE="${EXPERIMENT_MODE:-provenance}"

if [[ "$EXPERIMENT_MODE" == "legacy" ]]; then
  MODEL_PATH="${MODEL_PATH:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
  HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
  DATASET="${DATASET:-openai/gsm8k}"
  DATASET_CONFIG="${DATASET_CONFIG:-main}"
  SPLIT="${SPLIT:-test}"
  GSM8K_LIMIT="${GSM8K_LIMIT:-0}"
  NUM_SHARDS="${NUM_SHARDS:-1}"
  SHARD_IDX="${SHARD_IDX:-0}"
  BATCH_SIZE="${BATCH_SIZE:-2}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
  TEMPERATURE="${TEMPERATURE:-0.0}"
  TOP_P="${TOP_P:-1.0}"
  TOP_K="${TOP_K:-50}"
  DO_SAMPLE="${DO_SAMPLE:-0}"
  PROMPT_VARIANT="${PROMPT_VARIANT:-default}"
  DTYPE="${DTYPE:-auto}"
  LOG_EVERY="${LOG_EVERY:-20}"
  SEED="${SEED:-42}"
  OUTPUT="${OUTPUT:-}"
  EXTRA_ARGS="${EXTRA_ARGS:-}"

  ARGS=(
    --model-path "$MODEL_PATH"
    --dataset "$DATASET"
    --dataset-config "$DATASET_CONFIG"
    --split "$SPLIT"
    --limit "$GSM8K_LIMIT"
    --num-shards "$NUM_SHARDS"
    --shard-idx "$SHARD_IDX"
    --batch-size "$BATCH_SIZE"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --prompt-variant "$PROMPT_VARIANT"
    --dtype "$DTYPE"
    --log-every "$LOG_EVERY"
    --seed "$SEED"
  )

  if [[ "$DO_SAMPLE" == "1" ]]; then
    ARGS+=(--do-sample)
  fi
  if [[ -n "$OUTPUT" ]]; then
    ARGS+=(--output "$OUTPUT")
  fi

  echo "[legacy] running eval_gsm8k_ar.py"
  "$PYTHON_BIN" eval_gsm8k_ar.py "${ARGS[@]}" $EXTRA_ARGS
  exit 0
fi

CONFIG_PATH="${CONFIG_PATH:-provenance_gsm8k/configs/default.yaml}"
RUN_DIR="${RUN_DIR:-}"
RUN_NAME="${RUN_NAME:-}"
PIPELINE_EXTRA_ARGS="${PIPELINE_EXTRA_ARGS:-}"

if [[ -z "$RUN_DIR" && -n "$RUN_NAME" ]]; then
  RUN_DIR="$ROOT_DIR/provenance_gsm8k/outputs/runs/$RUN_NAME"
  mkdir -p "$RUN_DIR"
fi

echo "=========================================="
echo "Provenance GSM8K End-to-End"
echo "Mode:            $EXPERIMENT_MODE"
echo "Config:          $CONFIG_PATH"
echo "Run dir:         ${RUN_DIR:-<auto by config>}"
echo "Job ID:          ${SLURM_JOB_ID:-local}"
echo "Host:            $(hostname)"
echo "=========================================="

if [[ -n "$RUN_DIR" ]]; then
  "$PYTHON_BIN" -m provenance_gsm8k.src.run_pipeline --config "$CONFIG_PATH" --run-dir "$RUN_DIR" $PIPELINE_EXTRA_ARGS
else
  "$PYTHON_BIN" -m provenance_gsm8k.src.run_pipeline --config "$CONFIG_PATH" $PIPELINE_EXTRA_ARGS
fi
