#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:-full_compare_v1}"
GPU_STATIC="${2:-0}"
GPU_QLEARN="${3:-1}"
MAX_DIALOGS="${4:-0}"
MAX_NEW_TOKENS="${5:-512}"
TRAIN_RATIO="${6:-0.8}"
EPOCHS="${7:-3}"
SEED="${8:-42}"
ACTION_COST_MEDIUM="${9:-0.063455}"
ACTION_COST_STRONG="${10:-0.3}"

OUT_ROOT="$ROOT/results/$RUN_ID"
STATIC_OUT="$OUT_ROOT/static"
QLEARN_OUT="$OUT_ROOT/qlearn"
LOG_DIR="$OUT_ROOT/logs"
PID_FILE="$OUT_ROOT/pids.txt"

mkdir -p "$STATIC_OUT" "$QLEARN_OUT" "$LOG_DIR"
: > "$PID_FILE"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV:-graduation_env}"
else
  echo "conda not found; continue only if the environment is already active" >&2
fi

cd "$ROOT"

launch() {
  local name="$1"
  local gpu="$2"
  local log_file="$3"
  shift 3

  echo "[$(date '+%F %T')] START $name (GPU=$gpu)"
  if [[ "$MAX_DIALOGS" -gt 0 ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" nohup python -u scripts/run_inference.py "$@" --max_dialogs "$MAX_DIALOGS" >"$log_file" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$gpu" nohup python -u scripts/run_inference.py "$@" >"$log_file" 2>&1 &
  fi
  local pid="$!"
  printf '%s\tpid=%s\tgpu=%s\tlog=%s\n' "$name" "$pid" "$gpu" "$log_file" | tee -a "$PID_FILE"
}

launch static "$GPU_STATIC" "$LOG_DIR/static.log" \
  --method static \
  --model mistral \
  --gpu 0 \
  --run_id "${RUN_ID}_static" \
  --seed "$SEED" \
  --temperature 0 \
  --output_dir "$STATIC_OUT" \
  --max_new_tokens "$MAX_NEW_TOKENS"

launch qlearn "$GPU_QLEARN" "$LOG_DIR/qlearn.log" \
  --method qlearn \
  --model mistral \
  --gpu 0 \
  --run_id "${RUN_ID}_qlearn" \
  --seed "$SEED" \
  --temperature 0 \
  --output_dir "$QLEARN_OUT" \
  --qlearn_phase train_eval \
  --train_ratio "$TRAIN_RATIO" \
  --epochs "$EPOCHS" \
  --alpha 0.1 \
  --gamma 0.9 \
  --epsilon 0.1 \
  --lambda_switch 0.1 \
  --train_risk_source proxy \
  --action_cost_medium "$ACTION_COST_MEDIUM" \
  --action_cost_strong "$ACTION_COST_STRONG" \
  --max_new_tokens "$MAX_NEW_TOKENS"

echo
echo "PID file: $PID_FILE"
echo "Logs    : $LOG_DIR"
echo "Tail    : tail -f \"$LOG_DIR/static.log\" \"$LOG_DIR/qlearn.log\""
echo "Outputs : $STATIC_OUT  $QLEARN_OUT"
