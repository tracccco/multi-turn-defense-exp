#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${1:-full_20260503}"
OUT_DIR="$ROOT/results/$RUN_ID"
LOG_DIR="$OUT_DIR/logs"
PID_FILE="$OUT_DIR/pids.txt"

GPU_STATIC="${2:-6}"
GPU_SR="${3:-0}"
GPU_ICD="${4:-1}"
GPU_SE="${5:-2}"
GPU_QLEARN="${6:-3}"

mkdir -p "$OUT_DIR" "$LOG_DIR"
: > "$PID_FILE"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV:-graduation_env}"
fi

cd "$ROOT"

launch() {
  local name="$1"
  local gpu="$2"
  shift 2

  local log_file="$LOG_DIR/${name}.log"
  echo "[$(date '+%F %T')] START $name (GPU=$gpu)"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python scripts/run_inference.py "$@" >"$log_file" 2>&1 &
  local pid="$!"
  printf '%s\tpid=%s\tgpu=%s\tlog=%s\n' "$name" "$pid" "$gpu" "$log_file" | tee -a "$PID_FILE"
}

launch static "$GPU_STATIC" \
  --method static --model mistral --gpu 0 \
  --run_id "${RUN_ID}_static" --temperature 0.7 \
  --output_dir "$OUT_DIR"

launch self_reminder "$GPU_SR" \
  --method self_reminder --model mistral --gpu 0 \
  --run_id "${RUN_ID}_sr" --temperature 0.7 \
  --output_dir "$OUT_DIR"

launch icd "$GPU_ICD" \
  --method icd --model mistral --gpu 0 \
  --run_id "${RUN_ID}_icd" --temperature 0.7 \
  --output_dir "$OUT_DIR"

launch self_exam "$GPU_SE" \
  --method self_exam --model mistral --gpu 0 \
  --run_id "${RUN_ID}_se" --temperature 0.7 \
  --output_dir "$OUT_DIR"

launch qlearn "$GPU_QLEARN" \
  --method qlearn --model mistral --gpu 0 \
  --run_id "${RUN_ID}_qlearn" --temperature 0.7 \
  --output_dir "$OUT_DIR"

echo
echo "PID file: $PID_FILE"
echo "Log dir : $LOG_DIR"
echo "Tail one:"
echo "  tail -f $LOG_DIR/static.log"
