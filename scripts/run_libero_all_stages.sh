#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
PY_DIR="$(cd "$(dirname "$PY")" && pwd)"
ROOT="${ROOT:-$PWD/runs}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/libero_all_s_staged}"
STATS="${STATS:-data/libero_all/stats_all.pt}"
SCHEDULE_STEPS="${SCHEDULE_STEPS:-150000}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SUITES=(libero_spatial libero_object libero_goal libero_10)

mkdir -p "$OUTPUT_DIR"
echo "[stages] output=$OUTPUT_DIR"

stats_pid_file="${STATS%.pt}.pid"
while [ ! -s "$STATS" ] || { [ -f "$stats_pid_file" ] && kill -0 "$(cat "$stats_pid_file")" 2>/dev/null; }; do
  echo "[stages] waiting for $STATS"
  sleep 30
done

"$PY" - "$STATS" <<'PY'
import sys
import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
for key in ("action", "state", "features"):
    if key not in payload:
        raise SystemExit(f"stats missing {key}")
for key in ("obs_mean", "obs_std", "fut_mean", "fut_std", "fut_cam_scale"):
    if key not in payload["features"]:
        raise SystemExit(f"feature stats missing {key}")
print("stats ok")
PY

train_phase() {
  local phase="$1"
  local resume="$2"
  local max_steps="$3"
  local save_every="$4"
  echo "[stages] train $phase: resume=$resume max_steps=$max_steps save_every=$save_every"
  PATH="$PY_DIR:$PATH" NPROC=1 bash scripts/train.sh \
    model=s data=libero_all recipe=final \
    max_steps="$max_steps" schedule_steps="$SCHEDULE_STEPS" \
    batch_size=32 num_workers="$NUM_WORKERS" \
    save_every="$save_every" log_every=10 \
    output_dir="$OUTPUT_DIR" resume="$resume" \
    > "$OUTPUT_DIR/phase_${phase}.log" 2>&1
  echo "[stages] train $phase done"
  tail -3 "$OUTPUT_DIR/phase_${phase}.log"
}

eval_phase() {
  local tag="$1"
  local checkpoint="$2"
  local episodes="$3"
  local eval_dir="$OUTPUT_DIR/eval_${tag}"
  rm -rf "$eval_dir"
  mkdir -p "$eval_dir"
  echo "[stages] eval $tag: checkpoint=$checkpoint episodes_per_task=$episodes"
  local pids=()
  for suite in "${SUITES[@]}"; do
    PYTHON="$PY" scripts/eval_libero.sh \
      --checkpoint "$checkpoint" --suite "$suite" --episodes "$episodes" --raw \
      --output "$eval_dir/$suite/episodes.jsonl" --seed 0 \
      > "$eval_dir/$suite.log" 2>&1 &
    pids+=("$!")
  done
  local status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
  done
  if [ "$status" -ne 0 ]; then
    echo "[stages] eval $tag failed; see $eval_dir"
    exit "$status"
  fi
  "$PY" scripts/merge_libero_plus_shards.py \
    "$eval_dir/libero_spatial" "$eval_dir/libero_object" \
    "$eval_dir/libero_goal" "$eval_dir/libero_10" \
    --output "$eval_dir/merged" --checkpoint "$checkpoint"
  echo "[stages] eval $tag done"
}

train_phase smoke null 500 500
train_phase 2k "$OUTPUT_DIR/final.pt" 2000 1000
eval_phase 2k "$OUTPUT_DIR/final.pt" 10
train_phase 10k "$OUTPUT_DIR/final.pt" 10000 1000
eval_phase 10k "$OUTPUT_DIR/final.pt" 10

echo "[stages] reached 10k checkpoint and completed validation"
echo "[stages] review $OUTPUT_DIR/eval_10k/merged/summary_merged.json"
echo "[stages] resume to 150k only after the 10k gates pass"
