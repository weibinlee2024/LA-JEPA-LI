#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python}}"
CHECKPOINT="${1:?usage: eval_one_libero.sh CHECKPOINT TAG [ema|raw] [episodes]}"
TAG="${2:?usage: eval_one_libero.sh CHECKPOINT TAG [ema|raw] [episodes]}"
MODE="${3:-ema}"
EPISODES="${4:-10}"
SUITES=(libero_spatial libero_object libero_goal libero_10)
RUN="$(dirname "$CHECKPOINT")"
OUT="$RUN/eval_${TAG}_${MODE}_$((EPISODES * 40))"
LOG="$OUT/eval.log"

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

FLAG=""
MERGE_FLAG=""
if [ "$MODE" = "raw" ]; then
  FLAG="--raw"
else
  MERGE_FLAG="--use-ema"
fi

echo "[libero-eval] $(date) $CHECKPOINT -> $OUT ($EPISODES/task)"
pids=()
for suite in "${SUITES[@]}"; do
  mkdir -p "$OUT/$suite"
  PYTHON="$PYTHON_BIN" scripts/eval_libero.sh \
    --checkpoint "$CHECKPOINT" --suite "$suite" --episodes "$EPISODES" $FLAG \
    --output "$OUT/$suite/episodes.jsonl" --seed 0 \
    > "$OUT/$suite.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=$?
done
if [ "$status" -ne 0 ]; then
  echo "[libero-eval] $(date) failed: $status"
  exit "$status"
fi

"$PYTHON_BIN" scripts/merge_libero_plus_shards.py \
  "$OUT/libero_spatial" "$OUT/libero_object" "$OUT/libero_goal" "$OUT/libero_10" \
  --output "$OUT/merged" --checkpoint "$CHECKPOINT" $MERGE_FLAG
echo "[libero-eval] $(date) done: $OUT/merged/summary_merged.json"
