#!/bin/bash
# Run one paired seed on one GPU. Run from an isolated GeoSeg copy sharing only data.
set -euo pipefail
cd "$(dirname "$0")/.."
export GEOSEG_RUN_ROOT="$PWD"
export GEOSEG_LOGDIR="$PWD/run_logs"
export SEED=42 SEED_MODEL_INIT=1 PYTHONHASHSEED=42
export GEOSEG_RUN_SUFFIX="-apem-screen-s${SEED}"
export MAX_EPOCH=90 RUN_D4=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$GEOSEG_LOGDIR"
exec 9>"$GEOSEG_LOGDIR/pair.lock"
flock -n 9

PY=${PY:-python}
RUN=experiments/run_dual_stream_vaihingen.sh
BASE="vaihingen-dual-d0-skeleton-e${MAX_EPOCH}${GEOSEG_RUN_SUFFIX}"
APEM="vaihingen-dual-d0-apem-e${MAX_EPOCH}${GEOSEG_RUN_SUFFIX}"

run_once() {
  local arm="$1" phase="$2"
  local marker="$GEOSEG_LOGDIR/$arm-$phase.ok"
  if [ ! -f "$marker" ]; then
    bash "$RUN" "$arm" "$phase"
    touch "$marker"
  fi
}

# Prioritize getting the candidate on the GPU; the original arm is queued behind it.
run_once d0-apem train
run_once d0 train
run_once d0-apem val
run_once d0 val
RESULT="$GEOSEG_LOGDIR/paired_val.json"
PYTHONPATH="$PWD" "$PY" -u tools/eval_d0_apem.py \
  --compare "$GEOSEG_LOGDIR/${BASE}_val.json" "$GEOSEG_LOGDIR/${APEM}_val.json" \
  --output "$RESULT"
if "$PY" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["d4_confirm"])' "$RESULT"; then
  run_once d0 d4
  run_once d0-apem d4
else
  echo "Validation gate not met; D4 was not run."
fi
echo "D0 APEM single-seed screening complete: $RESULT"
