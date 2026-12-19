#!/bin/bash
# Usage: bash experiments/run_dual_stream_vaihingen.sh <d0|d0-apem|d1|d2|d3>
# Environment-boundary dual-stream decoder; every stage trains from ImageNet with paired views.
set -euo pipefail
if [ -f /root/autodl-tmp/thesis_env.sh ]; then
  source /root/autodl-tmp/thesis_env.sh
fi
cd "${GEOSEG_RUN_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
export PYTHONPATH="$PWD"
export PYTHONUNBUFFERED=1
export GEOSEG_MASK_PROCNAME=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PRETRAINED_CKPT_PATH RESUME_CKPT_PATH || true

EXP=${1:?experiment id required: d0|d0-apem|d1|d2|d3}
PHASE=${2:-all}
RUN_D4=${RUN_D4:-1}
MAX_EPOCH=${MAX_EPOCH:-90}
PY=${PY:-python}
LOGDIR=${GEOSEG_LOGDIR:-/root/autodl-tmp/esdf_v2_logs}
mkdir -p "$LOGDIR" experiments/vaihingen/test_logs fig_results/vaihingen

USE_ESDF=0
USE_BCM=0
USE_HWDE=0
USE_APEM=0
FEAT=0
BCM_EDGE=0
V4R_ENV=0
V4R_DIS=0

case "$EXP" in
  d0)
    NAME=skeleton
    ;;
  d0-apem)
    EXP=d0
    NAME=apem
    USE_APEM=1
    ;;
  d1)
    NAME=hwde
    USE_HWDE=1
    ;;
  d2)
    NAME=hwde-bcm
    USE_HWDE=1
    USE_BCM=1
    BCM_EDGE=0.10
    ;;
  d3)
    NAME=hwde-bcm-esdf
    USE_HWDE=1
    USE_BCM=1
    BCM_EDGE=0.10
    USE_ESDF=1
    FEAT=0.05
    V4R_ENV=0.10
    V4R_DIS=0.01
    ;;
  *)
    echo "unknown experiment: $EXP" >&2
    exit 2
    ;;
esac

TAG="vaihingen-dual-${EXP}-${NAME}-e${MAX_EPOCH}${GEOSEG_RUN_SUFFIX:-}"
COMMON=(
  USE_DUAL_STREAM=1
  USE_ESDF="$USE_ESDF"
  USE_BCM="$USE_BCM"
  USE_HWDE="$USE_HWDE"
  USE_APEM="$USE_APEM"
  USE_PROTO_CUE=0
  USE_BTC=0
  ESDF_VERSION=v4
  ESDF_STAGE=canonical
  ESDF_USE_FDU=0
  ESDF_LAMBDA_C=0
  ESDF_LAMBDA_E=0
  ESDF_LAMBDA_D=0
  USE_ESDF_V5_PAIR=1
  V5_ORIG_SEG_WEIGHT=0.5
  V5_AUG_SEG_WEIGHT=0.5
  V5_PRED_WEIGHT=0
  V5_FEATURE_WEIGHT="$FEAT"
  V5_CAR_WEIGHT=1.0
  V5_SEM_ADV_WEIGHT=0
  V5_ENV_WEIGHT=0
  V5_ENV_CLASS_ADV_WEIGHT=0
  V5_CORRECTION_WEIGHT=0
  V6_PROTECT_CAR=0
  V6_CONF_PRED_KL=0
  V6_BCM_EDGE_WEIGHT="$BCM_EDGE"
  IABGS_PROTO_WEIGHT=0
  DUAL_SEM_AUX_WEIGHT=0.4
  DUAL_V4R_ENV_WEIGHT="$V4R_ENV"
  DUAL_V4R_DIS_WEIGHT="$V4R_DIS"
  EXP_TAG="$TAG"
  MONITOR=val_F1
)

WEIGHT_DIR="model_weights/vaihingen/${TAG}"
BEST_CKPT="${WEIGHT_DIR}/${TAG}.ckpt"
case "$PHASE" in
  all|train|val|d4) ;;
  *) echo "unknown phase: $PHASE" >&2; exit 2 ;;
esac
if [ "$PHASE" = all ] || [ "$PHASE" = train ]; then
  echo "[$(date '+%F %T')] DUAL ${TAG} TRAIN START" | tee -a "$LOGDIR/${TAG}_queue.log"
  RESUME_ARG=()
  LAST_CKPT="${WEIGHT_DIR}/last.ckpt"
  if [ -f "$LAST_CKPT" ]; then
    echo "[$(date '+%F %T')] DUAL ${TAG} RESUMING FROM $LAST_CKPT" | tee -a "$LOGDIR/${TAG}_queue.log"
    RESUME_ARG=(RESUME_CKPT_PATH="$LAST_CKPT")
  fi
  env "${COMMON[@]}" "${RESUME_ARG[@]}" \
    FREEZE_BASELINE=0 \
    OPTIM_RECIPE=baseline \
    BASE_LR=6e-4 \
    BACKBONE_LR=6e-5 \
    MAX_EPOCH="$MAX_EPOCH" \
    TRAIN_BS=1 \
    VAL_BS=2 \
    ACCUM=4 \
    "$PY" -u train_supervision.py -c config/vaihingen/thesis_esdfr.py \
    >> "$LOGDIR/${TAG}_train.log" 2>&1
fi

if [ "$PHASE" = val ]; then
  env "${COMMON[@]}" USE_ESDF_V5_PAIR=0 VAL_BS=2 \
    "$PY" -u tools/eval_d0_apem.py --config config/vaihingen/thesis_esdfr.py \
    --checkpoint "$BEST_CKPT" --output "$LOGDIR/${TAG}_val.json" \
    >> "$LOGDIR/${TAG}_val.log" 2>&1
fi

if [ "$PHASE" = d4 ] || { [ "$PHASE" = all ] && [ "$RUN_D4" = 1 ]; }; then
  echo "[$(date '+%F %T')] DUAL ${TAG} D4 START" | tee -a "$LOGDIR/${TAG}_queue.log"
  env "${COMMON[@]}" USE_ESDF_V5_PAIR=0 \
    "$PY" -u vaihingen_test.py -c config/vaihingen/thesis_esdfr.py \
    -o "fig_results/vaihingen/${TAG}_d4" -t d4 \
    --metrics-json "experiments/vaihingen/test_logs/${TAG}_d4_metrics.json" \
    >> "$LOGDIR/${TAG}_d4.log" 2>&1
fi
echo "[$(date '+%F %T')] DUAL ${TAG} ${PHASE} DONE" | tee -a "$LOGDIR/${TAG}_queue.log"
