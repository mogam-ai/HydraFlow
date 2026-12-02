#!/bin/bash
# Score every generated pool with both 5-fold ensembles and write one CSV each.
# Run train_predictor_5fold.sh and the generation scripts first.
#
# The two targets are on different scales, so compare the `delta_vs_real_sd`
# column (improvement in units of each predictor's own SD over real sequences),
# not the raw means.
set -e

cd "${HYDRAFLOW_EXPERIMENT_DIR:?set HYDRAFLOW_EXPERIMENT_DIR to this experiment directory}"
PY="${PYTHON_BIN:-python}"
GPU=${1:-0}

EXP_ROOT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA"
REAL_CSV="${EXP_ROOT}/data/annotated.csv"
OUT_DIR="${EXP_ROOT}/predictor_5fold_scores"
mkdir -p "$OUT_DIR"

POOLS=("${EXP_ROOT}"/compare/*_n5000_nfe50.txt)

# maxlen must match what each ensemble was trained with (50 vs 100).
CUDA_VISIBLE_DEVICES=$GPU $PY score_pools_5fold.py \
    --fold-dir "${EXP_ROOT}/predictor_5fold_internal" --predictor-name internal \
    --maxlen 50 --real-csv "$REAL_CSV" --real-seq-col sequence --real-target-col te \
    --generated-txt "${POOLS[@]}" --out-csv "${OUT_DIR}/scores_internal.csv"

# The same internal ensemble against the measured reference the paper's main
# tables use, so its nW1 can be read beside Table 4 rather than only beside
# the external column.
CUDA_VISIBLE_DEVICES=$GPU $PY score_pools_5fold.py \
    --fold-dir "${EXP_ROOT}/predictor_5fold_internal" --predictor-name internal_measured_ref \
    --maxlen 50 --real-csv "$REAL_CSV" --real-seq-col sequence --real-target-col te \
    --measured-ref-col te \
    --generated-txt "${POOLS[@]}" --out-csv "${OUT_DIR}/scores_internal_measured_ref.csv"

CUDA_VISIBLE_DEVICES=$GPU $PY score_pools_5fold.py \
    --fold-dir "${EXP_ROOT}/predictor_5fold_external" --predictor-name external \
    --maxlen 100 --real-csv "$REAL_CSV" --real-seq-col sequence --real-target-col te \
    --generated-txt "${POOLS[@]}" --out-csv "${OUT_DIR}/scores_external.csv"

echo "=== pool scoring complete: ${OUT_DIR} ==="
