#!/bin/bash
# Two 5-fold BiGRU ensembles for the predictor-dependence check:
#
#   internal -- the paper's own annotated.csv (te, 50 nt)
#   external -- polysome_vl.csv (rl, 25-100 nt, variable length). Shares ZERO sequences
#               with annotated.csv, so it never saw anything the generator was
#               trained on; this is the predictor-independent check.
#
# Usage: train_predictor_5fold.sh [gpu] [internal|external|both]
set -e

cd "${HYDRAFLOW_EXPERIMENT_DIR:?set HYDRAFLOW_EXPERIMENT_DIR to this experiment directory}"
PY="${PYTHON_BIN:-python}"
GPU=${1:-0}
WHICH=${2:-both}

EXP_ROOT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA"
DATA_ROOT="${HYDRAFLOW_DATA_ROOT:-./data}"

run_fold () {   # name csv seq_col target_col maxlen
    SAVE_DIR="${EXP_ROOT}/predictor_5fold_$1"
    mkdir -p "$SAVE_DIR"
    CUDA_VISIBLE_DEVICES=$GPU $PY train_predictor_5fold.py \
        --csv "$2" --seq-col "$3" --target-col "$4" --maxlen "$5" \
        --n-folds 5 --epochs 50 --batch-size 512 --lr 1e-3 --seed 42 \
        --save-dir "$SAVE_DIR" 2>&1 | tee "${SAVE_DIR}/train.log"
    echo "=== 5-fold ($1) complete: ${SAVE_DIR} ==="
}

if [ "$WHICH" = "internal" ] || [ "$WHICH" = "both" ]; then
    run_fold internal "${EXP_ROOT}/data/annotated.csv" sequence te 50
fi
if [ "$WHICH" = "external" ] || [ "$WHICH" = "both" ]; then
    run_fold external "${DATA_ROOT}/polysome/polysome_vl.csv" utr rl 100
fi
