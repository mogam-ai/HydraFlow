#!/bin/bash
# Unconditional flow-matching backbone on the 50 nt dual-target MPRA dataset
# (GSE114002; see the README, then annotate.py for the te + MFE columns).
set -e

cd "${HYDRAFLOW_SRC_DIR:?set HYDRAFLOW_SRC_DIR to the src/ directory of this repository, which holds the hydraflow package}"

EXP_ROOT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA"
CSV="${EXP_ROOT}/data/annotated.csv"
DICT_DIR="${HYDRAFLOW_DATA_ROOT:-./data}/HydraRNA/dict/"
SAVE_DIR="${EXP_ROOT}/uncond"
WEIGHT_PATH="${HYDRAFLOW_DATA_ROOT:-./data}/HydraRNA/weights/HydraRNA_model.pt"

mkdir -p "$SAVE_DIR"

CUDA_VISIBLE_DEVICES=${1:-0} python -m hydraflow.train \
    --csv "$CSV" \
    --weight-path "$WEIGHT_PATH" \
    --dict-dir "$DICT_DIR" \
    --save-dir "$SAVE_DIR" \
    --n-cond-features 0 \
    --max-len 50 \
    --fixed-length 52 \
    --left-pad \
    --amp-dtype bf16 \
    --epochs 50 \
    --batch-size 128 \
    --lr 1e-4 \
    2>&1 | tee "${SAVE_DIR}/train.log"

echo "=== MPRA uncond backbone training complete: ${SAVE_DIR} ==="
