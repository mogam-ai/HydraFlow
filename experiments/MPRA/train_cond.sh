#!/bin/bash
# CFG-conditional flow-matching backbone on the 50 nt dual-target MPRA dataset,
# conditioned on joint_target = 1{te>=p80} & {mfe>=p80} (already binary 0/1
# from annotate.py, no --binarize-cond-col needed).
set -e

cd "${HYDRAFLOW_SRC_DIR:?set HYDRAFLOW_SRC_DIR to the src/ directory of this repository, which holds the hydraflow package}"

EXP_ROOT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA"
CSV="${EXP_ROOT}/data/annotated.csv"
DICT_DIR="${HYDRAFLOW_DATA_ROOT:-./data}/HydraRNA/dict/"
SAVE_DIR="${EXP_ROOT}/cond"
WEIGHT_PATH="${HYDRAFLOW_DATA_ROOT:-./data}/HydraRNA/weights/HydraRNA_model.pt"

mkdir -p "$SAVE_DIR"

CUDA_VISIBLE_DEVICES=${1:-0} python -m hydraflow.train \
    --csv "$CSV" \
    --weight-path "$WEIGHT_PATH" \
    --dict-dir "$DICT_DIR" \
    --save-dir "$SAVE_DIR" \
    --n-cond-features 1 \
    --cond-cols joint_target \
    --p-uncond 0.1 \
    --max-len 50 \
    --fixed-length 52 \
    --left-pad \
    --amp-dtype bf16 \
    --epochs 50 \
    --batch-size 128 \
    --lr 1e-4 \
    2>&1 | tee "${SAVE_DIR}/train.log"

echo "=== MPRA cond (joint_target CFG) backbone training complete: ${SAVE_DIR} ==="
