#!/bin/bash
# DGM-post (warm-start + full fine-tune, not frozen-backbone + shallow head)
# for the 50 nt dual-target MPRA dataset. Reward: class-conditional
# r=joint_target (already binary 0/1).
set -e

cd "${HYDRAFLOW_SRC_DIR:?set HYDRAFLOW_SRC_DIR to the src/ directory of this repository, which holds the hydraflow package}"

EXP_ROOT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA"
CSV="${EXP_ROOT}/data/annotated.csv"
DICT_DIR="${HYDRAFLOW_DATA_ROOT:-./data}/HydraRNA/dict/"
PRETRAINED_DIR="${EXP_ROOT}/uncond"
SAVE_DIR="${EXP_ROOT}/posterior_guidance_finetune"

mkdir -p "$SAVE_DIR"

CUDA_VISIBLE_DEVICES=${1:-0} python -m hydraflow.train_guidance \
    --csv "$CSV" \
    --pretrained-dir "$PRETRAINED_DIR" \
    --dict-dir "$DICT_DIR" \
    --save-dir "$SAVE_DIR" \
    --cond-cols joint_target \
    --class-conditional-threshold 0.5 \
    --left-pad \
    --max-len 50 \
    --fixed-length 52 \
    --epochs 30 \
    --batch-size 128 \
    --lr 1e-4 \
    --guidance-hidden 256 \
    --head-blocks ssm \
    --freeze-epochs 2 \
    --backbone-lr 1e-5 \
    2>&1 | tee "${SAVE_DIR}/train.log"

echo "=== MPRA posterior-guidance finetune (DGM-post) training complete: ${SAVE_DIR} ==="
