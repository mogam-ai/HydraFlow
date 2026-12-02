#!/bin/bash
# Train a BiGRU TE predictor on the 50 nt MPRA dataset (GSE114002; see the
# README for how to prepare it, then annotate.py for the MFE column). MFE itself needs no predictor (ViennaRNA
# folds any generated sequence directly); TE is a real MPRA readout that
# generated sequences don't have, so this is the model used both to relabel
# (already have real te, no relabeling needed here) and to evaluate generated
# sequences' TE.
set -e

cd "${HYDRAFLOW_SRC_DIR:?set HYDRAFLOW_SRC_DIR to the src/ directory of this repository, which holds the hydraflow package}"

EXP_ROOT="${HYDRAFLOW_OUTPUT_ROOT:-./runs}/MPRA"
CSV="${EXP_ROOT}/data/annotated.csv"
SAVE_DIR="${EXP_ROOT}/predictor_bigru_te"
mkdir -p "$SAVE_DIR"

CUDA_VISIBLE_DEVICES=${1:-0} python -m hydraflow.predictor.train_gru \
    --csv "$CSV" \
    --seq-col sequence \
    --target-col te \
    --reads-col readcount \
    --maxlen 50 \
    --save-dir "$SAVE_DIR" \
    --epochs 50 \
    --batch-size 512 \
    --lr 1e-3 \
    --seed 42 \
    2>&1 | tee "${SAVE_DIR}/train.log"

echo "=== TE GRU predictor training complete: ${SAVE_DIR} ==="
echo "    (best.pt + scaler.json + config.pkl written there)"
