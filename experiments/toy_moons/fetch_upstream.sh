#!/bin/bash
# Fetch the three Discrete-Guidance-Matching modules this benchmark imports.
# Not shipped here: partly CC BY-NC 4.0 upstream. See the README's "License".
# Pinned and checksummed -- review what lands here before importing it.
set -euo pipefail

COMMIT=ec2a83f717875a8878525933a07bf7035f42763d
ROOT="https://raw.githubusercontent.com/WanZhengyan/Discrete-Guidance-Matching/${COMMIT}"
BASE="${ROOT}/Simulation_2D"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SUMS="fbb71c9f939ed0da27fc16e43713982001ed794d5198d07c01e8fa86a5a2c261  discrete_solver.py
7c6b488c670424f4a1b284adb8cd1530799842340df7bbcda7431835f76297ce  model_toy.py
f402bbd1dc41803f1952f9245403e07e36085b958493373aec173166ad345a68  utils.py"

for f in discrete_solver.py model_toy.py utils.py; do
    curl -fsSL "${BASE}/${f}" -o "${DEST}/${f}"
    echo "fetched -> ${DEST}/${f}"
done

curl -fsSL "${ROOT}/LICENSE" -o "${DEST}/UPSTREAM_LICENSE"
echo "fetched -> ${DEST}/UPSTREAM_LICENSE"

if command -v sha256sum >/dev/null; then
    (cd "$DEST" && printf '%s\n' "$SUMS" | sha256sum -c -)
else
    (cd "$DEST" && printf '%s\n' "$SUMS" | shasum -a 256 -c -)
fi
echo "checksums OK"
