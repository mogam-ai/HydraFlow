#!/bin/bash
# Installs hydraflow and the HydraRNA encoder stack into the active Python 3.10 env.
# Tested: CUDA 12.1, torch 2.5.1, Python 3.10, linux_x86_64.
#
#   conda create -n hydraflow python=3.10 -y && conda activate hydraflow
#   bash install.sh            # BUILD_DIR=<dir> to change where fairseq/flash-attention are cloned
set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$(mkdir -p "${BUILD_DIR:-$CODE_DIR/build}" && cd "${BUILD_DIR:-$CODE_DIR/build}" && pwd)"

echo "== 1. torch (CUDA 12.1) + transformers"
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
# mamba_ssm depends on unpinned transformers and breaks on v5; install a v4 first.
pip install transformers==4.57.6

echo "== 2. mamba_ssm, causal_conv1d"
pip install https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/causal_conv1d-1.5.0.post8+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
python -c "import torch; print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI)"  # expect: 2.5.1+cu121 12.1 False
python -c "import mamba_ssm"

echo "== 3. fairseq (HydraRNA's fork; provides the masked_lm_span task)"
cd "$BUILD_DIR"
[ -d HydraRNA ] || git clone https://github.com/GuipengLi/HydraRNA.git
cd HydraRNA
git checkout 2a3f5a26ec8963df6d34190abae4441d2bde4fa3
cd fairseq
pip install tensorboardX pysam cython
cython fairseq/data/data_utils_fast.pyx -3
cython fairseq/data/token_block_utils_fast.pyx -3
# pip>=24.1 rejects omegaconf 2.0.6's "PyYAML>=5.1.*" specifier.
pip install pip==24.0
pip install omegaconf==2.0.6 hydra-core==1.0.7
pip install --no-build-isolation -e .

echo "== 4. flash-attn + fused_dense_lib"
# fused_dense_lib is required (hydraRNA uses fused_bias_fc=True) and is not in the flash-attn wheel.
pip install flash-attn==2.6.1 --no-build-isolation
cd "$BUILD_DIR"
[ -d flash-attention ] || git clone https://github.com/Dao-AILab/flash-attention
cd flash-attention
git checkout v2.6.1
cd csrc/fused_dense_lib
pip install .

echo "== 5. hydraflow"
cd "$CODE_DIR"
pip install -e .

python -c "
import fairseq, flash_attn, fused_dense_lib, mamba_ssm
from fairseq.tasks import TASK_REGISTRY
assert 'masked_lm_span' in TASK_REGISTRY, 'fairseq is not the HydraRNA fork'
from hydraflow.hydraRNA import build_hydraRNA
print('hydraflow install OK')
"
