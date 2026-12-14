#!/bin/bash
# Build the training conda env (verl 0.9.0 + vllm 0.27.1 + torch 2.13/cu130, Python 3.11; built on aarch64 GH200 nodes).
#   bash env/setup_verl_env.sh                 # creates $VERL_ENV (default ~/.conda/envs/verl)
# env/verl_env_freeze.txt is the exact `pip freeze` of the environment the experiments ran in (2026-10-19).
# Two packages need care on aarch64/cu13: flash_attn (2.8.3.post1) and flashinfer-python (0.6.16.post3). If pip finds no
# wheel, install them from their GitHub release wheels for aarch64 + CUDA 13 / torch 2.13, or build from source, then
# re-run this script (pip skips what is already satisfied).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VERL_ENV=${VERL_ENV:-$HOME/.conda/envs/verl}
if ! command -v conda >/dev/null 2>&1; then
  module load anaconda3_gpu 2>/dev/null || { echo "[setup] conda not found: load or install a conda/miniforge first"; exit 1; }
fi
[ -x "$VERL_ENV/bin/python" ] || conda create -y -p "$VERL_ENV" python=3.11 pip
PY=$VERL_ENV/bin/python
export PIP_NO_CACHE_DIR=1 TMPDIR=${TMPDIR:-${POWERRL_WORK:-/tmp}/pip_tmp}; mkdir -p "$TMPDIR"
# 1) everything pinned (torch wheels for linux-aarch64 on PyPI are CUDA builds; verl pulls its own extras)
$PY -m pip install --no-deps -r "$HERE/verl_env_freeze.txt" || {
  echo "[setup] some pins failed (usually flash_attn / flashinfer on aarch64). Install those two by hand, then re-run."; exit 1; }
# 2) flashinfer 0.6.16.post3 uses `array.array[int]` annotations that Python 3.11 cannot evaluate at import time
FDX=$VERL_ENV/lib/python3.11/site-packages/flashinfer/comm/fd_exchange.py
if [ -f "$FDX" ] && ! head -1 "$FDX" | grep -q "__future__"; then
  sed -i '1i from __future__ import annotations  # patched: array.array[int] annotations are not valid on Python 3.11' "$FDX"
  echo "[setup] patched $FDX"
fi
# 3) uv (BigCodeBench evaluator venv of the pdb task, see env/setup_pdb_assets.sh)
$PY -m pip install "uv==0.13.1"
# 4) sanity
$PY - <<'EOF'
import torch, verl, vllm, transformers, flashinfer
print("torch", torch.__version__, "| verl", verl.__version__, "| vllm", vllm.__version__, "| transformers", transformers.__version__, "| flashinfer", flashinfer.__version__)
import flash_attn; print("flash_attn", flash_attn.__version__)
EOF
echo "[setup] verl env ready at $VERL_ENV"
