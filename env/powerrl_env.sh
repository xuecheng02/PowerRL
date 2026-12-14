# Shared environment of PowerRL. Every script sources this file first.
#   POWERRL_ROOT          repo root (derived from this file's location)
#   POWERRL_WORK          scratch root for datasets / models / checkpoints / logs / dumps   (REQUIRED; set in env/local.sh)
#   VERL_ENV / VERL_PY    conda env with verl 0.9 + vllm 0.27 (default $HOME/.conda/envs/verl) and its python
#   RETRIEVER_PY          python of the retrieval service (needs faiss-cpu + transformers; default VERL_PY)
#   MAZE_PY               python of the maze testbed (needs only torch + numpy; default VERL_PY)
#   PDB_REPO / PDB_SRC / BCB_PY   PreciseCoder's PDB evaluator checkout and its BigCodeBench venv (pdb task)
#   RAY_IP_PREFIX         IPv4 prefix of the node address Ray should bind (optional; default: the first address)
# Machine-specific values go in env/local.sh (git-ignored; see env/local.example.sh).
POWERRL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export POWERRL_ROOT
[ -f "$POWERRL_ROOT/env/local.sh" ] && source "$POWERRL_ROOT/env/local.sh"
: "${POWERRL_WORK:?POWERRL_WORK is not set: copy env/local.example.sh to env/local.sh and edit it}"
export POWERRL_WORK
export VERL_ENV=${VERL_ENV:-$HOME/.conda/envs/verl}
export VERL_PY=${VERL_PY:-$VERL_ENV/bin/python}
export RETRIEVER_PY=${RETRIEVER_PY:-$VERL_PY}
export RAY_IP_PREFIX=${RAY_IP_PREFIX:-}   # empty: Ray binds the node's first IPv4 address
export PDB_REPO=${PDB_REPO:-$POWERRL_WORK/PDB}
export PDB_SRC=${PDB_SRC:-$PDB_REPO/src}
export BCB_PY=${BCB_PY:-$PDB_REPO/dataset/bigcodebench/install/.venv/bin/python}
export HF_HOME=${HF_HOME:-$POWERRL_WORK/hf_home}
export WANDB_DIR=${WANDB_DIR:-$POWERRL_WORK/powerrl/wandb}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}   # no ninja/nvcc on the compute nodes
# NVIDIA libs shipped inside the conda env must shadow older system HPC-SDK libs (NCCL symbol mismatch otherwise)
_NVLIBS=$(echo "$VERL_ENV"/lib/python3*/site-packages/nvidia/*/lib | tr ' ' ':')
[ -d "${_NVLIBS%%:*}" ] && export LD_LIBRARY_PATH=$_NVLIBS:${LD_LIBRARY_PATH:-}
unset _NVLIBS
