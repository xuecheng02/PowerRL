#!/bin/bash
# One-time assets of the precise code debugging experiment under $POWERRL_WORK:
#   PDB/                                  PreciseCoder's PDB evaluator repo (+ BigCodeBench venv inside it)
#   datasets/pdb/{PDB-Single-Full,PDB-Single,PDB-Wild}  HF datasets;  datasets/pdb/lcb_tests.json  LiveCodeBench tests
#   models/Qwen3.5-9B                     base model
#   datasets/pdb_rl/, datasets/pdb_rl_cond/   training / validation / evaluation parquet files built by pdb/data/*.py
# Usage:  bash env/setup_pdb_assets.sh [all|dirs|pdb_repo|bcb_venv|hf_data|lcb_tests|model|build_data]
# Steps are idempotent. `build_data` executes unit tests (CPU, minutes with --workers 8).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env/powerrl_env.sh"
STEP=${1:-all}; D=$POWERRL_WORK/datasets/pdb
run() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }
if run dirs; then mkdir -p "$POWERRL_WORK"/{datasets,models,checkpoints,powerrl/{logs,wandb,dumps},hf_home}; echo "[assets] dirs under $POWERRL_WORK"; fi
if run pdb_repo; then
  [ -d "$PDB_REPO/.git" ] || git clone https://github.com/Bill1235813/PDB "$PDB_REPO"
  git -C "$PDB_REPO" checkout -q fbfa901 2>/dev/null || echo "[assets] PDB commit fbfa901 not found; using HEAD $(git -C "$PDB_REPO" rev-parse --short HEAD)"
  echo "[assets] PDB repo at $PDB_REPO"
fi
if run bcb_venv; then   # BigCodeBench tests import third-party libs; PDB vendors the package with a uv.lock -> isolated Python 3.10 venv
  UV=${UV:-$VERL_ENV/bin/uv}; command -v "$UV" >/dev/null || UV=uv
  ( cd "$PDB_REPO/dataset/bigcodebench/install" && UV_CACHE_DIR=$POWERRL_WORK/tools/uv_cache "$UV" sync --python 3.10 )
  "$BCB_PY" -c "import numpy, pandas, sklearn; print('[assets] BCB venv ok:', __import__('sys').executable)"
fi
if run hf_data; then
  mkdir -p "$D"; cd "$D"
  $VERL_PY - <<'PY'
from huggingface_hub import snapshot_download
for d in ["PDB-Single-Full", "PDB-Single", "PDB-Wild"]:
    snapshot_download(f"Precise-Debugging-Benchmarking/{d}", repo_type="dataset", local_dir=d); print("downloaded", d)
PY
fi
if run lcb_tests; then $VERL_PY "$POWERRL_ROOT/pdb/data/build_lcb_tests.py" --pdb "$D"; fi
if run model; then $VERL_PY -c "from huggingface_hub import snapshot_download; print('model at', snapshot_download('Qwen/Qwen3.5-9B', local_dir='$POWERRL_WORK/models/Qwen3.5-9B'))"; fi
if run build_data; then
  export PYTHONPATH=$POWERRL_ROOT/pdb/reward:${PYTHONPATH:-}
  $VERL_PY "$POWERRL_ROOT/pdb/data/build_pdb.py"       --pdb "$D" --pdb_repo "$PDB_REPO" --out_dir "$POWERRL_WORK/datasets/pdb_rl"
  $VERL_PY "$POWERRL_ROOT/pdb/data/build_pdb_cond.py"  --src "$POWERRL_WORK/datasets/pdb_rl" --out "$POWERRL_WORK/datasets/pdb_rl_cond"
  $VERL_PY "$POWERRL_ROOT/pdb/data/build_eval_ood.py"  --out "$POWERRL_WORK/datasets/pdb_rl_cond" --workers "${WORKERS:-8}"
  ls -la "$POWERRL_WORK/datasets/pdb_rl_cond"
fi
echo "[assets] done ($STEP)"
