#!/bin/bash
# One-time assets of the search-agent experiment:  bash env/setup_search_assets.sh [deps|model|data|all]
#   deps   faiss-cpu into $VERL_ENV (the retrieval service runs with RETRIEVER_PY = VERL_PY by default)
#   model  Qwen3.5-4B -> $POWERRL_WORK/models/
#   data   HotpotQA + MuSiQue parquet build -> $POWERRL_WORK/datasets/search_hotpot_musique (HF downloads on first use)
#   The wiki-18 corpus + e5 index (~150 GB, run on a GPU node): bash search/retrieval/build_wiki18_e5.sh
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env/powerrl_env.sh"
STEP=${1:-all}; S=$POWERRL_ROOT/search
step() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }
if step deps; then TMPDIR=$POWERRL_WORK/tmp/pip "$VERL_ENV/bin/pip" install --no-cache-dir faiss-cpu pyarrow pandas; $RETRIEVER_PY -c "import faiss, pyarrow, transformers; print('search deps ok')"; fi
if step model; then
  mkdir -p "$POWERRL_WORK/models"; d=$POWERRL_WORK/models/Qwen3.5-4B
  [ -f "$d/config.json" ] || $VERL_PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B', local_dir='$d')"
fi
if step data; then PYTHONPATH=$S $VERL_PY $S/data/build_search_data.py; fi
echo "[setup_search_assets] done ($STEP)"
