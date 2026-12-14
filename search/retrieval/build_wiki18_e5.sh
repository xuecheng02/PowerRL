#!/bin/bash
# Download the Search-R1 wiki-18 corpus, the prebuilt e5-base-v2 FAISS indexes (HNSW64 for CPU, Flat for GPU/eval) and the
# e5-base-v2 model into $DEST, assemble the index parts, and run a smoke retrieval. Run on a compute node (fast HF egress).
#   bash search/retrieval/build_wiki18_e5.sh [DEST=$POWERRL_WORK/retrieval/wiki18_e5] [flat|hnsw|both]
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env/powerrl_env.sh"
set -e
DEST=${1:-$POWERRL_WORK/retrieval/wiki18_e5}; WHICH=${2:-both}; mkdir -p $DEST; cd $DEST
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=$DEST/hf_home
PY=$RETRIEVER_PY
dl() {  # dl REPO TYPE LOCAL_DIR
  $PY - "$1" "$2" "$3" <<'PYEOF'
import sys; from huggingface_hub import snapshot_download
repo, rtype, out = sys.argv[1:4]
print(snapshot_download(repo_id=repo, repo_type=(None if rtype == "model" else rtype), local_dir=out, max_workers=8), flush=True)
PYEOF
}
echo "[wiki18] start $(date) host=$(hostname) dest=$DEST"
[ -f wiki-18.jsonl ] || { dl PeterJinGo/wiki-18-corpus dataset corpus_dl && gzip -dc corpus_dl/wiki-18.jsonl.gz > wiki-18.jsonl.tmp && mv wiki-18.jsonl.tmp wiki-18.jsonl; }
# the .gz is a gzipped tar -> strip the tar header / NUL padding (idempotent) and verify the record count against the index
$RETRIEVER_PY $POWERRL_ROOT/search/retrieval/fix_wiki18_tar.py $DEST/wiki-18.jsonl --expect 21015324
wc -l wiki-18.jsonl
[ -f e5-base-v2/config.json ] || dl intfloat/e5-base-v2 model e5-base-v2 >/dev/null
if [ "$WHICH" != "flat" ] && [ ! -f e5_HNSW64.index ]; then
  dl PeterJinGo/wiki-18-e5-index-HNSW64 dataset hnsw_dl
  cat hnsw_dl/part_* > e5_HNSW64.index.tmp && mv e5_HNSW64.index.tmp e5_HNSW64.index && rm -rf hnsw_dl
fi
if [ "$WHICH" != "hnsw" ] && [ ! -f e5_Flat.index ]; then
  dl PeterJinGo/wiki-18-e5-index dataset flat_dl
  cat flat_dl/part_* > e5_Flat.index.tmp && mv e5_Flat.index.tmp e5_Flat.index && rm -rf flat_dl
fi
rm -rf corpus_dl hf_home; ls -la $DEST; du -sh $DEST
echo "[wiki18] smoke test (HNSW64 on CPU, e5 on GPU if available)"
cd $POWERRL_ROOT/search && PYTHONPATH=. POWERRL_WIKI18_DIR=$DEST $PY - <<'PYEOF'
import time, resource
from retrieval.dense_retriever import DenseRetriever
t=time.time(); r=DenseRetriever().load(); print("load s", round(time.time()-t))
qs=["Who directed the film that won Best Picture in 1995?", "capital of the country where Mount Kilimanjaro is located", "Arthur's Magazine first published", "Kimi Raikkonen Ferrari championship year", "When was the institute that owned The Collegian founded?"]
t=time.time(); res=r.search_batch(qs, 3); print("5 queries s", round(time.time()-t,2))
for q, rr in zip(qs, res): print("Q:", q); [print("   ", d["title"], "|", d["text"][:90]) for d in rr]
t=time.time(); r.search_batch(qs*50, 3); print("250 queries s", round(time.time()-t,2))
print("maxrss GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 1))
PYEOF
echo "[wiki18] done $(date)"
