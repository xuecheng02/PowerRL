#!/bin/bash
# Start the node-local retrieval service (e5-base-v2 + FAISS HNSW over wiki-18; RETRIEVER_PY needs faiss-cpu + transformers)
# and wait for /health. Used as PRE_RUN_HOOK by search/config.sh; idempotent (exits 0 when the port already serves).
#   bash search/scripts/start_retriever.sh [port]     log: $POWERRL_WORK/powerrl/logs/retriever_<port>_<host>.log
[ -n "${POWERRL_ROOT:-}" ] || source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env/powerrl_env.sh"
PORT=${1:-${POWERRL_RETRIEVER_PORT:-8011}}; LOG=$POWERRL_WORK/powerrl/logs/retriever_${PORT}_$(hostname -s).log; mkdir -p $(dirname $LOG)
if curl -sf --max-time 2 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then echo "[retriever] already serving on :$PORT"; exit 0; fi
export POWERRL_WIKI18_DIR=${POWERRL_WIKI18_DIR:-$POWERRL_WORK/retrieval/wiki18_e5} POWERRL_E5_DEVICE=${POWERRL_E5_DEVICE:-cuda}
[ -f $POWERRL_WIKI18_DIR/e5_HNSW64.index ] || { echo "[retriever] no index at $POWERRL_WIKI18_DIR (bash search/retrieval/build_wiki18_e5.sh)"; exit 1; }
cd $POWERRL_ROOT/search && PYTHONPATH=$POWERRL_ROOT/search nohup $RETRIEVER_PY retrieval/server.py --port $PORT > $LOG 2>&1 &
PID=$!; echo "[retriever] pid=$PID port=$PORT log=$LOG (the index takes a few minutes to load)"
for i in $(seq 1 600); do curl -sf --max-time 2 http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { echo "[retriever] ready after ${i}x2s"; exit 0; }; kill -0 $PID 2>/dev/null || { echo "[retriever] died, see $LOG"; exit 1; }; sleep 2; done
echo "[retriever] timeout waiting for :$PORT"; exit 1
