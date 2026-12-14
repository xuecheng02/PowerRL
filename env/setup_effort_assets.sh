#!/bin/bash
# One-time assets of the reasoning-effort experiment under $POWERRL_WORK:  bash env/setup_effort_assets.sh [dirs|model|data|all]
# Runs on a login node (CPU only; the HF downloads need internet). Re-running skips what exists.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source $HERE/powerrl_env.sh
PY=$VERL_PY; D=$POWERRL_WORK/datasets; M=$POWERRL_WORK/models; step=${1:-all}
has() { [ "$step" = all ] || [ "$step" = "$1" ]; }
if has dirs; then mkdir -p $D $M $POWERRL_WORK/checkpoints $POWERRL_WORK/powerrl/{logs,wandb,dumps} $POWERRL_WORK/hf_home; echo "[assets] dirs under $POWERRL_WORK"; fi
if has model; then
  repo=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B; name=${repo#*/}
  [ -f $M/$name/config.json ] || $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$repo', local_dir='$M/$name')"
  echo "[assets] model $M/$name"
fi
if has data; then   # DAPO-Math-17k x 5 levels (train), AIME24 + AIME25 x 5 levels (periodic validation)
  [ -f $D/effort_dapo17k/train.parquet ] || $PY $POWERRL_ROOT/effort/data/prepare_dapo.py --out_dir $D/effort_dapo17k
  echo "[assets] $D/effort_dapo17k ready"
fi
echo "[assets] done ($step)"
