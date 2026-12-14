#!/bin/bash
# Train one of the verl experiments of the paper on the current node (GPUS GPUs, default 4; gsm8k: 1):
#   bash scripts/train.sh effort|pdb|search|gsm8k     # full run (resumes from the latest checkpoint of EXP_NAME)
#   SMOKE=1 bash scripts/train.sh <task>              # 2 tiny steps: environment, data, reward manager and estimator end to end
#   DRY_RUN=1 bash scripts/train.sh <task>            # print the resolved hydra config, no GPU
#   VAL_ONLY=1 VAL_FILE=... VAL_N=... bash scripts/train.sh <task>   # validation-only pass of the latest checkpoint
# Every setting lives in <task>/config.sh (Appendix C of the paper); export a variable before calling to override it,
# e.g. STEPS=100 EXP_NAME=my_run bash scripts/train.sh effort.
set -o pipefail
TASK=${1:?effort|pdb|search|gsm8k}
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source $S/../env/powerrl_env.sh; export PATH=$VERL_ENV/bin:$PATH
[ -f "$POWERRL_ROOT/$TASK/config.sh" ] || { echo "unknown task $TASK (effort|pdb|search|gsm8k)"; exit 2; }
source $POWERRL_ROOT/$TASK/config.sh
if [ "${SMOKE:-0}" = "1" ]; then
  export STEPS=2 BATCH=${SMOKE_BATCH:-8} N=4 MINI_BS=${SMOKE_BATCH:-8} VAL_BEFORE=False VAL_FREQ=1000 SAVE_FREQ=-1 LOGGER='[console]' RESUME=disable VAL_N=1
  # verl validates after the last step whatever VAL_FREQ is: use a 40-row slice of the validation set for the smoke
  SMOKE_VAL=$POWERRL_WORK/datasets/smoke_val_${TASK}.parquet
  $VERL_PY -c "import pandas as pd, sys; pd.read_parquet(sys.argv[1]).head(40).to_parquet(sys.argv[2], index=False)" "$VAL_FILE" "$SMOKE_VAL" && export VAL_FILE=$SMOKE_VAL
  export EXP_NAME=smoke_$TASK CKPT_DIR=$POWERRL_WORK/checkpoints/smoke_$TASK LOG_FILE=$POWERRL_WORK/powerrl/logs/smoke_$TASK.log
fi
export CKPT_DIR=${CKPT_DIR:-$CKPT_ROOT/$EXP_NAME} LOG_FILE=${LOG_FILE:-$POWERRL_WORK/powerrl/logs/$EXP_NAME.log}
if [ "${DRY_RUN:-0}" = "1" ]; then exec bash $S/run_ppo.sh; fi
exec bash $S/run_arm.sh
