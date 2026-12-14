#!/bin/bash
# One training run on the current node. Creates the dump directories (every training rollout and validation generation is
# written to $POWERRL_WORK/powerrl/dumps/<exp>/{train,val}), resumes from the latest checkpoint of EXP_NAME if one exists,
# clears stale Ray state and calls scripts/run_ppo.sh. Expects a task config to be sourced (scripts/train.sh does it).
set -o pipefail
[ -n "${POWERRL_ROOT:-}" ] || source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env/powerrl_env.sh"
S=$POWERRL_ROOT/scripts; W=$POWERRL_WORK/powerrl; L=$W/logs
export CKPT_DIR=${CKPT_DIR:-$CKPT_ROOT/$EXP_NAME} LOG_FILE=${LOG_FILE:-$L/$EXP_NAME.log}
export HF_DATASETS_CACHE=$POWERRL_WORK/hf_home/datasets_$EXP_NAME    # per-run: concurrent arrow writes to one cache race
export EXTRA="${EXTRA:-} trainer.validation_data_dir=$W/dumps/$EXP_NAME/val trainer.rollout_data_dir=$W/dumps/$EXP_NAME/train"
export WANDB_RUN_ID=${WANDB_RUN_ID:-$(echo -n "powerrl/$EXP_NAME" | md5sum | cut -c1-16)} WANDB_RESUME=${WANDB_RESUME:-allow}   # one wandb run across resumes
mkdir -p $W/dumps/$EXP_NAME/val $W/dumps/$EXP_NAME/train $CKPT_DIR $HF_DATASETS_CACHE $L
[ -s $CKPT_DIR/latest_checkpointed_iteration.txt ] && { export VAL_BEFORE=False; echo "[run_arm] resuming $EXP_NAME from step $(cat $CKPT_DIR/latest_checkpointed_iteration.txt)"; }
echo "[run_arm] $(date) host=$(hostname -s) exp=$EXP_NAME ckpt=$CKPT_DIR" | tee -a $L/runs.log
cleanup() { pkill -u $USER -f "retrieval/server.py --port ${POWERRL_RETRIEVER_PORT:-8011}$" 2>/dev/null; }   # node-local retrieval service of the search task
trap cleanup EXIT
if [ -z "${RAY_ADDRESS:-}" ]; then ray stop --force >/dev/null 2>&1; rm -f /tmp/ray/ray_current_cluster; fi   # single-node run: no stale Ray state
bash $S/run_ppo.sh; rc=$?
echo "[run_arm] $(date) exp=$EXP_NAME finished rc=$rc latest=$(cat $CKPT_DIR/latest_checkpointed_iteration.txt 2>/dev/null)" | tee -a $L/runs.log
exit $rc
