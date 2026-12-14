# GSM8K (paper Section 5.1, Appendix B.1 and C.1): Qwen3-0.6B-Base on GSM8K train, objectives correct (binary) and short
# (binary: at most L = 120 tokens), five preference levels lambda_short in {0.1, 0.3, 0.5, 0.7, 0.9} stated as
# "Brevity level: b. <instruction>", 128 prompts x 16 rollouts, lr 1e-6, 600 steps on one GPU. R sets the exponent
# (the paper sweeps R in {0, 0.25, 0.5, 0.75, 1}; R=1 is RLOO), SEED the prompt order (unset, 1, 2 for the three seeds),
# ESTIMATOR the method: powerrl (default), or the baselines gdpo (GDPO, batch-whitened) and grpo (GRPO on the weighted sum).
# This experiment keeps the plain policy-gradient update: the recomputed-old-log-prob ratio (= 1 at one policy epoch, so no
# clipping in effect and no score centering), sequence-mean loss, validation by sampling at temperature 1.
# Build the model copy and the data once: bash env/setup_gsm8k_assets.sh
export TASK=gsm8k
export MODEL=${MODEL:-$POWERRL_WORK/models/Qwen3-0.6B-Base-plain}
export DATA_DIR=${DATA_DIR:-$POWERRL_WORK/datasets/gsm8k_L120}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet} VAL_FILE=${VAL_FILE:-$DATA_DIR/val.parquet}   # val = GSM8K test + MATH-500
export RM_PATH=$POWERRL_ROOT/gsm8k/reward/reward_manager.py RM_NAME=GSM8KRewardManager
export OBJ_KEYS=correctness_reward,length_reward WEIGHTS=0.5,0.5 ROW_LAMBDA_KEY=lam_b R=${R:-0.5} ESTIMATOR=${ESTIMATOR:-powerrl}
export LEN_LIMIT=${LEN_LIMIT:-120}                       # a response is short if it has at most this many tokens (the data rows carry it too)
export SCORE_CENTERING=${SCORE_CENTERING:-false} INFERENCE_RATIO=${INFERENCE_RATIO:-false} LOSS_AGG=${LOSS_AGG:-seq-mean-token-sum}
export N=${N:-16} BATCH=${BATCH:-128} MINI_BS=${MINI_BS:-128} LR=${LR:-1e-6}
export PROMPT_LEN=${PROMPT_LEN:-512} RESP_LEN=${RESP_LEN:-768} MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-32768} MAX_TOKEN_LEN=${MAX_TOKEN_LEN:-16384} MAX_NUM_SEQS=${MAX_NUM_SEQS:-512} GMU=${GMU:-0.45}
export GPUS=${GPUS:-1} LOGP_MBS=${LOGP_MBS:-32}
export STEPS=${STEPS:-600} SAVE_FREQ=${SAVE_FREQ:-20} VAL_FREQ=${VAL_FREQ:-20} VAL_N=${VAL_N:-16} VAL_BS=${VAL_BS:-4080} VAL_BEFORE=${VAL_BEFORE:-True}
export VAL_TEMP=1.0 VAL_TOP_P=1.0 VAL_TOP_K=-1           # validation samples 16 responses per prompt from the policy itself
export CLIP_LOW=${CLIP_LOW:-0.2} CLIP_HIGH=${CLIP_HIGH:-0.2} CKPT_KEEP=${CKPT_KEEP:-1}
export CKPT_ROOT=${CKPT_ROOT:-$POWERRL_WORK/checkpoints}
_ARM=powerrl_r$R; [ "$ESTIMATOR" = powerrl ] || _ARM=$ESTIMATOR
export EXP_NAME=${EXP_NAME:-gsm8k_${_ARM}${SEED:+_s$SEED}}
export EXTRA_LOG_KEYS=acc,short,response_length,has_answer,truncated STRATA_KEYS=""
export TASK_ARGS="+powerrl.len_limit=$LEN_LIMIT ${SEED:+data.seed=$SEED}"
