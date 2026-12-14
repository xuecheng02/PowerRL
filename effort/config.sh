# Reasoning effort control (paper Section 5.2, Table 3): DeepSeek-R1-Distill-Qwen-1.5B on DAPO-Math-17k, 16K response limit,
# objectives correctness (binary) and length = max(0, 1 - l/L) with L = 16,384, five preference levels
# lambda_length in {0, 0.2, 0.4, 0.6, 0.8} stated as ORBIT-style system prompts, 128 prompts x 16 rollouts, lr 1e-6, 1,500 steps.
# Build the data once: bash env/setup_effort_assets.sh
export TASK=effort
export MODEL=${MODEL:-$POWERRL_WORK/models/DeepSeek-R1-Distill-Qwen-1.5B}
export DATA_DIR=${DATA_DIR:-$POWERRL_WORK/datasets/effort_dapo17k}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet} VAL_FILE=${VAL_FILE:-$DATA_DIR/val.parquet}
export RM_PATH=$POWERRL_ROOT/effort/reward/reward_manager.py RM_NAME=EffortRewardManager
export OBJ_KEYS=correctness_reward,length_reward WEIGHTS=0.5,0.5 ROW_LAMBDA_KEY=lam_b R=${R:-0.5}
# PPO clip on the ratio against the vLLM sampler, with score centering over the sampler's 32 most likely tokens per position
export INFERENCE_RATIO=${INFERENCE_RATIO:-true} SCORE_CENTERING=${SCORE_CENTERING:-true} SC_TOPK=${SC_TOPK:-32}
export POWERRL_LEVELS=${POWERRL_LEVELS:-0,0.2,0.4,0.6,0.8}
export LEN_LMAX=${LEN_LMAX:-16384}                      # length reward 1 - l/Lmax (truncated response -> 0)
export N=${N:-16} BATCH=${BATCH:-128} MINI_BS=${MINI_BS:-128} LR=${LR:-1e-6}
export PROMPT_LEN=${PROMPT_LEN:-1024} RESP_LEN=${RESP_LEN:-16384} MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-32768} MAX_TOKEN_LEN=${MAX_TOKEN_LEN:-36864} MAX_NUM_SEQS=${MAX_NUM_SEQS:-512} GMU=${GMU:-0.75}
export STEPS=${STEPS:-1500} SAVE_FREQ=${SAVE_FREQ:-25} VAL_FREQ=${VAL_FREQ:-25} VAL_N=${VAL_N:-8} VAL_BS=${VAL_BS:-300} VAL_BEFORE=${VAL_BEFORE:-True}
export VAL_TEMP=0.6 VAL_TOP_P=0.95 VAL_TOP_K=20          # validation decoding as in the paper's evaluation protocol
export CLIP_LOW=${CLIP_LOW:-0.2} CLIP_HIGH=${CLIP_HIGH:-0.28} CKPT_KEEP=${CKPT_KEEP:-2}
export CKPT_ROOT=${CKPT_ROOT:-$POWERRL_WORK/checkpoints}
export EXP_NAME=${EXP_NAME:-effort_powerrl_r${R}_dapo17k_16k}
export EXTRA_LOG_KEYS=acc,response_length,truncated,valid STRATA_KEYS=""
export TASK_ARGS="+powerrl.len_lmax=$LEN_LMAX +powerrl.verifier=${VERIFIER:-math_verify}"
