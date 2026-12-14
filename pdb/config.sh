# Precise code debugging: Qwen3.5-9B on PDB-Single (train split of pdb/data/build_pdb.py, 5,276
# programs x 5 levels), objectives pass (unit tests, binary) and line-level edit precision (continuous), five preference levels
# lambda_precision in {0.1, 0.3, 0.5, 0.7, 0.9} stated as "Edit budget level: b. <instruction>", 32 prompts x 16 rollouts,
# minibatch 16 prompts, lr 2e-6, 300 steps, prompt 4,096 / thinking 4,096 / response 6,144 tokens, PPO clip 0.2 / 0.28.
# Assets: bash env/setup_pdb_assets.sh (PDB evaluator repo, BigCodeBench venv, HF data, model, parquet builds).
export TASK=pdb
export MODEL=${MODEL:-$POWERRL_WORK/models/Qwen3.5-9B}
export DATA_DIR=${DATA_DIR:-$POWERRL_WORK/datasets/pdb_rl_cond}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet} VAL_FILE=${VAL_FILE:-$DATA_DIR/val_v2.parquet}
export RM_PATH=$POWERRL_ROOT/pdb/reward/reward_manager.py RM_NAME=PDBRewardManager
export OBJ_KEYS=pass_reward,precision_reward WEIGHTS=0.5,0.5 ROW_LAMBDA_KEY=lam_b R=${R:-0.5}
# plain update by default; INFERENCE_RATIO=true SCORE_CENTERING=true switch on the clip on the sampler ratio and score centering
export INFERENCE_RATIO=${INFERENCE_RATIO:-false} SCORE_CENTERING=${SCORE_CENTERING:-false}
export PDB_EXEC_TIMEOUT=${PDB_EXEC_TIMEOUT:-60} PDB_EPS=${PDB_EPS:-1} POWERRL_THINK_BUDGET=${POWERRL_THINK_BUDGET:-4096}
export N=${N:-16} BATCH=${BATCH:-32} MINI_BS=${MINI_BS:-16} LR=${LR:-2e-6}
export PROMPT_LEN=${PROMPT_LEN:-4096} RESP_LEN=${RESP_LEN:-6144} MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384} MAX_TOKEN_LEN=${MAX_TOKEN_LEN:-16384} MAX_NUM_SEQS=${MAX_NUM_SEQS:-256} GMU=${GMU:-0.5}
export STEPS=${STEPS:-300} SAVE_FREQ=${SAVE_FREQ:-25} VAL_FREQ=${VAL_FREQ:-25} VAL_N=${VAL_N:-1} VAL_BS=${VAL_BS:-256} VAL_BEFORE=${VAL_BEFORE:-True}
export VAL_TEMP=0.6 VAL_TOP_P=0.95 VAL_TOP_K=10          # the final evaluation decodes 8 samples/problem at these settings (VAL_ONLY=1 VAL_N=8)
export CLIP_LOW=${CLIP_LOW:-0.2} CLIP_HIGH=${CLIP_HIGH:-0.28} CKPT_KEEP=${CKPT_KEEP:-1}   # 106 GB per 9B checkpoint
export CKPT_ROOT=${CKPT_ROOT:-$POWERRL_WORK/checkpoints}
export EXP_NAME=${EXP_NAME:-pdb_powerrl_r${R}_9b}
export EXTRA_LOG_KEYS=acc,precision,recall,edited,noop,has_code,truncated,tle,think_tokens,think_hit_budget,response_length,infra_err STRATA_KEYS=n_bugs
export PYTHONPATH=$POWERRL_ROOT/pdb${PYTHONPATH:+:$PYTHONPATH}
export TASK_ARGS="actor_rollout_ref.rollout.agent.default_agent_loop=budget_think actor_rollout_ref.rollout.agent.agent_loop_config_path=$POWERRL_ROOT/pdb/rollout/agent_loops.yaml"
