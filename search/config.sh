# Cost-aware search agent: Qwen3.5-4B (thinking) on HotpotQA + MuSiQue train (24,737 questions),
# objectives EM (binary) and search cost = max(0, 1 - n/8) for a trajectory that answers after n searches (0 otherwise), five
# preference levels lambda_cost in {0, 0.2, 0.4, 0.6, 0.8} stated as "Search budget level: b. <instruction>", 128 x 16, lr 1e-6,
# 150 steps, at most 8 searches / 11 turns, 2,048 tokens per turn, 8,192-token trajectory (retrieved text included),
# e5-base-v2 dense retrieval over the 2018 Wikipedia passages of Search-R1 (top 3, at most 768 tokens per search).
# Assets: bash env/setup_search_assets.sh (deps, model, data) and bash search/retrieval/build_wiki18_e5.sh (wiki-18 + e5 index).
export TASK=search
export MODEL=${MODEL:-$POWERRL_WORK/models/Qwen3.5-4B}
export DATA_DIR=${DATA_DIR:-$POWERRL_WORK/datasets/search_hotpot_musique}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet} VAL_FILE=${VAL_FILE:-$DATA_DIR/val.parquet}   # val = 60 questions per class; test_full.parquet = full dev sets (VAL_ONLY=1)
export RM_PATH=$POWERRL_ROOT/search/reward/reward_manager.py RM_NAME=SearchRewardManager
export OBJ_KEYS=em_reward,cost_reward WEIGHTS=0.5,0.5 ROW_LAMBDA_KEY=lam_b R=${R:-0.5}
# plain update by default; INFERENCE_RATIO=true SCORE_CENTERING=true switch on the clip on the sampler ratio and score centering
export INFERENCE_RATIO=${INFERENCE_RATIO:-false} SCORE_CENTERING=${SCORE_CENTERING:-false}
export POWERRL_LEVELS=${POWERRL_LEVELS:-0,0.2,0.4,0.6,0.8}
export POWERRL_MAX_SEARCHES=${POWERRL_MAX_SEARCHES:-8} POWERRL_MAX_TURNS=${POWERRL_MAX_TURNS:-11} POWERRL_TURN_TOKENS=${POWERRL_TURN_TOKENS:-2048}
export POWERRL_TOPK=${POWERRL_TOPK:-3} POWERRL_MAX_INFO_TOKENS=${POWERRL_MAX_INFO_TOKENS:-768} POWERRL_BUDGET_C=${POWERRL_BUDGET_C:-8}
export POWERRL_WIKI18_DIR=${POWERRL_WIKI18_DIR:-$POWERRL_WORK/retrieval/wiki18_e5} POWERRL_E5_DEVICE=${POWERRL_E5_DEVICE:-cuda}
export POWERRL_RETRIEVER_PORT=${POWERRL_RETRIEVER_PORT:-8011}
export POWERRL_RETRIEVER_URL=${POWERRL_RETRIEVER_URL:-http://127.0.0.1:$POWERRL_RETRIEVER_PORT}   # separate line: expands the port after it is set
export N=${N:-16} BATCH=${BATCH:-128} MINI_BS=${MINI_BS:-128} LR=${LR:-1e-6}
export PROMPT_LEN=${PROMPT_LEN:-1024} RESP_LEN=${RESP_LEN:-8192} MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384} MAX_TOKEN_LEN=${MAX_TOKEN_LEN:-32768} MAX_NUM_SEQS=${MAX_NUM_SEQS:-512} GMU=${GMU:-0.7}
export STEPS=${STEPS:-150} SAVE_FREQ=${SAVE_FREQ:-25} VAL_FREQ=${VAL_FREQ:-25} VAL_N=${VAL_N:-1} VAL_BS=${VAL_BS:-256} VAL_BEFORE=${VAL_BEFORE:-True}
export VAL_TEMP=0.6 VAL_TOP_P=0.95 VAL_TOP_K=10
export CLIP_LOW=${CLIP_LOW:-0.2} CLIP_HIGH=${CLIP_HIGH:-0.28} CKPT_KEEP=${CKPT_KEEP:-2}
export CKPT_ROOT=${CKPT_ROOT:-$POWERRL_WORK/checkpoints} ROLLOUT_MODE=async AGENT_WORKERS=${AGENT_WORKERS:-16} THINK=${THINK:-True}
export EXP_NAME=${EXP_NAME:-search_powerrl_r${R}_4b}
export EXTRA_LOG_KEYS=f1,cover_em,has_answer,n_search,over_hop,hit_length,search_limited,retrieval_failed,response_length,policy_tokens STRATA_KEYS=hop,source_id
export PYTHONPATH=$POWERRL_ROOT/search${PYTHONPATH:+:$PYTHONPATH}
export TASK_ARGS="data.return_raw_chat=True +data.apply_chat_template_kwargs.enable_thinking=$THINK actor_rollout_ref.rollout.agent.default_agent_loop=search_r1 actor_rollout_ref.rollout.agent.agent_loop_config_path=$POWERRL_ROOT/search/rollout/agent_loops.yaml actor_rollout_ref.rollout.agent.num_workers=$AGENT_WORKERS"
export PRE_RUN_HOOK=$POWERRL_ROOT/search/scripts/start_retriever.sh   # run_ppo.sh starts the node-local retrieval service first
