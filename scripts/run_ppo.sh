#!/bin/bash
# The single verl launcher of the repo. A task config (effort/config.sh, pdb/config.sh, search/config.sh, gsm8k/config.sh) exports
# every knob; scripts/train.sh sources it and calls this script. Default settings (paper, Appendix C; the task configs override some):
#   PowerRL advantage (algorithm.adv_estimator=powerrl) with exponent R=0.5, leave-one-out baseline, preference-conditioned
#   lambda = (1-b, b) from extra_info[lam_b], AdamW at a constant learning rate, no KL / entropy term, token-mean loss, one
#   policy epoch, temperature 1.0 sampling, dynamic batching.
#   INFERENCE_RATIO=true (effort/config.sh): PPO clipping on the ratio against the INFERENCE policy (verl rollout_correction
#   bypass mode: old_log_prob = the vLLM log-probs of the sampled tokens, so the clipped ratio also bounds the
#   training/inference mismatch). The default (false) is the recomputed-old-log-prob ratio, which is 1 at one policy epoch.
#   SCORE_CENTERING=true (effort/config.sh, needs INFERENCE_RATIO=true): score centering of that update with the sampler's
#   SC_TOPK most likely tokens per position (powerrl/score_centering; SC_TOPK=32 SC_EPS=1e-6 SC_CHUNK=2048).
# Knobs (env): MODEL TRAIN_FILE VAL_FILE RM_PATH RM_NAME OBJ_KEYS WEIGHTS R ROW_LAMBDA_KEY SCORE_CENTERING INFERENCE_RATIO
#   SC_TOPK SC_EPS SC_CHUNK
#   ESTIMATOR (powerrl; the baselines of the GSM8K comparison: gdpo = GDPO with the level of each prompt, grpo = verl's GRPO on the weighted reward)
#   N BATCH MINI_BS LR WEIGHT_DECAY GRAD_CLIP CLIP_LOW CLIP_HIGH LOSS_AGG TEMP PROMPT_LEN RESP_LEN STEPS SAVE_FREQ VAL_FREQ VAL_N VAL_BEFORE
#   VAL_TEMP VAL_TOP_P VAL_TOP_K GPUS NODES GMU TP OFFLOAD MAX_TOKEN_LEN MAX_BATCHED_TOKENS MAX_NUM_SEQS CKPT_KEEP RESUME
#   EXP_NAME CKPT_DIR LOG_FILE PROJECT LOGGER EXTRA_LOG_KEYS STRATA_KEYS ROLLOUT_MODE TASK_ARGS EXTRA
#   DRY_RUN=1 composes and prints the resolved hydra config (no GPU, no Ray) and exits.   VAL_ONLY=1 runs validation only.
set -o pipefail
[ -n "${POWERRL_ROOT:-}" ] || source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env/powerrl_env.sh"
: "${VERL_PY:?VERL_PY unset (source env/powerrl_env.sh)}"
: "${MODEL:?MODEL unset}" "${TRAIN_FILE:?TRAIN_FILE unset}" "${VAL_FILE:?VAL_FILE unset}" "${RM_PATH:?RM_PATH unset}" "${RM_NAME:?RM_NAME unset}"
: "${OBJ_KEYS:?OBJ_KEYS unset}" "${EXP_NAME:?EXP_NAME unset}"
WORK=$POWERRL_WORK; EXP=$EXP_NAME; export POWERRL_EXP_NAME=$EXP
CKPT=${CKPT_DIR:-${CKPT_ROOT:-$WORK/checkpoints}/$EXP}
LOGF=${LOG_FILE:-$WORK/powerrl/logs/$EXP.log}
export HF_HOME=${HF_HOME:-$WORK/hf_home} PYTHONPATH=$POWERRL_ROOT:${PYTHONPATH:-}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/powerrl/vllm_cache/$EXP}
mkdir -p "$CKPT" "$(dirname "$LOGF")" "$VLLM_CACHE_ROOT"
R=${R:-0.5}; WEIGHTS=${WEIGHTS:-0.5,0.5}; ROW_LAMBDA_KEY=${ROW_LAMBDA_KEY:-lam_b}
ESTIMATOR=${ESTIMATOR:-powerrl}; ADV_EST=$ESTIMATOR; [ "$ESTIMATOR" = gdpo ] && ADV_EST=gdpo_lambda
SCORE_CENTERING=${SCORE_CENTERING:-false}; INFERENCE_RATIO=${INFERENCE_RATIO:-false}
CLIP_LOW=${CLIP_LOW:-0.2}; CLIP_HIGH=${CLIP_HIGH:-0.28}
ROWL=""; [ -n "$ROW_LAMBDA_KEY" ] && ROWL="+powerrl.row_lambda_key=$ROW_LAMBDA_KEY"
# inference-policy ratio: the PPO ratio is pi_theta / pi_inference (rollout log-probs as old_log_probs) and is clipped
CORR_ARGS="algorithm.rollout_correction.bypass_mode=False"
if [ "${INFERENCE_RATIO}" = "true" ]; then
  CORR_ARGS="algorithm.rollout_correction.bypass_mode=True algorithm.rollout_correction.loss_type=ppo_clip actor_rollout_ref.rollout.calculate_log_probs=True"
fi
# score centering: the sampler returns its top-k log-probs and the actor subtracts the expected weighted score (powerrl/score_centering)
SC_ARGS=""
if [ "${SCORE_CENTERING}" = "true" ]; then
  SC_TOPK=${SC_TOPK:-32}
  SC_ARGS="++actor_rollout_ref.rollout.custom={score_centering:{center:true,topk:$SC_TOPK,eps:${SC_EPS:-1e-6},weight:ppo_clip,chunk_size:${SC_CHUNK:-2048}}} ++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=$SC_TOPK"
fi
[ -n "${PRE_RUN_HOOK:-}" ] && [ "${DRY_RUN:-0}" != "1" ] && { bash "$PRE_RUN_HOOK" || { echo "[run_ppo] FATAL: pre-run hook failed"; exit 4; }; }
# Ray must bind the node's IPv4 address on the cluster network (RAY_IP_PREFIX): on some nodes Ray's auto-detected address is an
# external interface that the driver cannot reach ("Failed to connect to GCS at ...").
RAY_IP_ARG=""
if [ -z "${RAY_ADDRESS:-}" ]; then
  NODE_IP=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -m1 "^${RAY_IP_PREFIX//./\\.}")
  [ -n "$NODE_IP" ] && RAY_IP_ARG="+ray_kwargs.ray_init._node_ip_address=$NODE_IP"
fi
VAL_ONLY_ARGS=""; [ "${VAL_ONLY:-0}" = "1" ] && VAL_ONLY_ARGS="trainer.val_only=True trainer.val_before_train=True"
echo "[run_ppo] exp=$EXP estimator=$ESTIMATOR r=$R weights=[$WEIGHTS] row_lambda=${ROW_LAMBDA_KEY:-none} score_centering=$SCORE_CENTERING inference_ratio=$INFERENCE_RATIO clip=$CLIP_LOW/$CLIP_HIGH T=${TEMP:-1.0} M=${N:-16} batch=${BATCH:-128} mini=${MINI_BS:-128} resp=${RESP_LEN:-16384} lr=${LR:-1e-6} steps=${STEPS:-300} model=$MODEL data=$TRAIN_FILE ckpt=$CKPT"
$VERL_PY -m powerrl.main_ppo ${DRY_RUN:+--cfg job --resolve} \
  algorithm.adv_estimator=$ADV_EST algorithm.use_kl_in_reward=False $CORR_ARGS $SC_ARGS \
  +powerrl.r=$R +powerrl.objective_keys=[$OBJ_KEYS] +powerrl.objective_weights=[$WEIGHTS] +powerrl.baseline=${BASELINE:-loo} \
  $ROWL \
  +powerrl.extra_log_keys=[${EXTRA_LOG_KEYS:-acc,response_length,truncated}] +powerrl.strata_keys=[${STRATA_KEYS:-}] ${TASK_ARGS:-} \
  reward.reward_manager.source=importlib reward.reward_manager.module.path=$RM_PATH reward.reward_manager.name=$RM_NAME \
  data.train_files=$TRAIN_FILE data.val_files=$VAL_FILE data.train_batch_size=${BATCH:-128} data.val_batch_size=${VAL_BS:-256} \
  data.max_prompt_length=${PROMPT_LEN:-1024} data.max_response_length=${RESP_LEN:-16384} data.filter_overlong_prompts=True data.truncation=error \
  data.dataloader_num_workers=0 \
  actor_rollout_ref.model.path=$MODEL actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=${LR:-1e-6} actor_rollout_ref.actor.optim.weight_decay=${WEIGHT_DECAY:-0.01} actor_rollout_ref.actor.grad_clip=${GRAD_CLIP:-1.0} \
  actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BS:-128} actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${MAX_TOKEN_LEN:-36864} \
  actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG:-token-mean} actor_rollout_ref.actor.clip_ratio_low=$CLIP_LOW actor_rollout_ref.actor.clip_ratio_high=$CLIP_HIGH \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.kl_loss_coef=0.0 actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=${OFFLOAD:-False} actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OFFLOAD:-False} \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOGP_MBS:-4} actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOGP_MBS:-4} \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=${ROLLOUT_MODE:-async} actor_rollout_ref.rollout.tensor_model_parallel_size=${TP:-1} \
  actor_rollout_ref.rollout.gpu_memory_utilization=${GMU:-0.75} actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS:-512} \
  actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_BATCHED_TOKENS:-32768} \
  actor_rollout_ref.rollout.temperature=${TEMP:-1.0} actor_rollout_ref.rollout.n=${N:-16} \
  actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMP:-0.6} actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P:-0.95} \
  actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K:--1} actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.n=${VAL_N:-1} \
  trainer.project_name=${PROJECT:-powerrl} trainer.experiment_name=$EXP trainer.default_local_dir=$CKPT trainer.logger="${LOGGER:-[console,wandb]}" \
  trainer.n_gpus_per_node=${GPUS:-4} trainer.nnodes=${NODES:-1} trainer.val_before_train=${VAL_BEFORE:-True} trainer.test_freq=${VAL_FREQ:-25} \
  trainer.save_freq=${SAVE_FREQ:-25} trainer.max_actor_ckpt_to_keep=${CKPT_KEEP:-2} trainer.total_training_steps=${STEPS:-300} trainer.total_epochs=100 \
  trainer.resume_mode=${RESUME:-auto} trainer.use_v1=False $RAY_IP_ARG $VAL_ONLY_ARGS ${EXTRA:-} \
  2>&1 | tee -a "$LOGF" | { grep -vE "it/s\]$" || true; }
RC=${PIPESTATUS[0]}
[ "$RC" = "0" ] || { echo "[run_ppo] FATAL: verl exited rc=$RC (log: $LOGF)"; exit $RC; }
echo "[run_ppo] done. log: $LOGF"
