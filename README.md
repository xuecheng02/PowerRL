# PowerRL: Learning Controllable Trade-offs in Language Models

Code to train the experiments of *PowerRL: Learning Controllable Trade-offs in Language Models*

GSM8K (Section 5.1), reasoning effort control (Section 5.2), precise code debugging (Section 5.3), the cost-aware search
agent (Section 5.4) and the maze-navigation testbed (Appendix B.2). One estimator, one launcher, one config file per task with
the values of Appendix C. The exponent r is a knob, and r = 1 is RLOO. GSM8K and the maze testbed also run the GDPO and GRPO
baselines of their comparisons; the other three tasks train PowerRL only.

PowerRL changes only the advantage computation of an existing trainer. The four LLM experiments run on
**verl 0.9.0** (v0 trainer) without editing site-packages: `powerrl/` patches `compute_advantage` and adds the per-objective
metrics and rollout dumps. The maze testbed is a small self-contained PyTorch trainer that calls the same estimator.

| dir | what |
|---|---|
| `powerrl/` | `advantage.py` the estimator (eq. 9 / Algorithm 1 for binary rewards, eq. 11 for continuous rewards, leave-one-out baseline, per-prompt lambda), `baselines.py` (GDPO with per-prompt lambda), `verl_patch.py` (advantage dispatch, metrics, dumps), `score_centering/` (score centering of the PPO-clip update: sampler top-k log-probs from vLLM, correction in the actor loss), `main_ppo.py` / `task_runner.py` entry point |
| `scripts/` | `run_ppo.sh` the single verl launcher, `train.sh <task>` (sources `<task>/config.sh`, then `run_arm.sh`: dump directories, resume, Ray cleanup) |
| `gsm8k/` | GSM8K: `data/` (prompts, GSM8K x 5 levels, GSM8K test + MATH-500 validation), `reward/` (correct + short = at most 120 tokens), `config.sh` |
| `effort/` | reasoning effort control: `data/prompts.py` (ORBIT system prompts + the "Limited" level), `data/prepare_dapo.py` (DAPO-Math-17k x 5 levels, AIME24/25 validation), `reward/` (correctness + length = max(0, 1 - l/L)), `config.sh` |
| `pdb/` | precise code debugging: `data/` (PDB-Single splits, levels, OOD evaluation sets), `reward/` (unit tests + PDB line-level precision through PDB's evaluator), `rollout/` (thinking-budget agent loop), `config.sh` |
| `search/` | cost-aware search agent: `data/build_search_data.py` (HotpotQA + MuSiQue mixture x 5 levels, dev sets), `rollout/` (Search-R1 agent loop, prompts), `reward/` (EM + search cost = max(0, 1 - n/8)), `retrieval/` (e5-base-v2 + FAISS service over wiki-18), `config.sh` |
| `maze/` | maze navigation: `maze.py` (maze generation, noisy teacher), `model.py` (4.8M-parameter transformer, vectorized rollouts), `fast.py` (prefix-tree rollouts and scoring), `baselines.py` (GDPO, GRPO), `make_data.py`, `sft.py` + `select_init.py` (initial policy), `train_rl.py` (RL), `train.sh` |
| `env/` | `powerrl_env.sh` + `local.example.sh` (the only place with machine-specific values), `setup_verl_env.sh` + `verl_env_freeze.txt` (exact environment), `setup_{gsm8k,effort,pdb,search,maze}_assets.sh` |
| `tests/` | `test_powerrl_estimator.py` (Algorithm 1, exact-enumeration unbiasedness, r = 0 / r = 1 endpoints), `test_score_centering.py` (clip weight, drift removal, chunked correction, vLLM top-k conversion), `test_baselines.py`, `test_gsm8k_reward.py`, `test_effort_reward.py`, `test_search_agent_loop.py`, `test_maze.py` |
| `docs/` | `ESTIMATOR.md`: the estimator of the paper (eq. 9, eq. 11, Algorithm 1, leave-one-out baseline) mapped to the code |

## Settings of the verl experiments (`scripts/run_ppo.sh`)

* PowerRL advantage with exponent **r = 0.5**, leave-one-out baseline, preference-conditioned lambda = (1 - b, b) read from
  `extra_info["lam_b"]` of each prompt (Section 4.4).
* AdamW at a constant learning rate, weight decay 0.01, gradient clipping 1.0, one policy epoch, token-mean loss, no KL and no
  entropy term, sampling temperature 1.0, dynamic batching, `trainer.resume_mode=auto`.
* Every training rollout and every validation generation is dumped to `$POWERRL_WORK/powerrl/dumps/<exp>/{train,val}/`
  (replayable: generations before scoring, with uid, extra_info, per-objective rewards and the scalar advantage).

The reasoning-effort experiment (Section 5.2, `effort/config.sh`) adds two corrections for the mismatch between the vLLM sampler
and the trainer:

* **Clipping on the inference-policy ratio** (`INFERENCE_RATIO=true`): verl's rollout-correction bypass mode uses the vLLM
  log-probs of the sampled tokens as `old_log_probs`, so the PPO ratio is pi_theta / pi_inference and the clip (0.2 / 0.28)
  bounds the training/inference mismatch.
* **Score centering** (`SCORE_CENTERING=true`, [Marek and Ryabinin, 2026](https://arxiv.org/abs/2609.20807),
  `powerrl/score_centering/`): the sampler returns its 32 most likely tokens at every position (`SC_TOPK`), and the update of
  each trained token subtracts the expected weighted score under the sampler, `A * (w(y) s_y - sum_v q_v w(v) s_v)`, where
  `w` is the weight of the PPO-clip loss on the score (the ratio inside the clip band, 0 outside). The tokens outside the top
  32 are modelled by the trainer's distribution rescaled to the sampler's tail mass. Where the clip is inactive for every
  token the correction is zero. It is logged as `actor/sc_*`.

The other experiments use the plain update, `INFERENCE_RATIO=false` and `SCORE_CENTERING=false`: the ratio is taken against
the recomputed log-probs and is 1 at a single policy epoch, so no clipping is in effect. GSM8K also uses a sequence-mean loss
(`gsm8k/config.sh`). The maze testbed has no ratio clipping, KL or entropy term either.

## Quick start

```bash
git clone https://github.com/xuecheng02/PowerRL.git && cd PowerRL
cp env/local.example.sh env/local.sh && $EDITOR env/local.sh      # POWERRL_WORK (scratch root), VERL_ENV
bash env/setup_verl_env.sh                                        # conda env: verl 0.9.0, vllm 0.27.1, torch 2.13 cu130 (aarch64 notes inside)
source env/powerrl_env.sh
PYTHONPATH=. $VERL_PY tests/test_powerrl_estimator.py && PYTHONPATH=. $VERL_PY tests/test_effort_reward.py
```

### GSM8K (Table 2)
```bash
bash env/setup_gsm8k_assets.sh                    # Qwen3-0.6B-Base (plain-text prompt template), GSM8K x 5 levels, GSM8K test + MATH-500 validation
SMOKE=1 bash scripts/train.sh gsm8k
bash scripts/train.sh gsm8k                       # 600 steps on one GPU, r = 0.5
R=1 SEED=1 bash scripts/train.sh gsm8k            # another exponent (r = 1 is RLOO) and another prompt order
ESTIMATOR=gdpo bash scripts/train.sh gsm8k        # baselines: gdpo (GDPO, batch-whitened), grpo (GRPO on the weighted sum of the rewards)
```
Qwen3-0.6B-Base, 128 prompts x 16 rollouts, lr 1e-6, 600 steps, 768-token responses; rewards correct (the last
"Answer: N" matches the reference) and short (at most 120 tokens); levels lambda_short in {0.1, 0.3, 0.5, 0.7, 0.9} as
"Brevity level: b. <instruction>"; validation every 20 steps with 16 samples per prompt at temperature 1 on 500 GSM8K test
questions and the MATH-500 problems with a numeric answer; exponents r in {0, 0.25, 0.5, 0.75, 1} and the two baselines, three
prompt orders each (`SEED` unset, 1, 2) (`gsm8k/config.sh`).

### Reasoning effort control (Table 3)
```bash
bash env/setup_effort_assets.sh                   # DeepSeek-R1-Distill-Qwen-1.5B, DAPO-Math-17k x 5 levels, AIME24/25 validation
SMOKE=1 bash scripts/train.sh effort              # 2 tiny steps: environment, data, rewards and estimator end to end
bash scripts/train.sh effort                      # 1,500 steps (the paper's run used 8 GPUs on 2 nodes through a Ray cluster; GPUS sets the GPUs of this node)
```
DeepSeek-R1-Distill-Qwen-1.5B, 16K response limit, 128 prompts x 16 rollouts, lr 1e-6, 1,500 steps; rewards correctness and
length = max(0, 1 - l/16384); correctness by math-verify on the last \boxed{} answer (the option letter for multiple choice);
levels lambda_length in {0, 0.2, 0.4, 0.6, 0.8} as system prompts (`effort/config.sh`).

### Precise code debugging (Table 4)
```bash
bash env/setup_pdb_assets.sh                      # PDB evaluator repo + BigCodeBench venv, PDB datasets, LiveCodeBench tests, Qwen3.5-9B, parquet builds
SMOKE=1 bash scripts/train.sh pdb
bash scripts/train.sh pdb                         # 300 steps on one node
```
Qwen3.5-9B on PDB-Single, 32 prompts x 16 rollouts, minibatch 16 prompts, lr 2e-6, 300 steps, prompt / thinking / response
4,096 / 4,096 / 6,144 tokens; rewards pass (unit tests) and line-level edit precision; levels lambda_precision in
{0.1, 0.3, 0.5, 0.7, 0.9} as "Edit budget level: b. <instruction>" (`pdb/config.sh`).

### Cost-aware search agent (Table 5)
```bash
bash env/setup_search_assets.sh                   # faiss, Qwen3.5-4B, HotpotQA + MuSiQue parquet build
bash search/retrieval/build_wiki18_e5.sh          # wiki-18 passages + e5-base-v2 HNSW index (~150 GB, on a GPU node)
SMOKE=1 bash scripts/train.sh search
bash scripts/train.sh search                      # 150 steps on one node (the retrieval service starts on the node)
```
Qwen3.5-4B (thinking), 128 x 16, lr 1e-6, 150 steps, at most 8 searches / 11 turns, 2,048 tokens per turn, 8,192-token
trajectories; rewards EM and search cost = max(0, 1 - n/8); levels lambda_cost in {0, 0.2, 0.4, 0.6, 0.8} as
"Search budget level: b. <instruction>" (`search/config.sh`).

### Maze navigation (Tables 6 and 7)
```bash
PYTHONPATH=. $VERL_PY tests/test_maze.py          # CPU: environment, model, prefix-tree engine, estimator
bash env/setup_maze_assets.sh data_r              # 9 x 9 mazes: evaluation set, demonstrations, training mazes of 3 seeds (CPU)
bash env/setup_maze_assets.sh init_r              # initial policy by supervised fine-tuning (one GPU)
bash maze/train.sh r_study                        # 128 mazes x 32 rollouts, 10,000 steps, r = 0.5, seed 0
R=0 SEED=1 bash maze/train.sh r_study_g8          # 512 mazes x 8 rollouts, another exponent and seed
METHOD=gdpo bash maze/train.sh r_study            # baselines: gdpo, grpo (the paper's maze figures compare GDPO and RLOO, i.e. R=1)
bash env/setup_maze_assets.sh data_conflict && bash env/setup_maze_assets.sh init_conflict
Q=0.3 LAM=0.3,0.7 bash maze/train.sh conflict     # 7 x 7 mazes, 256 x 32 rollouts, 2,000 steps
```
A 4.8M-parameter decoder-only transformer reads a maze as a token grid and emits moves; rewards goal (reach G) and key (visit K
on the way). Pure on-policy updates with Adam (betas 0.9 / 0.99), gradient clipping 1.0, fresh mazes every step, no ratio
clipping, KL or entropy term; all methods of a setting share the learning rate. Study of r: 9 x 9 mazes without loops, budget = shortest route through K plus two moves,
lambda = (0.5, 0.5), lr 1e-4, exponents r in {0, 0.25, 0.5, 0.75, 1}. Conflict: 7 x 7 mazes with budget d(S, G) + 12, where no
rollout can get both rewards on a fraction q in {0.1, 0.3, 0.5, 1.0} of the mazes, lambda_goal in {0.3, 0.5, 0.7}, lr 3e-5.
Three seeds; seed k of every run sees the same maze sequence. The initial policy is a supervised fine-tune on a mixture of
go-to-goal, go-to-key-then-goal and stop-at-a-random-cell demonstrations, stopped where the goal is moderately hard and the key
is rare; `select_init.py` prints its success rates (the paper starts from (goal, key) = (0.098, 0.008) and (0.105, 0.003)).
Each run writes `log.jsonl` (per-step metrics, pass@1 on held-out mazes), `evals.npz` (per-maze outcome counts for pass@k)
and a resumable `state.pt` under `$POWERRL_WORK/maze/runs/`.

### Other entry points
```bash
DRY_RUN=1 bash scripts/train.sh <task>            # print the resolved hydra config, no GPU
VAL_ONLY=1 VAL_FILE=$POWERRL_WORK/datasets/search_hotpot_musique/test_full.parquet bash scripts/train.sh search   # validation-only pass
STEPS=100 EXP_NAME=effort_test bash scripts/train.sh effort          # any knob of <task>/config.sh can be overridden from the environment
```
Checkpoints: `$POWERRL_WORK/checkpoints/<exp>/global_step_N`, the latest `CKPT_KEEP` kept by verl's rotation. Running the
same task again continues from the latest checkpoint (`trainer.resume_mode=auto`). All scripts run inside an existing GPU
allocation; submit them with your scheduler's wrapper of choice.

## Using the estimator in another trainer

`powerrl/advantage.py` needs only PyTorch and NumPy, and `pyproject.toml` packages the `powerrl/` folder alone, so the
estimator can be installed without the rest of this repository:

```bash
pip install "git+https://github.com/xuecheng02/PowerRL.git"                     # or, inside a clone: pip install -e .
```

```python
import torch
from powerrl.advantage import compute_powerrl_advantage

rewards = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])   # [B, N]: B rollouts, N objectives, values in [0, 1]
group_ids = [0, 0, 0, 0]                                           # [B]: the rollouts of a prompt share an id; equal group sizes
mask = torch.ones(4, 16)                                           # [B, T]: response-token mask
adv, _, diag = compute_powerrl_advantage(rewards, group_ids, mask, r=0.5, objective_weights=[0.5, 0.5])
# adv [B, T]: the scalar advantage of each rollout on its response tokens; diag["scalar_advantages"] holds the [B] values
```

Use `adv` in place of the trainer's own group advantage, with a loss that averages over the rollouts of a group. The verl
integration (`powerrl/verl_patch.py`, `powerrl/main_ppo.py`) also needs verl 0.9.0, which the extra `powerrl[verl]` adds. The
experiments above do not need this install: they use the pinned environment of `env/setup_verl_env.sh`, and the launchers put
the repository on `PYTHONPATH`.

## License

Apache License 2.0 (see `LICENSE` and `NOTICE`).
