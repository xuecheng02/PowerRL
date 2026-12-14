# The PowerRL estimator in this code

This note maps the PowerRL estimator to `powerrl/advantage.py` and `powerrl/verl_patch.py`. PowerRL changes only the
advantage computation of an existing trainer: sampling, batching and optimization stay those of verl.

## Objective

For a prompt with success rates p_i on m objectives and weights lambda_i, PowerRL maximizes
sum_i lambda_i u_r(p_i) with u_r(p) = (p^r - 1)/r. r = 1 is the expected weighted reward that RLOO optimizes, r = 0 is the
log utility. The maze testbed and GSM8K sweep r in {0, 0.25, 0.5, 0.75, 1}; reasoning effort control, code debugging and the
search agent use r = 0.5 (`+powerrl.r=0.5`, `R` in the task configs).

## Binary rewards

With n_i successes among the G rollouts of a group, every success on objective i receives the weight

    w_r(n) = (G/n) prod_{l=n+1}^{G} (1 - r/l),        w_r(0) = 0

and the advantage of rollout j is A_j = sum_i lambda_i w_r(n_i) R_ij minus the leave-one-out baseline.
In the code `w_r(n, G, r)` is this weight, `beta_r(m, G, r)` = m/(G-1) w_r(m+1) is the baseline weight given m successes among
the other G - 1 rollouts, and `powerrl_weights` returns both terms for every rollout. The group estimate (1/G) sum_j A_j grad
log pi(y_j | x) is unbiased for the order-G truncation of the PowerRL gradient; verl's token-mean
loss supplies the 1/G. At r = 1 the weight is 1 and A_j is exactly RLOO; at r = 0 it is G/n.

## Continuous rewards

A reward in [0, 1] is read as a family of binary objectives, one per threshold. `powerrl_weights` sorts the rewards of each
objective within the group, R_(1) >= ... >= R_(G) with R_(G+1) = 0, gives the k-th gap R_(k) - R_(k+1) the weight w_r(k), and
lets rollout j collect every gap from its own rank downward:

    A_j = sum_i lambda_i sum_{k >= rank_i(j)} w_r(k) (R_i(k) - R_i(k+1))

minus the same leave-one-out baseline. A binary reward has a single nonzero gap at k = n_i and recovers the binary-reward advantage,
so binary and continuous rewards are mixed in one advantage (correctness + length, pass + edit precision, EM + search cost).

## The maze trainer (`maze/train_rl.py`)

The maze testbed does not use verl. It calls `powerrl_weights` directly on the binary rewards (goal, key) of the G rollouts of
every maze and minimizes -(1 / (P G)) sum_x sum_j A_j log pi(y_j | x) over the P mazes of a step, which is the same group
estimate with the 1/G written out.

## Preference-conditioned training

Each prompt carries one preference level b in `extra_info["lam_b"]` (`+powerrl.row_lambda_key=lam_b`); its G rollouts are
sampled under that level and their advantages use lambda = (1 - b, b). `+powerrl.objective_keys` names the two reward keys that
the task's reward manager returns in `reward_extra_info`, in the order (first objective, second objective).

## Score centering (`powerrl/score_centering/`, reasoning-effort experiment)

The advantages above are used unchanged. With `INFERENCE_RATIO=true` the PPO ratio of a sampled token y is taken against the
vLLM sampler, r = p(y) / q(y), and the PPO-clip loss puts the weight w(y) = r on the score s_y = grad log p(y) inside the clip
band and 0 outside it (r <= 1 + clip_high for A >= 0, 1 - clip_low <= r <= clip_c for A < 0). `SCORE_CENTERING=true` replaces
the update A w(y) s_y of every trained token by

    A * ( w(y) s_y - sum_{v in H} (q_v w(v) - alpha p_v) s_v ),      alpha = rho w(1 / rho),   rho = (1 - q(H)) / (1 - p(H)),

where H holds the sampler's `SC_TOPK` = 32 most likely tokens at that position. The sum is the expected weighted score under
the sampler, with the tokens outside H modelled by the trainer's distribution rescaled to the sampler's tail mass
([Marek and Ryabinin, 2026](https://arxiv.org/abs/2609.20807)). It removes the part of the update that a constant advantage
would produce when the clip is active. Where the clip is inactive for every token of H and for the tail, the correction is zero.

* `server.py` asks vLLM for the top-k log-probs of training rollouts (`engine_kwargs.vllm.max_logprobs` >= k) and returns them
  with the generation. `agent_loop.py` requests them for training trajectories only. The agent loops of `pdb/` and `search/`
  join the records of their generations with `TopKCollector`; the tokens they insert themselves are not trained on.
* `actor.py` adds `A * sum_{v in H} sg[q_v w(v) - alpha p_v] log p_v` per trained token to the PPO-clip loss, computed from
  the logits of the same forward pass in chunks of `SC_CHUNK` tokens, and logs `actor/sc_*` (head masses, head KL, mean
  token weight, share of clipped tokens, mean absolute correction).
* The settings are logged under `actor_rollout_ref.rollout.custom.score_centering` (`center`, `topk`, `eps`, `weight`,
  `chunk_size`). It needs `INFERENCE_RATIO=true`, the FSDP engine with `use_remove_padding`, and one policy epoch.

## Baselines (the maze testbed and GSM8K)

`maze/baselines.py` holds the two baselines of the maze trainer (`METHOD=gdpo|grpo`). On GSM8K, `ESTIMATOR=gdpo` runs
`powerrl/baselines.py`: every reward is standardized within the prompt group, the two z-scores are combined with the lambda
of the row, and the result is whitened over the batch. `ESTIMATOR=grpo` hands the weighted reward of the reward manager to
verl's own GRPO.

## Tests

`tests/test_powerrl_estimator.py` checks the estimator against the closed form for binary rewards, the r = 0 and r = 1 endpoints, exact
unbiasedness for the order-G truncated objective by enumerating every group of a small softmax policy, and per-row lambda.
`tests/test_score_centering.py` checks that the clip weight is the gradient weight of verl's PPO-clip loss, that the centered
update has zero expectation under a constant advantage while the clipped update does not, the chunked correction against
plain autograd, and the conversion of vLLM log-probs. `tests/test_maze.py` checks the advantage of the maze trainer against the binary-reward estimator with the leave-one-out
baseline, and r = 1 against RLOO.
