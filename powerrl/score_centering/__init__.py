"""Score centering (Marek and Ryabinin, arXiv 2609.20807) for the PPO-clip update of scripts/run_ppo.sh.

The sampler (vLLM) and the trainer disagree slightly on every next-token distribution. With q the sampler's distribution at
a prefix, p the trainer's and s_v = grad log p_v, the update  A * w(y) * s_y  of a sampled token y has the expectation
E_q[A] * E_q[w s] + Cov_q(A, w s), and the first term (the drift) is not zero when q != p. Score centering subtracts the
expected weighted score under the sampler from the score of every trained token,

    A * ( w(y) s_y  -  sum_v q_v w(v) s_v ),          w(v) = f(p_v / q_v),

where f is the weight that the policy loss puts on the score. Here f is the weight of the PPO-clip loss on the ratio against
the sampler (verl's rollout-correction bypass mode): f(r) = r inside the clip band and 0 outside it, the band being
r <= 1 + clip_high for a non-negative advantage and 1 - clip_low <= r <= clip_c for a negative one.

The sampler's distribution is known on its k most likely tokens H (the vLLM top-k log-probs, k = 32). The rest of the
vocabulary is modelled as the trainer's distribution rescaled to the sampler's tail mass, rho = (1 - q(H)) / (1 - p(H)),
which gives the correction as a sum over H alone,

    sum_{v in H} (q_v w(v) - alpha p_v) s_v,          alpha = rho f(1 / rho).

As a loss, each trained token adds  A * sum_{v in H} sg[q_v w(v) - alpha p_v] * log p_v  to the PPO-clip loss.

This module holds the torch part (no verl import). The verl 0.9 integration is in server.py (vLLM top-k log-probs),
agent_loop.py (requests them for training rollouts) and actor.py (adds the correction to the policy loss). An agent
loop that builds a response from several generations passes the records on with TopKCollector.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

ENV = "POWERRL_SCORE_CENTERING"      # JSON of ScoreCenteringConfig, exported to every Ray worker by powerrl.main_ppo
SC_PARAM = "powerrl_sc_topk"         # sampling_params key: number of sampler top-k log-probs to return with a generation
BATCH_KEY = "sc_topk"                # non-tensor batch key: one SamplerTopK per response
WEIGHTS = ("ppo_clip",)


@dataclass
class ScoreCenteringConfig:
    """``actor_rollout_ref.rollout.custom.score_centering`` of the hydra config, plus the clip band of the actor."""
    center: bool = False
    topk: int = 32
    eps: float = 1e-6
    weight: str = "ppo_clip"
    chunk_size: int = 2048           # trained tokens per chunk of the float32 [chunk, vocab] log-softmax
    clip_low: float = 0.2
    clip_high: float = 0.2
    clip_c: float = 3.0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_env(cls) -> "ScoreCenteringConfig":
        raw = os.environ.get(ENV, "")
        return cls(**json.loads(raw)) if raw else cls()

    @classmethod
    def from_trainer_config(cls, config) -> "ScoreCenteringConfig":
        """Read and validate the block. ``config`` is the full hydra config of powerrl.main_ppo."""
        rollout, actor = config.actor_rollout_ref.rollout, config.actor_rollout_ref.actor
        custom = rollout.get("custom", None) or {}
        block = dict(custom.get("score_centering", None) or {})
        unknown = set(block) - {"center", "topk", "eps", "weight", "chunk_size"}
        if unknown:
            raise ValueError(f"rollout.custom.score_centering: unknown keys {sorted(unknown)}")
        clip = actor.get("clip_ratio", 0.2)
        low, high = actor.get("clip_ratio_low", None), actor.get("clip_ratio_high", None)
        sc = cls(center=bool(block.get("center", False)), topk=int(block.get("topk", 32)), eps=float(block.get("eps", 1e-6)),
                 weight=str(block.get("weight", "ppo_clip")), chunk_size=int(block.get("chunk_size", 2048)),
                 clip_low=float(clip if low is None else low), clip_high=float(clip if high is None else high),
                 clip_c=float(actor.get("clip_ratio_c", 3.0)))
        if not sc.center:
            return sc
        rc = config.algorithm.get("rollout_correction", None) or {}
        problems = []
        if sc.weight not in WEIGHTS:
            problems.append(f"weight must be one of {WEIGHTS}, got {sc.weight!r}")
        if sc.topk < 1 or sc.chunk_size < 1 or sc.eps <= 0:
            problems.append("topk and chunk_size must be positive integers and eps > 0")
        if str(rollout.get("name", "vllm")) != "vllm":
            problems.append("the sampler's top-k log-probs are read from vLLM (rollout.name=vllm)")
        if not bool(rollout.get("calculate_log_probs", False)):
            problems.append("rollout.calculate_log_probs must be True")
        if not bool(rc.get("bypass_mode", False)) or str(rc.get("loss_type", "ppo_clip")) != "ppo_clip":
            problems.append("weight=ppo_clip is the weight of the PPO-clip loss on the ratio against the sampler: set "
                            "algorithm.rollout_correction.bypass_mode=True and loss_type=ppo_clip (INFERENCE_RATIO=true)")
        if rc.get("rollout_is", None) is not None or rc.get("rollout_rs", None) is not None:
            problems.append("algorithm.rollout_correction.rollout_is / rollout_rs must be unset")
        max_lp = ((rollout.get("engine_kwargs", None) or {}).get("vllm", None) or {}).get("max_logprobs", None)
        if max_lp is None or int(max_lp) < sc.topk:
            problems.append(f"rollout.engine_kwargs.vllm.max_logprobs must be at least topk={sc.topk} (got {max_lp})")
        if int(actor.get("ulysses_sequence_parallel_size", 1) or 1) != 1:
            problems.append("actor.ulysses_sequence_parallel_size must be 1")
        if bool(actor.get("use_fused_kernels", False)) or not bool(config.actor_rollout_ref.model.get("use_remove_padding", True)):
            problems.append("needs model.use_remove_padding=True and use_fused_kernels=False")
        if int(actor.get("ppo_epochs", 1)) != 1:
            problems.append("actor.ppo_epochs must be 1")
        if problems:
            raise ValueError("score centering: " + "; ".join(problems))
        return sc


class SamplerTopK:
    """The sampler's k most likely tokens at every position of one response: ids int32 [L, k], logprobs float32 [L, k],
    sorted by decreasing log-prob. A slot without a token has logprob -inf."""
    __slots__ = ("ids", "logprobs")

    def __init__(self, ids: np.ndarray, logprobs: np.ndarray):
        self.ids, self.logprobs = ids, logprobs

    @property
    def length(self) -> int:
        return int(self.ids.shape[0])

    def __repr__(self) -> str:
        return f"SamplerTopK(length={self.length}, k={int(self.ids.shape[1])})"


class TopKCollector:
    """Builds the SamplerTopK of a response that an agent loop assembles from several generations and inserted tokens.

    Call ``add(output, n)`` for a generation of which the first n tokens are kept and ``skip(n)`` for n tokens that the
    loop inserts itself (environment text, forced tokens; response_mask = 0). ``result(max_len)`` returns the record aligned
    with the response, or None when the generations carried no top-k log-probs (validation, score centering off)."""

    def __init__(self):
        self._parts: list = []          # (ids, logprobs) of a generation, or an int = number of inserted tokens
        self._k = None
        self._missing = 0

    def add(self, output, n: int) -> None:
        if n <= 0:
            return
        rec = (getattr(output, "extra_fields", None) or {}).get(BATCH_KEY)
        if rec is None:
            self._missing += 1
            self._parts.append(int(n))
            return
        if rec.length < n:
            raise RuntimeError(f"score centering: {rec.length} top-k records for {n} kept tokens of a generation")
        self._k = int(rec.ids.shape[1])
        self._parts.append((rec.ids[:n], rec.logprobs[:n]))

    def skip(self, n: int) -> None:
        if n > 0:
            self._parts.append(int(n))

    def result(self, max_len=None):
        if self._k is None:
            return None
        if self._missing:
            raise RuntimeError(f"score centering: {self._missing} generation(s) of a response came without top-k log-probs")
        ids = [p[0] if isinstance(p, tuple) else np.zeros((p, self._k), dtype=np.int32) for p in self._parts]
        lps = [p[1] if isinstance(p, tuple) else np.full((p, self._k), -np.inf, dtype=np.float32) for p in self._parts]
        return SamplerTopK(np.concatenate(ids)[:max_len], np.concatenate(lps)[:max_len])


def topk_from_vllm_logprobs(sample_logprobs, k: int) -> SamplerTopK:
    """vLLM ``CompletionOutput.logprobs`` (one mapping token id -> Logprob per generated token, or vLLM's flat container)
    -> SamplerTopK. With ``logprobs=k`` vLLM returns the k most likely tokens and, when it is not among them, the sampled
    token as well. Only the k most likely are kept."""
    L = len(sample_logprobs)
    if all(hasattr(sample_logprobs, a) for a in ("start_indices", "end_indices", "token_ids", "logprobs")):
        start = np.asarray(sample_logprobs.start_indices, dtype=np.int64)
        counts = np.asarray(sample_logprobs.end_indices, dtype=np.int64) - start
        tok = np.asarray(sample_logprobs.token_ids, dtype=np.int64)
        val = np.asarray(sample_logprobs.logprobs, dtype=np.float32)
        if L and (start[0] != 0 or np.any(start[1:] != start[:-1] + counts[:-1])):     # not contiguous: gather
            sel = np.concatenate([np.arange(s, s + c) for s, c in zip(start, counts)])
            tok, val = tok[sel], val[sel]
    else:
        counts = np.fromiter((len(d) for d in sample_logprobs), dtype=np.int64, count=L)
        total = int(counts.sum())
        tok = np.fromiter((t for d in sample_logprobs for t in d), dtype=np.int64, count=total)
        val = np.fromiter((lp.logprob for d in sample_logprobs for lp in d.values()), dtype=np.float32, count=total)
    ids = np.zeros((L, k), dtype=np.int32); lps = np.full((L, k), -np.inf, dtype=np.float32)
    if L == 0 or counts.max(initial=0) == 0:
        return SamplerTopK(ids, lps)
    width = int(counts.max())
    row = np.repeat(np.arange(L), counts)
    col = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    pt = np.full((L, width), -1, dtype=np.int64); pv = np.full((L, width), -np.inf, dtype=np.float32)
    pt[row, col] = tok; pv[row, col] = val
    by_id = np.argsort(pt, axis=1, kind="stable")                                       # a repeated token id counts once
    st = np.take_along_axis(pt, by_id, 1); sv = np.take_along_axis(pv, by_id, 1)
    dup = np.zeros_like(st, dtype=bool); dup[:, 1:] = (st[:, 1:] == st[:, :-1]) & (st[:, 1:] >= 0)
    sv[dup] = -np.inf
    order = np.argsort(-sv, axis=1, kind="stable")[:, :k]
    w = order.shape[1]
    top_v = np.take_along_axis(sv, order, 1); top_t = np.take_along_axis(st, order, 1)
    lps[:, :w] = top_v
    ids[:, :w] = np.where(np.isfinite(top_v), top_t, 0)
    return SamplerTopK(ids, lps)


def ppo_clip_weight(ratio: torch.Tensor, positive: torch.Tensor, clip_low: float, clip_high: float, clip_c: float):
    """Weight of verl's PPO-clip loss (compute_policy_loss_vanilla) on the score of a token with ratio p / q: the loss
    -A * ratio has the gradient -A * ratio * grad log p where the clip is inactive and 0 where it is active. The clip is
    inactive for ratio <= 1 + clip_high when A >= 0 and for 1 - clip_low <= ratio <= clip_c when A < 0. Returns
    (weight, in_band); ``positive`` broadcasts against ``ratio``."""
    in_band = torch.where(positive, ratio <= 1.0 + clip_high, (ratio >= 1.0 - clip_low) & (ratio <= clip_c))
    return ratio * in_band.to(ratio.dtype), in_band


def centering_coefficients(head_logp: torch.Tensor, head_logq: torch.Tensor, adv: torch.Tensor, cfg: ScoreCenteringConfig):
    """Coefficients c_v = q_v w(v) - alpha p_v of the correction sum_{v in H} c_v log p_v, for M trained tokens.

    head_logp [M, k]: trainer log-probs of the sampler's top-k tokens.   head_logq [M, k]: their sampler log-probs (-inf =
    empty slot).   adv [M]: advantage of the token (its sign selects the clip band).
    Returns (coef [M, k], stats) where stats holds per-token p_head_mass, q_head_mass and kl_head, each [M]."""
    valid = torch.isfinite(head_logq)
    zero = torch.zeros((), dtype=head_logp.dtype, device=head_logp.device)
    logq = torch.where(valid, head_logq.to(head_logp.dtype), zero)
    logp = torch.where(valid, head_logp, zero)
    p = torch.where(valid, logp.exp(), zero); q = torch.where(valid, logq.exp(), zero)
    p_mass, q_mass = p.sum(-1), q.sum(-1)
    p_tail = (1.0 - p_mass).clamp(min=cfg.eps); q_tail = (1.0 - q_mass).clamp(min=cfg.eps)
    rho = q_tail / p_tail
    positive = (adv >= 0)[:, None]
    ratio = torch.exp(torch.clamp(logp - logq, min=-20.0, max=20.0))                   # verl clamps the log-ratio the same way
    w_head, _ = ppo_clip_weight(ratio, positive, cfg.clip_low, cfg.clip_high, cfg.clip_c)
    w_tail, _ = ppo_clip_weight((1.0 / rho)[:, None], positive, cfg.clip_low, cfg.clip_high, cfg.clip_c)
    alpha = rho[:, None] * w_tail                                                       # alpha = rho f(1 / rho), [M, 1]
    coef = torch.where(valid, q * w_head - alpha * p, zero)
    kl_head = (q * (logq - logp)).sum(-1) + q_tail * torch.log(rho.clamp(min=1e-9))
    return coef, {"p_head_mass": p_mass, "q_head_mass": q_mass, "kl_head": kl_head}


def _f32(x: torch.Tensor) -> torch.Tensor:
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


class _HeadCorrection(torch.autograd.Function):
    """correction[m] = sum_i coef[m, i] * log_softmax(logits[rows[m]])[ids[m, i]] with coef held constant.

    Forward and backward both walk the trained tokens in chunks, so the float32 [chunk, vocab] intermediates are never kept:
    the backward pass recomputes the softmax of each chunk and writes its rows into one gradient of the shape of ``logits``."""

    @staticmethod
    def forward(ctx, logits, rows, ids, head_logq, adv, cfg, stats):
        M, k = ids.shape
        dtype = _f32(logits[:0]).dtype
        out = torch.zeros(M, dtype=dtype, device=logits.device)
        coef = torch.zeros(M, k, dtype=dtype, device=logits.device)
        acc = {"p_head_mass": 0.0, "q_head_mass": 0.0, "kl_head": 0.0}
        for s in range(0, M, cfg.chunk_size):
            sl = slice(s, s + cfg.chunk_size)
            lg = _f32(logits[rows[sl]])
            head_logp = lg.gather(1, ids[sl]) - torch.logsumexp(lg, dim=1, keepdim=True)
            cf, st = centering_coefficients(head_logp, head_logq[sl], adv[sl].to(dtype), cfg)
            coef[sl] = cf
            out[sl] = (cf * torch.where(cf != 0, head_logp, torch.zeros_like(head_logp))).sum(1)
            for key in acc:
                acc[key] += float(st[key].sum())
        stats.update({key: v / max(M, 1) for key, v in acc.items()})
        ctx.save_for_backward(logits, rows, ids)
        ctx.coef, ctx.chunk = coef, cfg.chunk_size
        return out

    @staticmethod
    def backward(ctx, grad_out):
        logits, rows, ids = ctx.saved_tensors
        coef = ctx.coef
        grad = torch.zeros_like(logits)
        for s in range(0, rows.shape[0], ctx.chunk):
            sl = slice(s, s + ctx.chunk)
            g = grad_out[sl].to(coef.dtype)[:, None]
            chunk = torch.softmax(_f32(logits[rows[sl]]), dim=1) * (-(coef[sl].sum(1, keepdim=True)) * g)
            chunk.scatter_add_(1, ids[sl], coef[sl] * g)
            grad[rows[sl]] = chunk.to(grad.dtype)
        return grad, None, None, None, None, None, None


def head_correction(logits: torch.Tensor, rows: torch.Tensor, ids: torch.Tensor, head_logq: torch.Tensor, adv: torch.Tensor,
                    cfg: ScoreCenteringConfig) -> tuple[torch.Tensor, dict[str, float]]:
    """Correction sum_{v in H} sg[c_v] log p_v of M trained tokens.

    logits [N, V]: trainer logits of the micro batch (temperature already applied), one row per packed position.
    rows [M]: for each trained token, the row of ``logits`` that predicts it (rows are distinct).
    ids / head_logq [M, k]: the sampler's top-k tokens at that position and their log-probs.   adv [M]: advantages.
    Returns (correction [M], differentiable with respect to ``logits``; stats with the token means of p_head_mass,
    q_head_mass and kl_head)."""
    stats: dict[str, float] = {}
    out = _HeadCorrection.apply(logits, rows, ids, head_logq, adv, cfg, stats)
    return out, stats


def build_term(logits: torch.Tensor, token_logp: torch.Tensor, labels: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor,
               advantages: torch.Tensor, sampler_logp: torch.Tensor, payload: list[Any], cfg: ScoreCenteringConfig,
               check_alignment: bool = True) -> tuple[torch.Tensor, dict[str, float]]:
    """Per-token loss term A * correction of one micro batch, in the padded response layout of the policy loss.

    logits [N, V], token_logp [N] (trainer log-prob of the next token at every packed position), labels [N] (that token).
    pos [B, T]: packed position that predicts response slot (b, t), negative for padding.   mask [B, T]: trained slots.
    advantages / sampler_logp [B, T]: advantage and sampler log-prob of the sampled token (the old_log_probs of the loss).
    payload: one SamplerTopK per row of the micro batch.
    Returns (term [B, T] float, metrics). The policy loss adds agg_loss(term, mask) to the PPO-clip loss."""
    mask = mask.to(torch.bool) & (pos >= 0)
    term = torch.zeros(mask.shape, dtype=_f32(logits[:0]).dtype, device=logits.device)
    M = int(mask.sum())
    if M == 0:
        return term, {}
    b_idx, t_idx = mask.nonzero(as_tuple=True)                                          # row-major, the order of x[mask]
    rows = pos[mask].long()
    adv = advantages[mask].to(term.dtype)
    logq_y = sampler_logp[mask].to(term.dtype)
    logp_y = _f32(token_logp.detach())[rows].to(term.dtype)
    if payload is None or len(payload) != mask.shape[0]:
        raise RuntimeError(f"score centering: expected one sampler top-k record per response, got {None if payload is None else len(payload)} for {mask.shape[0]}")
    counts = mask.sum(1).tolist(); t_cpu = t_idx.cpu().numpy()
    ids_np, lq_np, o = [], [], 0
    for b, n in enumerate(counts):
        if n == 0:
            continue
        tb = t_cpu[o:o + n]; o += n
        rec = payload[b]
        if not isinstance(rec, SamplerTopK):
            raise RuntimeError("score centering: a response has no sampler top-k log-probs. The agent loop must pass "
                               f"TokenOutput.extra_fields[{BATCH_KEY!r}] on to AgentLoopOutput.extra_fields, see TopKCollector "
                               f"(got {type(rec).__name__})")
        if rec.length <= int(tb[-1]):
            raise RuntimeError(f"score centering: sampler top-k covers {rec.length} tokens, the response trains token {int(tb[-1])}")
        ids_np.append(rec.ids[tb]); lq_np.append(rec.logprobs[tb])
    ids = torch.from_numpy(np.concatenate(ids_np)).to(device=logits.device, dtype=torch.long)
    head_logq = torch.from_numpy(np.concatenate(lq_np)).to(device=logits.device, dtype=term.dtype)
    hit = (ids == labels[rows][:, None]) & torch.isfinite(head_logq)
    if check_alignment and bool(hit.any()):                                             # sampled token inside the top-k: same log-prob
        gap = (head_logq - logq_y[:, None]).abs()[hit].max()
        if float(gap) > 1e-3:
            raise RuntimeError(f"score centering: the sampler top-k log-probs do not match the rollout log-probs (max gap {float(gap):.4f}); "
                               "the top-k records are misaligned with the responses")
    corr, stats = head_correction(logits, rows, ids, head_logq, adv, cfg)
    term = term.index_put((b_idx, t_idx), adv * corr)
    ratio = torch.exp(torch.clamp(logp_y - logq_y, min=-20.0, max=20.0))
    weight, in_band = ppo_clip_weight(ratio, adv >= 0, cfg.clip_low, cfg.clip_high, cfg.clip_c)
    metrics = {"actor/sc_correction_abs": float(corr.detach().abs().mean()),
               "actor/sc_kl_head": stats["kl_head"],
               "actor/sc_kl_sampler_trainer": float((logq_y - logp_y).mean()),
               "actor/sc_p_head_mass": stats["p_head_mass"],
               "actor/sc_q_head_mass": stats["q_head_mass"],
               "actor/sc_token_weight": float(weight.mean()),
               "actor/sc_token_weight_changed": float((~in_band).float().mean()),
               "actor/sc_sampled_in_head": float(hit.any(1).float().mean())}
    return term, metrics
