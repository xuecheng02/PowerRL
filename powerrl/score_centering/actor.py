"""Actor worker of verl 0.9 (engine path, FSDP backend) that adds the score-centering correction to the policy loss.

verl computes the log-probs of a micro batch in ``FSDPEngineWithLMHead.prepare_model_outputs`` and the policy loss in
``verl.workers.utils.losses.ppo_loss``. Three hooks, installed in the worker process by ScActorRolloutRefWorker:

  prepare_model_outputs   marks a training micro batch that carries the sampler's top-k records (BATCH_KEY)
  logprobs_from_logits    while marked: computes the per-token term A * correction from the same logits (build_term), and
                          turns the in-place backward of the cross entropy off, because the correction reads the logits again
                          in its own backward pass
  get_policy_loss_fn      adds agg_loss(term, response_mask) to the PPO-clip loss and the actor/sc_* metrics

The response slot of every packed position comes from verl's own ``no_padding_2_padding`` applied to a position index, so
the term has exactly the layout of the log-probs in the policy loss.
"""
from __future__ import annotations

import logging

import torch
from verl.workers import engine_workers as _ew

from . import BATCH_KEY, ScoreCenteringConfig, build_term

logger = logging.getLogger(__name__)
_STATE: dict = {"installed": False, "active": False, "micro_batch": None, "output_args": None, "result": None, "pending": None}


def _non_tensor_list(td, key):
    """Per-sample non-tensor entry of a TensorDict as a list (verl stores it as a NonTensorStack)."""
    if key not in td.keys():
        return None
    value = td.get(key)
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    elif hasattr(value, "data") and not isinstance(value, (list, tuple)):
        value = value.data
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _term(cfg: ScoreCenteringConfig, logits, labels, log_probs):
    from verl.workers.utils.padding import no_padding_2_padding
    mb, output_args = _STATE["micro_batch"], _STATE["output_args"]
    if logits.dim() == 3 and logits.shape[0] == 1:
        logits = logits[0]
    labels, log_probs = labels.reshape(-1), log_probs.reshape(-1)
    n = logits.shape[0] - int(output_args.get("pad_size", 0) or 0)
    offsets = mb["input_ids"].offsets()
    if int(offsets[-1]) != n:
        raise RuntimeError(f"score centering: {n} packed positions in the logits, {int(offsets[-1])} in the micro batch")
    index = torch.arange(1, n + 1, device=logits.device, dtype=torch.float32)           # 1-based: 0 is verl's padding value
    pos = no_padding_2_padding(torch.nested.nested_tensor_from_jagged(index, offsets), mb).round().long() - 1
    sel = mb.select("response_mask", "old_log_probs", "advantages").to_padded_tensor()  # as ppo_loss does
    if pos.shape != sel["response_mask"].shape:
        raise RuntimeError(f"score centering: position map {tuple(pos.shape)} vs response mask {tuple(sel['response_mask'].shape)}")
    return build_term(logits, log_probs, labels, pos, sel["response_mask"], sel["advantages"], sel["old_log_probs"],
                      _non_tensor_list(mb, BATCH_KEY), cfg)


def install() -> None:
    """Install the three hooks in this process (once). No-op unless score centering is on."""
    if _STATE["installed"]:
        return
    cfg = ScoreCenteringConfig.from_env()
    if not cfg.center:
        return
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.workers.engine.fsdp import transformer_impl as ti
    from verl.workers.utils import losses

    orig_prepare = ti.FSDPEngineWithLMHead.prepare_model_outputs

    def prepare_model_outputs(self, *args, **kwargs):
        micro_batch = kwargs.get("micro_batch", args[2] if len(args) > 2 else None)
        output_args = kwargs.get("output_args", args[1] if len(args) > 1 else None)
        training = torch.is_grad_enabled() and micro_batch is not None and "advantages" in micro_batch.keys()
        if not training:
            return orig_prepare(self, *args, **kwargs)
        if BATCH_KEY not in micro_batch.keys():
            raise RuntimeError(f"score centering: the training batch has no {BATCH_KEY!r} entry (the sampler's top-k log-probs). "
                               "They come from powerrl.score_centering.server / agent_loop through the single-turn agent loop.")
        if getattr(self, "use_ulysses_sp", False):
            raise RuntimeError("score centering does not support ulysses sequence parallelism")
        _STATE.update(active=True, micro_batch=micro_batch, output_args=output_args, result=None)
        try:
            out = orig_prepare(self, *args, **kwargs)
        finally:
            _STATE.update(active=False, micro_batch=None, output_args=None)
        if _STATE["result"] is None:
            raise RuntimeError("score centering: the log-probs of this micro batch were not computed by logprobs_from_logits "
                               "(fused kernels are not supported)")
        _STATE["pending"], _STATE["result"] = _STATE["result"], None
        return out
    ti.FSDPEngineWithLMHead.prepare_model_outputs = prepare_model_outputs

    orig_logprobs = ti.logprobs_from_logits

    def logprobs_from_logits(*args, **kwargs):
        if not _STATE["active"]:
            return orig_logprobs(*args, **kwargs)
        logits = kwargs.get("logits", args[0] if args else None)
        labels = kwargs.get("labels", args[1] if len(args) > 1 else None)
        args = args[:2]; kwargs["inplace_backward"] = False
        log_probs = orig_logprobs(*args, **kwargs)
        if logits.requires_grad:
            _STATE["result"] = _term(cfg, logits, labels, log_probs.detach())
        return log_probs
    ti.logprobs_from_logits = logprobs_from_logits

    orig_get = losses.get_policy_loss_fn

    def get_policy_loss_fn(name):
        fn = orig_get(name)

        def policy_loss(*args, **kwargs):
            pg_loss, pg_metrics = fn(*args, **kwargs)
            pending, _STATE["pending"] = _STATE["pending"], None
            if pending is None:
                return pg_loss, pg_metrics
            term, metrics = pending
            mask, config = kwargs["response_mask"], kwargs["config"]
            if term.shape != mask.shape:
                raise RuntimeError(f"score centering: term {tuple(term.shape)} vs response mask {tuple(mask.shape)}")
            extra = agg_loss(loss_mat=term, loss_mask=mask, loss_agg_mode=kwargs.get("loss_agg_mode", config.loss_agg_mode),
                             **config.global_batch_info)
            pg_metrics = dict(pg_metrics); pg_metrics.update(metrics)
            return pg_loss + extra.to(pg_loss.dtype), pg_metrics
        return policy_loss
    losses.get_policy_loss_fn = get_policy_loss_fn

    _STATE["installed"] = True
    logger.warning("[powerrl] score centering hooks installed in the actor worker: %s", cfg)


class ScActorRolloutRefWorker(_ew.ActorRolloutRefWorker):
    def __init__(self, *args, **kwargs):
        install()
        super().__init__(*args, **kwargs)
