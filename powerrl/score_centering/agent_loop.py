"""Agent-loop worker of verl 0.9 that requests the sampler's top-k log-probs for training rollouts.

Adds ``sampling_params[SC_PARAM] = topk`` to every training trajectory (not to validation). server.ScVLLMHttpServer answers
with a SamplerTopK in ``TokenOutput.extra_fields``; verl's single-turn agent loop copies those extra fields into
``AgentLoopOutput.extra_fields``, which reach the training batch as the non-tensor key BATCH_KEY. The agent loops of pdb/
and search/ make several generations per response and join their records with TopKCollector.
"""
from __future__ import annotations

import importlib

from . import SC_PARAM, ScoreCenteringConfig

_al = importlib.import_module("verl.experimental.agent_loop.agent_loop")


def _is_validation(trajectory) -> bool:
    if isinstance(trajectory, dict):
        return bool(trajectory.get("validate", False))
    return bool(getattr(trajectory, "validate", False))


class ScAgentLoopWorker(_al.AgentLoopWorker):
    async def _run_agent_loop(self, sampling_params, *args, **kwargs):
        cfg = ScoreCenteringConfig.from_env()
        trajectory = args[0] if args else kwargs.get("trajectory")
        if cfg.center and not _is_validation(trajectory) and sampling_params.get("logprobs"):
            sampling_params = {**sampling_params, SC_PARAM: cfg.topk}
        return await super()._run_agent_loop(sampling_params, *args, **kwargs)
