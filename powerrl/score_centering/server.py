"""vLLM server of verl 0.9 that also returns the sampler's top-k log-probs.

verl's ``vLLMHttpServer.generate`` asks vLLM for the log-prob of the sampled token only. When the request carries
``sampling_params[SC_PARAM] = k`` (set by agent_loop.ScAgentLoopWorker for training rollouts), this subclass asks for the k
most likely tokens of every step instead and returns them in ``TokenOutput.extra_fields[BATCH_KEY]`` as a SamplerTopK.
The engine needs ``max_logprobs >= k`` (rollout.engine_kwargs.vllm.max_logprobs). powerrl.verl_patch.apply_patches puts
this class in place of verl's before the trainer creates the rollout servers.
"""
from __future__ import annotations

import contextvars

from verl.workers.rollout.vllm_rollout import vllm_async_server as _srv

from . import BATCH_KEY, SC_PARAM, topk_from_vllm_logprobs

_REQUEST: contextvars.ContextVar = contextvars.ContextVar("powerrl_sc_request", default=None)


def _set_logprobs(params, k: int) -> None:
    try:
        params.logprobs = k
    except (AttributeError, TypeError):                 # a frozen SamplingParams
        import msgspec
        msgspec.structs.force_setattr(params, "logprobs", k)


def _wrap_engine(server) -> None:
    """Wrap ``engine.generate`` once: set ``logprobs=k`` on the request of the current task and keep its last output."""
    engine = server.engine
    if getattr(engine, "_powerrl_sc_wrapped", False):
        return
    orig = engine.generate

    def generate(*args, **kwargs):
        state = _REQUEST.get()
        if state is None:
            return orig(*args, **kwargs)
        params = kwargs.get("sampling_params")
        if params is None or getattr(params, "logprobs", None) is None:
            raise RuntimeError("score centering: the request has no log-probs enabled (rollout.calculate_log_probs=True)")
        _set_logprobs(params, state["k"])
        stream = orig(*args, **kwargs)

        async def tee():
            async for output in stream:
                state["final"] = output
                yield output
        return tee()

    engine.generate = generate
    engine._powerrl_sc_wrapped = True


class ScVLLMHttpServer(_srv.vLLMHttpServer):
    async def generate(self, *args, **kwargs):
        params = kwargs.get("sampling_params", args[1] if len(args) > 1 else None)
        k = params.pop(SC_PARAM, None) if isinstance(params, dict) else None
        if not k:
            return await super().generate(*args, **kwargs)
        _wrap_engine(self)
        state = {"k": int(k), "final": None}
        token = _REQUEST.set(state)
        try:
            out = await super().generate(*args, **kwargs)
        finally:
            _REQUEST.reset(token)
        final = state["final"]
        if out.token_ids and final is not None and final.outputs and final.outputs[0].logprobs is not None:
            record = topk_from_vllm_logprobs(final.outputs[0].logprobs, state["k"])
            if record.length != len(out.token_ids):
                raise RuntimeError(f"score centering: {record.length} top-k records for {len(out.token_ids)} generated tokens")
            out.extra_fields[BATCH_KEY] = record
        return out
