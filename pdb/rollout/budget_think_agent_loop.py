"""Single-turn agent loop with a hard thinking budget (defaults: 4,096 thinking tokens, 6,144 response tokens).
Stage 1: generate up to THINK_BUDGET tokens, stopping at </think>. If thinking did not close, append the forced closing
tokens "</think>\n\n" (response_mask = 0, i.e. not trained on). Stage 2: continue from prompt + stage1 (+ forced tokens) for the
remaining response budget. Registered as "budget_think" via an agent-loop config yaml.
"""
from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from powerrl.score_centering import BATCH_KEY, TopKCollector

THINK_BUDGET = int(os.environ.get("POWERRL_THINK_BUDGET", "4096"))
THINK_END = int(os.environ.get("POWERRL_THINK_END_ID", "248069"))           # Qwen3.5 </think>
CLOSE_IDS = [int(x) for x in os.environ.get("POWERRL_THINK_CLOSE_IDS", "248069,271").split(",")]  # "</think>\n\n"


@register("budget_think")
class BudgetThinkAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])
        prompt_ids = await self.apply_chat_template(messages)
        budget = min(THINK_BUDGET, self.response_length - 16)
        sp1 = dict(sampling_params); sp1["max_tokens"] = budget
        sp1["stop_token_ids"] = list(set(sp1.get("stop_token_ids") or []) | {THINK_END})
        o1 = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=prompt_ids, sampling_params=sp1)
        ids1 = list(o1.token_ids); lp1 = list(o1.log_probs) if o1.log_probs else None
        closed = THINK_END in ids1
        if closed:
            cut = ids1.index(THINK_END) + 1; ids1 = ids1[:cut]; lp1 = lp1[:cut] if lp1 else None
            forced = [CLOSE_IDS[1]] if len(CLOSE_IDS) > 1 else []        # "\n\n" after a natural </think>
        else:
            forced = list(CLOSE_IDS)                                     # force "</think>\n\n"
        topk = TopKCollector()                                           # sampler top-k log-probs (score centering), if returned
        topk.add(o1, len(ids1)); topk.skip(len(forced))
        remaining = self.response_length - len(ids1) - len(forced)
        ids2, lp2 = [], []
        if remaining > 0:
            sp2 = dict(sampling_params); sp2["max_tokens"] = remaining
            o2 = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=prompt_ids + ids1 + forced, sampling_params=sp2)
            ids2 = list(o2.token_ids); lp2 = list(o2.log_probs) if o2.log_probs else []
            topk.add(o2, len(ids2))
        resp = (ids1 + forced + ids2)[: self.response_length]
        mask = ([1] * len(ids1) + [0] * len(forced) + [1] * len(ids2))[: self.response_length]
        logp = None
        if lp1 is not None:
            logp = (lp1 + [0.0] * len(forced) + (lp2 or [0.0] * len(ids2)))[: self.response_length]
        out = AgentLoopOutput(prompt_ids=prompt_ids, response_ids=resp, response_mask=mask, response_logprobs=logp,
                              multi_modal_data={}, num_turns=2, metrics={}, extra_fields={})
        out.extra_fields.update({"turn_scores": [], "tool_rewards": [], "think_closed": int(closed), "think_tokens": len(ids1)})
        record = topk.result(self.response_length)
        if record is not None:
            out.extra_fields[BATCH_KEY] = record
        return out
