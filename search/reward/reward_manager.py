"""Reward manager of the search-agent experiment (paper Section 5.4). Objectives (reward_extra_info keys):
  em_reward    exact match of <answer> vs the gold aliases (0/1)
  cost_reward  max(0, 1 - n_search / 8) for a trajectory that answers, 0 otherwise (reward/qa_objectives.py)
Logs: f1, cover_em, has_answer, n_search, over_hop, hop, lam_b, hit_length, search_limited, retrieval_failed, response_length,
policy_tokens (generated tokens only; retrieved text is masked out), pred. ground_truth = JSON {"answers": [...], "hop": h}.
n_search comes from the agent loop (extra field) and falls back to counting <search> tags in the decoded response.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_objectives import BUDGET_C, score_trajectory  # noqa: E402

OBJECTIVE_KEYS = ["em_reward", "cost_reward"]


class SearchRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        block: dict[str, Any] = dict(config.get("powerrl", None) or {})
        self.objective_keys = list(block.get("objective_keys", None) or OBJECTIVE_KEYS)
        for k in self.objective_keys:
            if k not in OBJECTIVE_KEYS:
                raise ValueError(f"SearchRewardManager only produces {OBJECTIVE_KEYS}, got {k!r}")
        w = [float(x) for x in (block.get("objective_weights", None) or [1.0] * len(self.objective_keys))]
        self.w = [x / sum(w) for x in w] if sum(w) > 0 else w
        self.budget_c = float(block.get("budget_c", None) or BUDGET_C)
        try:
            self.max_resp_len = int(config.data.max_response_length)
        except Exception:  # noqa: BLE001
            self.max_resp_len = None

    async def run_single(self, data: DataProto) -> dict:
        data = data[-1:]
        item = data[0]
        resp = item.batch["responses"]
        rlen = resp.shape[-1]
        vlen = int(item.batch["attention_mask"][-rlen:].sum())
        text = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(resp[:vlen], skip_special_tokens=True))
        gt = item.non_tensor_batch["reward_model"]["ground_truth"]
        gt = json.loads(gt) if isinstance(gt, str) else dict(gt)
        golds = [str(a) for a in gt["answers"]]
        hop = int(gt["hop"])
        nt = item.non_tensor_batch
        n_search = nt.get("n_search", None)
        n_search = int(n_search) if n_search is not None else None
        s = score_trajectory(text, golds, hop, n_search, self.budget_c)
        ei = dict(nt.get("extra_info") or {})
        rm = item.batch.get("response_mask", None) if hasattr(item.batch, "get") else None   # generated tokens only (retrieved text masked)
        policy_tokens = int(rm[:vlen].sum()) if rm is not None else vlen
        extra = {**s, "lam_b": float(ei.get("lam_b", -1.0)), "hit_length": float(nt.get("hit_length", 0) or 0),
                 "search_limited": float(nt.get("search_limited", 0) or 0), "retrieval_failed": float(nt.get("retrieval_failed", 0) or 0),
                 "response_length": float(vlen), "policy_tokens": float(policy_tokens), "ex_index": float(ei.get("index", -1)),
                 "hop_class": str(ei.get("hop_class", ""))}
        score = sum(wi * s[k] for wi, k in zip(self.w, self.objective_keys))
        return {"reward_score": float(score), "reward_extra_info": extra}
