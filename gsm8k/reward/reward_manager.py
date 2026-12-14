"""Reward manager of the GSM8K experiment (paper Section 5.1). Objectives, returned per key in reward_extra_info
(never collapsed before the estimator):

    correctness_reward  1 if the final answer of the response (last "Answer: N") matches the reference, 0 otherwise
    length_reward       1 if the response is short: at most L tokens, EOS excluded (L = extra_info["len_limit"] of the row,
                        else powerrl.len_limit; 120 in the paper)

Also logged: acc, short, response_length, has_answer, truncated, pred, lam_b, src.
The scalar reward_score (weighted sum at the row's level) is only for logging.

Loaded by verl through:  reward.reward_manager.source=importlib  reward.reward_manager.module.path=<this file>
                         reward.reward_manager.name=GSM8KRewardManager
"""
from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # verl loads this file by path (importlib)

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

from answer import extract, same  # noqa: E402

OBJECTIVE_KEYS = ["correctness_reward", "length_reward"]


class GSM8KRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        block: dict[str, Any] = dict(config.get("powerrl", None) or {})
        try:
            self.max_resp_len = int(config.data.max_response_length)
        except Exception:  # noqa: BLE001
            self.max_resp_len = None
        self.len_limit = int(block.get("len_limit", None) or 120)

    def _read(self, response_ids) -> tuple[str | None, int]:
        """Final answer and token length of the decoded response (re-tokenized without special tokens)."""
        text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        return extract(text), len(self.tokenizer.encode(text, add_special_tokens=False))

    async def run_single(self, data: DataProto) -> dict:
        data = data[-1:]
        item = data[0]
        response_ids = item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = int(item.batch["attention_mask"][-response_length:].sum())
        ground_truth = str(item.non_tensor_batch["reward_model"]["ground_truth"])
        ei = dict(item.non_tensor_batch.get("extra_info") or {})
        b = float(ei.get("lam_b", 0.5))
        pred, n_tok = await self.loop.run_in_executor(None, self._read, response_ids[:valid_response_length])
        correct = 1.0 if same(pred, ground_truth) else 0.0
        short = 1.0 if n_tok <= int(ei.get("len_limit", self.len_limit)) else 0.0
        truncated = valid_response_length >= (self.max_resp_len or response_length)
        rewards = {"correctness_reward": correct, "length_reward": short}
        src = str(item.non_tensor_batch.get("data_source", "") or "")
        src = src.rsplit("_b", 1)[0] if "_b" in src else src
        extra = {"src": src, **rewards, "acc": correct, "short": short, "response_length": float(n_tok),
                 "has_answer": 1.0 if pred is not None else 0.0, "truncated": 1.0 if truncated else 0.0,
                 "pred": pred or "", "ex_index": int(ei.get("index", -1)), "lam_b": b}
        return {"reward_score": float((1.0 - b) * correct + b * short), "reward_extra_info": extra}
