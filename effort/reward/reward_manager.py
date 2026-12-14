"""Reward manager of the reasoning-effort experiment (paper Section 5.2). Objectives, returned per key in
reward_extra_info (never collapsed before the estimator):

    correctness_reward  1 if the last \\boxed{} answer matches the reference (math-verify after a string check; a letter
                        for multiple choice), 0 otherwise; a truncated response counts as wrong
    length_reward       max(0, 1 - l / L) for a response of l tokens (thinking + answer), L = powerrl.len_lmax (= the training
                        response limit); a truncated response gets 0

Also logged: acc, response_length, truncated, valid (boxed and not truncated), pred, lam_b, src.
The scalar reward_score (weighted sum) is only for logging.

Loaded by verl through:  reward.reward_manager.source=importlib  reward.reward_manager.module.path=<this file>
                         reward.reward_manager.name=EffortRewardManager
"""
from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # verl loads this file by path (importlib)

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

from verifiers import is_choice_gt, verify_boxed, verify_choice  # noqa: E402

OBJECTIVE_KEYS = ["correctness_reward", "length_reward"]


def length_reward(tokens: float, lmax: float) -> float:
    """max(0, 1 - l / L): 1 for an empty response, 0 at the response limit."""
    return max(0.0, min(1.0, 1.0 - float(tokens) / float(lmax)))


class EffortRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        block: dict[str, Any] = dict(config.get("powerrl", None) or {})
        try:
            self.max_resp_len = int(config.data.max_response_length)
        except Exception:  # noqa: BLE001
            self.max_resp_len = None
        self.len_lmax = float(block.get("len_lmax", None) or self.max_resp_len or 16384)
        self.verifier = str(block.get("verifier", "math_verify") or "math_verify")
        if self.verifier not in ("hendrycks", "math_verify"):
            raise ValueError(f"powerrl.verifier must be 'hendrycks' or 'math_verify', got {self.verifier!r}")
        self.objective_keys = list(block.get("objective_keys", None) or OBJECTIVE_KEYS)
        for key in self.objective_keys:
            if key not in OBJECTIVE_KEYS:
                raise ValueError(f"EffortRewardManager only produces {OBJECTIVE_KEYS}, got {key!r}")
        w = [float(x) for x in (block.get("objective_weights", None) or [1.0] * len(self.objective_keys))]
        self.scalar_weights = [x / sum(w) for x in w] if sum(w) > 0 else w

    async def run_single(self, data: DataProto) -> dict:
        data = data[-1:]
        item = data[0]
        response_ids = item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = int(item.batch["attention_mask"][-response_length:].sum())
        ground_truth = str(item.non_tensor_batch["reward_model"]["ground_truth"])
        response_str = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(response_ids[:valid_response_length], skip_special_tokens=True))
        truncated = valid_response_length >= (self.max_resp_len or response_length)
        if is_choice_gt(ground_truth):
            correct, pred = verify_choice(response_str, ground_truth)
        else:
            correct, pred = await self.loop.run_in_executor(None, verify_boxed, response_str, ground_truth, self.verifier)
        correct_f = 1.0 if (correct and not truncated) else 0.0
        len_r = 0.0 if truncated else length_reward(valid_response_length, self.len_lmax)
        rewards = {"correctness_reward": correct_f, "length_reward": len_r}
        ei = dict(item.non_tensor_batch.get("extra_info") or {})
        src = str(item.non_tensor_batch.get("data_source", "") or "")
        src = src.rsplit("_b", 1)[0] if "_b" in src else src
        extra = {"src": src, **rewards, "acc": correct_f, "response_length": float(valid_response_length), "truncated": 1.0 if truncated else 0.0,
                 "valid": 1.0 if (pred != "" and not truncated) else 0.0, "pred": pred, "ex_index": int(ei.get("index", -1)), "lam_b": float(ei.get("lam_b", -1.0))}
        score = sum(w * rewards[k] for w, k in zip(self.scalar_weights, self.objective_keys, strict=True))
        return {"reward_score": float(score), "reward_extra_info": extra}
