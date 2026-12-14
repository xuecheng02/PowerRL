"""Reward manager of the precise code debugging experiment (paper Section 5.3). Objectives (reward_extra_info keys):
  pass_reward       all unit tests of the task pass (0/1)
  precision_reward  PDB line-level edit precision in [0, 1]: fraction of edited lines that PDB's evaluator verifies as necessary
                    (per-bug counterfactual tests, single-line tolerance 2 during training, multi-line tolerance 1 at evaluation);
                    an empty edit scores 0, exactly as PDB's evaluator and PreciseCoder treat an empty diff
Also logged: acc (= pass), precision, recall, edited (changed lines), noop, has_code, truncated, tle, infra_err, think_tokens,
think_hit_budget, response_length, lam_b, n_bugs. The scalar reward_score (weighted sum) is only for logging.

Eval-only item kinds (ground_truth["set"]): pdb (PDB-Single, tolerance 2), wildmulti (PDB-Wild multi-line, tolerance 1),
gtdebug (bug-free programs: precision 1 only for a no-op).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdb_objectives import extract_code, score  # noqa: E402
from pdb_precise import pdb_utils, precise_scores  # noqa: E402

file_diff = pdb_utils.file_diff
OBJECTIVE_KEYS = ["pass_reward", "precision_reward"]
TIMEOUT = float(os.environ.get("PDB_EXEC_TIMEOUT", "60"))


def score_response(text: str, gt: dict) -> tuple[dict, dict]:
    """Sync scoring of one decoded response against one ground truth. Returns (rewards, extra metrics)."""
    s = score(text, gt, TIMEOUT)
    n_bugs = int(gt.get("n_bugs", 0))
    rewards = {"pass_reward": s["pass"], "precision_reward": 0.0}
    prec = rec = 0.0
    if n_bugs == 0:   # GT Debug: the input is already correct; the only fully precise answer is to return it unchanged
        noop = float(s["has_code"] and s["edited"] == 0)
        prec, rec = noop, 1.0
        rewards["precision_reward"] = noop
    elif s["has_code"] and s["edited"] > 0:
        item = {"key": "x", "buggy_code": gt["buggy_code"], "gt_solution": gt["gt_solution"], "gt_diff": json.loads(gt["gt_diff"]),
                "bug_count": n_bugs, "solution": extract_code(text), "test_file": gt["test_file"]}
        ps = precise_scores([item], tolerance=gt.get("tolerance"))["x"]
        prec, rec = ps["precision"], ps["recall"]
        rewards["precision_reward"] = float(min(max(prec, 0.0), 1.0))
    extra = {**rewards, "acc": s["pass"], "edited": s["edited"], "noop": s["noop"], "has_code": s["has_code"], "precision": prec, "recall": rec,
             "tle": float(s["reason"] == "tle"), "infra_err": float(s["reason"] == "infra"), "n_bugs": float(n_bugs), "gt_lines": float(gt.get("gt_lines", 0))}
    return rewards, extra


def think_stats(ids: list, think_end_id, budget: int) -> dict:
    """think_tokens = response tokens before the first </think> (all of them if never closed); think_hit_budget = closed by the loop."""
    if think_end_id is None:
        return {}
    try:
        n = ids.index(think_end_id)
    except ValueError:
        n = len(ids)
    return {"think_tokens": float(n), "think_hit_budget": float(n >= budget)}


class PDBRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        block: dict[str, Any] = dict(config.get("powerrl", None) or {})
        self.objective_keys = list(block.get("objective_keys", None) or OBJECTIVE_KEYS)
        for k in self.objective_keys:
            if k not in OBJECTIVE_KEYS:
                raise ValueError(f"PDBRewardManager produces {OBJECTIVE_KEYS}, got {k!r}")
        w = [float(x) for x in (block.get("objective_weights", None) or [1.0] * len(self.objective_keys))]
        self.w = [x / sum(w) for x in w]
        try:
            self.max_resp_len = int(config.data.max_response_length)
        except Exception:  # noqa: BLE001
            self.max_resp_len = None
        try:
            self.think_end_id = int(tokenizer.convert_tokens_to_ids("</think>"))
        except Exception:  # noqa: BLE001
            self.think_end_id = None
        self.think_budget = int(os.environ.get("POWERRL_THINK_BUDGET", "4096"))

    async def run_single(self, data: DataProto) -> dict:
        data = data[-1:]; item = data[0]
        resp = item.batch["responses"]; L = resp.shape[-1]
        vlen = int(item.batch["attention_mask"][-L:].sum())
        text = await self.loop.run_in_executor(None, lambda: self.tokenizer.decode(resp[:vlen], skip_special_tokens=True))
        gt = json.loads(str(item.non_tensor_batch["reward_model"]["ground_truth"]))
        rewards, extra = await self.loop.run_in_executor(None, lambda: score_response(text, gt))
        ei = dict(item.non_tensor_batch.get("extra_info") or {})
        extra.update({"response_length": float(vlen), "truncated": float(vlen >= (self.max_resp_len or L)),
                      "lam_b": float(ei.get("lam_b", -1.0)), "ex_index": float(ei.get("index", -1))})
        extra.update(think_stats(resp[:vlen].tolist(), self.think_end_id, self.think_budget))
        return {"reward_score": float(sum(wi * rewards[k] for wi, k in zip(self.w, self.objective_keys))), "reward_extra_info": extra}
