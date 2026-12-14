"""Baseline advantage of the GSM8K comparison (paper Section 5.1): GDPO with one preference level per prompt.

GDPO standardizes every reward separately within the prompt group (unbiased group standard deviation, eps added to it),
combines the standardized rewards with the weights of the row, and whitens the result over the batch
(powerrl/verl_patch.py applies verl's masked_whiten). GRPO needs no code here: verl's own `grpo` estimator standardizes
the scalar reward_score of the task's reward manager, which is the lambda-weighted sum of the two rewards.
"""
from __future__ import annotations

from typing import Any

import torch

from .advantage import to_group_index


def gdpo_scalar_advantage(multi_rewards: torch.Tensor, group_ids: Any, objective_weights: torch.Tensor | list[float],
                          eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """multi_rewards [B, N]; group_ids [B]; objective_weights [N] or per-row [B, N].
    Returns (sum_i lambda_i z_ij per rollout [B] before batch whitening, group index [B]). A group whose rollouts all have
    the same reward on an objective contributes zero for it."""
    R = multi_rewards.detach().to("cpu", torch.float64)
    B, N = R.shape
    W = torch.as_tensor(objective_weights, dtype=torch.float64).cpu()
    if W.ndim == 1:
        W = W[None, :].expand(B, N)
    gidx, G = to_group_index(group_ids)
    counts = torch.bincount(gidx, minlength=G).double()
    mean = torch.zeros(G, N, dtype=torch.float64).index_add_(0, gidx, R) / counts[:, None]
    sq = torch.zeros(G, N, dtype=torch.float64).index_add_(0, gidx, (R - mean[gidx]) ** 2)
    std = (sq / (counts[:, None] - 1).clamp(min=1)).sqrt()
    z = (R - mean[gidx]) / (std[gidx] + eps)
    z[counts[gidx] == 1] = 0
    return (W * z).sum(-1), gidx
