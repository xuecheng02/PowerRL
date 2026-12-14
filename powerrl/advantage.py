"""PowerRL advantage estimator (paper Section 4.2 and 4.3, Algorithm 1, eq. 9 and eq. 11).

Per objective i and prompt group of G rollouts with rewards R_i1..R_iG in [0, 1]:
    w_r(n)   = (G/n) prod_{l=n+1}^{G} (1 - r/l),  w_r(0) = 0                         (eq. 9)
    omega_ij = sum_{k >= rank_i(j)} w_r(k) (R_i(k) - R_i(k+1))                       (eq. 11: every gap below the rollout's rank)
    beta_ij  = leave-one-out baseline (Appendix A.5): the same weights over the other G - 1 rollouts, beta_r(m) = m/(G-1) w_r(m+1)
    A_j      = sum_i lambda_i (omega_ij - beta_ij)
The group estimate (1/G) sum_j A_j grad log pi(y_j) is unbiased for the order-G truncation of the PowerRL gradient (Appendix A.4,
Proposition 5); verl's token-mean loss provides the 1/G. Binary rewards have a single nonzero gap at k = n_i and reduce exactly
to Algorithm 1 (Proposition 6). At r = 1 the weight is 1 and A_j is RLOO on the raw rewards; at r = 0 it is G/n. lambda may be
given per row (preference-conditioned training, Section 4.4).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch


def w_r(n: torch.Tensor, G: int, r: float) -> torch.Tensor:
    """w_r(n) of eq. 9: (G/n) prod_{l=n+1}^{G} (1 - r/l), zero at n = 0 (float64, elementwise)."""
    n = torch.as_tensor(n, dtype=torch.float64)
    num = torch.ones_like(n)
    den = torch.ones_like(n)
    for ell in range(1, G + 1):
        active = n < ell
        num = torch.where(active, num * (float(ell) - float(r)), num)
        den = torch.where(active, den * float(ell), den)
    out = torch.zeros_like(n)
    pos = n > 0
    out[pos] = float(G) * num[pos] / (n[pos] * den[pos])
    return out


def beta_r(m: torch.Tensor, G: int, r: float) -> torch.Tensor:
    """Leave-one-out baseline weight (Appendix A.5): m/(G-1) * w_r(m+1) given m successes among the other G-1 rollouts."""
    m = torch.as_tensor(m, dtype=torch.float64)
    return m / float(G - 1) * w_r(m + 1, G, r)


def to_group_index(group_ids: Any, device=None) -> tuple[torch.Tensor, int]:
    if isinstance(group_ids, torch.Tensor):
        uniq, inv = torch.unique(group_ids, sorted=True, return_inverse=True)
        idx, G = inv.to(torch.long), int(uniq.numel())
    else:
        _, inv = np.unique(np.asarray(group_ids), return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        idx, G = torch.as_tensor(inv, dtype=torch.long), (int(inv.max()) + 1 if inv.size else 0)
    return (idx.to(device) if device is not None else idx), G


def powerrl_weights(R: torch.Tensor, r: float, baseline: str = "loo") -> tuple[torch.Tensor, torch.Tensor]:
    """omega and beta for rewards R: [G, M, N] in [0, 1] (float64). Returns (omega, beta), each [G, M, N]."""
    G, M, N = R.shape
    S, order = torch.sort(R, dim=1)  # ascending along the M rollouts
    prev = torch.cat([torch.zeros(G, 1, N, dtype=R.dtype), S[:, :-1, :]], dim=1)
    gaps = S - prev  # r_(l) - r_(l-1), l = 1..M
    counts = torch.arange(M, 0, -1, dtype=torch.float64)  # M-l+1 for l = 1..M (rollouts with reward >= r_(l))
    bw = w_r(counts, M, r)  # [M]
    omega_sorted = torch.cumsum(gaps * bw[None, :, None], dim=1)
    omega = torch.zeros_like(R).scatter_(1, order, omega_sorted)
    beta = torch.zeros_like(R)
    if baseline == "loo":
        if M < 2:
            raise ValueError("baseline='loo' needs M >= 2 rollouts per prompt")
        # for the rollout at sorted position p: the others are S with position p removed (still sorted);
        # beta = sum_{m=1}^{M} (u_(m) - u_(m-1)) beta_{r,M}(M-m) with u_(0)=0, u_(M)=1.
        bweights = beta_r(torch.arange(M - 1, -1, -1, dtype=torch.float64), M, r)  # m=1..M -> M-m = M-1..0
        beta_sorted = torch.zeros_like(R)
        for p in range(M):
            keep = [q for q in range(M) if q != p]
            u = S[:, keep, :]  # [G, M-1, N]
            u = torch.cat([u, torch.ones(G, 1, N, dtype=R.dtype)], dim=1)  # append u_(M) = 1
            uprev = torch.cat([torch.zeros(G, 1, N, dtype=R.dtype), u[:, :-1, :]], dim=1)
            beta_sorted[:, p, :] = ((u - uprev) * bweights[None, :, None]).sum(dim=1)
        beta = torch.zeros_like(R).scatter_(1, order, beta_sorted)
    elif baseline != "none":
        raise ValueError(f"baseline must be 'none' or 'loo', got {baseline!r}")
    return omega, beta


def compute_powerrl_advantage(
    multi_rewards: torch.Tensor,
    group_ids: Any,
    response_mask: torch.Tensor,
    r: float,
    objective_weights: torch.Tensor | list[float],
    normalize_weights: bool = True,
    baseline: str = "loo",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """PowerRL advantages for a batch (eq. 9 / eq. 11 with the leave-one-out baseline).

    multi_rewards [B, N] in [0, 1]; group_ids [B]; response_mask [B, T]; objective_weights [N] or per-row [B, N].
    Returns token_advantages [B, T], token_returns (= advantages), diagnostics.
    """
    if multi_rewards.ndim != 2:
        raise ValueError(f"multi_rewards must be [B, N], got {tuple(multi_rewards.shape)}")
    if not (0.0 <= float(r) <= 1.0):
        raise ValueError(f"r must lie in [0, 1], got {r}")
    device = multi_rewards.device
    R = multi_rewards.detach().to("cpu", torch.float64)
    if torch.any(R < 0) or torch.any(R > 1):
        raise ValueError("powerrl requires rewards in [0, 1]")
    B, N = R.shape
    W = torch.as_tensor(objective_weights, dtype=torch.float64).cpu()
    if W.ndim == 1:
        if W.numel() != N:
            raise ValueError(f"objective_weights must have {N} entries")
        if normalize_weights:
            W = W / W.sum()
        W = W[None, :].expand(B, N)
    elif W.shape != (B, N):
        raise ValueError(f"per-row objective_weights must be [B, N] = {(B, N)}, got {tuple(W.shape)}")
    elif normalize_weights:
        W = W / W.sum(dim=1, keepdim=True)
    gidx, G = to_group_index(group_ids)
    if gidx.numel() != B:
        raise ValueError("group_ids must have length B")
    sizes = torch.zeros(G, dtype=torch.long).scatter_add_(0, gidx, torch.ones(B, dtype=torch.long))
    if not torch.all(sizes == sizes[0]):
        raise ValueError(f"powerrl requires a fixed group size M; got {sizes.unique().tolist()}")
    M = int(sizes[0])
    # pack [B, N] -> [G, M, N] with a stable position of each row inside its group
    order = torch.argsort(gidx * B + torch.arange(B), stable=True)
    Rg = R[order].reshape(G, M, N)
    omega_g, beta_g = powerrl_weights(Rg, r, baseline)
    omega = torch.zeros_like(R).index_copy_(0, order, omega_g.reshape(B, N))
    beta = torch.zeros_like(R).index_copy_(0, order, beta_g.reshape(B, N))
    contrib = W * (omega - beta)  # [B, N]
    scal = contrib.sum(dim=1)
    scal32 = scal.to(torch.float32).to(device)
    mask = response_mask.to(device=device, dtype=torch.float32)
    adv = scal32[:, None] * mask
    # per-group spread of each objective (0 => every rollout has the same reward => zero contribution from it)
    gmax = torch.full((G, N), -1.0, dtype=torch.float64).scatter_reduce_(0, gidx[:, None].expand(B, N), R, reduce="amax")
    gmin = torch.full((G, N), 2.0, dtype=torch.float64).scatter_reduce_(0, gidx[:, None].expand(B, N), R, reduce="amin")
    diag = {
        "omega": omega.to(torch.float32), "beta": beta.to(torch.float32), "per_objective_contrib": contrib.to(torch.float32),
        "scalar_advantages": scal32.cpu(), "weights": W.to(torch.float32), "group_idx": gidx, "M": M, "r": float(r),
        "baseline": baseline, "group_spread": (gmax - gmin).to(torch.float32),
    }
    return adv, adv.clone(), diag


# ------------------------------------------------------------------ order-M truncated objective (Appendix A.4; used by the tests)

def a_k(r: float, k: int) -> float:
    """a_k(r) = (1-r)_{k-1} / k!"""
    rising, fact = 1.0, 1.0
    for i in range(k - 1):
        rising *= (1.0 - r) + i
    for i in range(1, k + 1):
        fact *= i
    return rising / fact


def best_of_k_from_pmf(values: np.ndarray, probs: np.ndarray, k: int) -> float:
    """E[max of k iid draws] for a discrete reward distribution on values in [0, 1] = int_0^1 (1 - (1 - S(tau))^k) dtau."""
    order = np.argsort(values)
    v, p = np.asarray(values, dtype=float)[order], np.asarray(probs, dtype=float)[order]
    total, prev = 0.0, 0.0
    for i in range(len(v)):
        if v[i] <= prev:
            continue
        s = p[i:].sum()  # P(R >= v_i) = P(R > tau) for tau in [prev, v_i)
        total += (v[i] - prev) * (1.0 - (1.0 - s) ** k)
        prev = v[i]
    return total


def truncated_powerrl_objective(values: np.ndarray, probs: np.ndarray, M: int, r: float) -> float:
    """Order-G truncation of the PowerRL objective for one objective (eq. 19): sum_{k<=G} a_k(r) (BestOf_k - 1)."""
    return sum(a_k(r, k) * (best_of_k_from_pmf(values, probs, k) - 1.0) for k in range(1, M + 1))
