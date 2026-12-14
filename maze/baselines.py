"""Baseline advantages of the maze comparison (paper Appendix B.2). R [P, N, G]: binary rewards of N objectives for the
G rollouts of each of P mazes; lam [N]. Both return advantages [P, G] (float64).

GDPO follows its reference implementation: the group standard deviation of every reward is the unbiased estimator, eps is
added to it, the weights are applied after the per-reward group normalization (a group whose rollouts all agree on a
reward contributes zero for it), and the weighted sum is normalized over the batch.
"""
EPS = 1e-4


def gdpo_advantage(R, lam, eps=EPS):
    R = R.double()
    z = (R - R.mean(-1, keepdim=True)) / (R.std(-1, keepdim=True) + eps)
    A = (lam.double().to(R.device)[None, :, None] * z).sum(1)
    return (A - A.mean()) / (A.std() + eps)


def grpo_advantage(R, lam, eps=EPS):
    """GRPO on the weighted reward sum_i lam_i R_ij, standardized within each group."""
    s = (lam.double().to(R.device)[None, :, None] * R.double()).sum(1)
    return (s - s.mean(-1, keepdim=True)) / (s.std(-1, keepdim=True) + eps)
