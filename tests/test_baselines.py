"""GDPO baseline of the GSM8K comparison (powerrl/baselines.py): per-reward group z-scores weighted by the level of each prompt.
    python tests/test_baselines.py"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from powerrl.baselines import gdpo_scalar_advantage  # noqa: E402


def test_gdpo():
    g = torch.Generator().manual_seed(0)
    P, G = 12, 8
    uid = np.repeat([f"uid-{p}" for p in range(P)], G)
    perm = torch.randperm(P * G, generator=g).numpy()                      # rollouts of a group need not be adjacent
    R = (torch.rand(P * G, 2, generator=g) < torch.tensor([0.4, 0.2])).double()
    R[uid == "uid-0"] = 0; R[uid == "uid-1", 0] = 1                        # groups that agree on a reward
    b = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9])[torch.arange(P) % 5].repeat_interleave(G).double()
    lam = torch.stack([1 - b, b], -1)
    A, gidx = gdpo_scalar_advantage(R[perm], uid[perm], lam[perm])
    A = A[np.argsort(perm)]
    for p in range(P):
        rows = slice(p * G, (p + 1) * G)
        ref = sum(lam[p * G, i] * (R[rows, i] - R[rows, i].mean()) / (R[rows, i].std() + 1e-6) for i in range(2))
        assert (A[rows] - ref).abs().max() < 1e-12 and abs(float(A[rows].sum())) < 1e-9
    assert A[:G].abs().max() == 0                                          # no spread in either reward -> zero
    A1, _ = gdpo_scalar_advantage(R, uid, [0.5, 0.5])                      # one fixed lambda for every row
    A2, _ = gdpo_scalar_advantage(R, uid, torch.full((P * G, 2), 0.5))
    assert torch.equal(A1, A2)
    print("PASS GDPO: per-reward group z-scores, per-row lambda, zero for groups without spread")


if __name__ == "__main__":
    test_gdpo(); print("1/1 baseline tests passed")
