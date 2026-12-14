"""PowerRL estimator tests (docs/ESTIMATOR.md): Algorithm 1 for binary rewards, exact-enumeration unbiasedness for the order-M
truncated objective, the r = 0 / r = 1 endpoints, per-row lambda.
    python tests/test_powerrl_estimator.py      or     python -m pytest tests/ -q
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from powerrl.advantage import (  # noqa: E402
    beta_r, compute_powerrl_advantage, powerrl_weights, truncated_powerrl_objective, w_r,
)

torch.manual_seed(0)


def _groups(P, M):
    return np.repeat([f"uid-{p}" for p in range(P)], M)


def _mask(B, T=4):
    m = torch.ones(B, T); m[:, -1] = 0
    return m


def _adv(R, r, lam, baseline="loo", M=None):
    B = R.shape[0]; M = M or B
    adv, _, diag = compute_powerrl_advantage(torch.as_tensor(R, dtype=torch.float32), _groups(B // M, M), _mask(B), r, lam, baseline=baseline)
    return adv[:, 0].double(), diag


# ---------------------------------------------------------------- 1. r = 0 (log utility): weight G/n at every gap, eq. 11
def test_r0_log_utility():
    R = torch.tensor([[0.0], [0.35], [0.35], [0.9]], dtype=torch.float64)
    omega, _ = powerrl_weights(R[None], 0.0, baseline="none")
    srt = [0.0, 0.35, 0.35, 0.9]; M = 4; w = 0.0; prev = 0.0; ref = []
    for l in range(1, M + 1):
        w += M * (srt[l - 1] - prev) / (M - l + 1); prev = srt[l - 1]; ref.append(w)
    exp = torch.zeros(4, dtype=torch.float64); exp[0] = ref[0]; exp[1] = ref[1]; exp[2] = ref[2]; exp[3] = ref[3]
    assert torch.allclose(omega[0, :, 0], exp), (omega, exp)
    assert torch.isclose(omega[0, 1, 0], omega[0, 2, 0])  # ties share one weight


# ---------------------------------------------------------------- 2. r = 1: omega = R and the LOO baseline is the mean of the others (RLOO)
def test_r1_is_rloo():
    M = 6; R = torch.rand(M, 2, dtype=torch.float64)
    omega, beta = powerrl_weights(R[None], 1.0, baseline="loo")
    assert torch.allclose(omega[0], R)
    others = (R.sum(0, keepdim=True) - R) / (M - 1)
    assert torch.allclose(beta[0], others, atol=1e-12)


# ---------------------------------------------------------------- 3. binary rewards: Algorithm 1 of the paper (w_r(n) weights, LOO baseline)
def test_binary_is_algorithm_1():
    P, M = 5, 8
    R = (torch.rand(P * M, 1) < 0.5).float(); g = _groups(P, M)
    for r in [0.0, 0.5, 1.0]:
        a, _, _ = compute_powerrl_advantage(R, g, _mask(P * M), r, [1.0], baseline="loo")
        for p in range(P):
            blk = R[p * M:(p + 1) * M, 0]; n = int(blk.sum())
            for j in range(M):
                nj = n - int(blk[j]); w = (M / n) * float(np.prod([1 - r / l for l in range(n + 1, M + 1)])) if n > 0 else 0.0
                wj = (nj / (M - 1)) * (M / (nj + 1)) * float(np.prod([1 - r / l for l in range(nj + 2, M + 1)]))
                assert abs(float(a[p * M + j, 0]) - (float(blk[j]) * w - wj)) < 1e-6, (r, p, j)


# ---------------------------------------------------------------- 4. exact-enumeration unbiasedness for the order-M truncated objective (Appendix A.4-A.6)
def _enumerate_expectations(theta, values, M, r, lam, baseline):
    """Softmax policy over len(theta) outcomes; values[o] = (R_1(o), R_2(o)). Returns E[(1/M) sum_j A_j s_j] (vector in theta)."""
    p = torch.softmax(theta, 0).double()
    O = len(theta); N = values.shape[1]
    E = torch.zeros(O, dtype=torch.float64)
    for combo in itertools.product(range(O), repeat=M):
        prob = float(np.prod([p[o].item() for o in combo]))
        R = values[list(combo)]  # [M, N]
        adv, _, _ = compute_powerrl_advantage(R.float(), _groups(1, M), _mask(M), r, lam, baseline=baseline)
        A = adv[:, 0].double()
        for j, o in enumerate(combo):
            score = -p.clone(); score[o] += 1.0  # grad_theta log p(o)
            E += prob * A[j] * score / M
    return E


def _objective(theta, values, M, r, lam):
    p = torch.softmax(theta, 0).double().numpy()
    tot = 0.0
    for i in range(values.shape[1]):
        tot += lam[i] * truncated_powerrl_objective(values[:, i].numpy(), p, M, r)
    return tot


def _fd_grad(theta, values, M, r, lam, eps=1e-5):
    g = torch.zeros_like(theta, dtype=torch.float64)
    for d in range(len(theta)):
        e = torch.zeros_like(theta); e[d] = eps
        g[d] = (_objective(theta + e, values, M, r, lam) - _objective(theta - e, values, M, r, lam)) / (2 * eps)
    return g


def test_unbiased_exact_enumeration():
    theta = torch.tensor([0.3, -0.5, 0.9, 0.1], dtype=torch.float64)
    values = torch.tensor([[0.0, 1.0], [0.35, 0.0], [0.35, 1.0], [0.9, 0.0]], dtype=torch.float64)  # continuous (ties) + binary
    lam = [0.3, 0.7]
    for M in [3, 4]:
        for r in [1.0, 0.5, 0.0]:
            g_ref = _fd_grad(theta, values, M, r, lam)
            for bl in ["none", "loo"]:
                g_est = _enumerate_expectations(theta, values, M, r, lam, bl)
                assert torch.allclose(g_est, g_ref, atol=2e-6), (M, r, bl, g_est, g_ref)


def test_mean_centering_is_order_M_minus_1():
    theta = torch.tensor([0.3, -0.5, 0.9, 0.1], dtype=torch.float64)
    values = torch.tensor([[0.0, 1.0], [0.35, 0.0], [0.35, 1.0], [0.9, 0.0]], dtype=torch.float64)
    lam = [0.3, 0.7]; M = 4
    for r in [0.5, 0.0]:
        p = torch.softmax(theta, 0).double(); O = 4
        E = torch.zeros(O, dtype=torch.float64)
        for combo in itertools.product(range(O), repeat=M):
            prob = float(np.prod([p[o].item() for o in combo]))
            R = values[list(combo)]
            omega, _ = powerrl_weights(R[None], r, baseline="none")
            A = (torch.tensor(lam, dtype=torch.float64) * (omega[0] - omega[0].mean(0, keepdim=True))).sum(1)
            for j, o in enumerate(combo):
                s = -p.clone(); s[o] += 1.0; E += prob * A[j] * s / M
        g_ref = _fd_grad(theta, values, M - 1, r, lam) * (1.0 - r / M)
        assert torch.allclose(E, g_ref, atol=2e-6), (r, E, g_ref)


# ---------------------------------------------------------------- 5. invariances, per-row lambda, validation
def test_permutation_invariance_and_row_lambda():
    P, M, N = 5, 6, 2
    R = torch.rand(P * M, N); g = _groups(P, M)
    a1, _, _ = compute_powerrl_advantage(R, g, _mask(P * M), 0.5, [0.5, 0.5])
    perm = torch.randperm(P * M)
    a2, _, _ = compute_powerrl_advantage(R[perm], g[perm.numpy()], _mask(P * M), 0.5, [0.5, 0.5])
    assert torch.allclose(a1[perm], a2, atol=1e-6)
    b = torch.rand(P * M, 1); lam_rows = torch.cat([1 - b, b], 1)
    a3, _, d3 = compute_powerrl_advantage(R, g, _mask(P * M), 0.5, lam_rows)
    ref = ((d3["omega"] - d3["beta"]).double() * lam_rows.double()).sum(1).float()
    assert torch.allclose(a3[:, 0], ref, atol=1e-6)
    try:
        compute_powerrl_advantage(R * 2, g, _mask(P * M), 0.5, [0.5, 0.5]); raise AssertionError("accepted rewards > 1")
    except ValueError:
        pass


def test_w_and_beta_identities():
    M = 16
    n = torch.arange(0, M + 1, dtype=torch.float64)
    assert torch.allclose(w_r(n, M, 1.0)[1:], torch.ones(M, dtype=torch.float64))   # r = 1: every success weighs 1
    assert torch.allclose(w_r(n, M, 0.0)[1:], M / n[1:])                            # r = 0: G/n
    assert float(w_r(torch.tensor(0.0), M, 0.5)) == 0.0 and float(beta_r(torch.tensor(0.0), M, 0.5)) == 0.0




# ---------------------------------------------------------------- 6. r = 1: the advantage is exactly RLOO, sum_k lambda_k (R_kj - mean_{l != j} R_kl)
def test_r1_advantage_is_rloo():
    P, M, N = 4, 16, 2
    R = torch.rand(P * M, N); g = _groups(P, M); lam = [0.3, 0.7]
    adv, _, _ = compute_powerrl_advantage(R, g, _mask(P * M), 1.0, lam, baseline="loo")
    ref = torch.zeros(P * M)
    for p in range(P):
        blk = R[p * M:(p + 1) * M].double()
        others = (blk.sum(0, keepdim=True) - blk) / (M - 1)
        ref[p * M:(p + 1) * M] = ((blk - others) * torch.tensor(lam, dtype=torch.float64)).sum(1).float()
    assert torch.allclose(adv[:, 0], ref, atol=1e-5), (adv[:, 0] - ref).abs().max()
    assert adv[:, 0].std() > 0.1  # the first-batch std assertion in verl_patch (min_adv_std) is meaningful at this scale
    print("PASS r=1 advantage == lambda-weighted (R - mean of others)")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print(f"PASS {f.__name__}")
    print(f"{len(fns)}/{len(fns)} tests passed")
