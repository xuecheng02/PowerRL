"""Maze tests (no GPU needed): placement constraints of the three variants, vectorized environment against the reference
simulator, model consistency, prefix-tree engine against the reference, PowerRL advantage through the shared estimator.
    python tests/test_maze.py [--device cuda:0]"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'maze'))
sys.path.append(HERE)
import maze as mz  # noqa: E402
from fast import rollout_tree, score_tree  # noqa: E402
from model import Env, MazeBatch, MazeLM, make_model, rollout, score  # noqa: E402
from baselines import gdpo_advantage, grpo_advantage  # noqa: E402
from train_rl import pass_at_k, powerrl_advantage  # noqa: E402


def _arrays(recs):
    return dict(grid=np.stack([r['grid'] for r in recs]), **{n: np.array([r[n] for r in recs]) for n in ('start', 'goal', 'key', 'lmax')})


def test_env(device=torch.device('cpu')):
    rng = np.random.default_rng(0)
    for variant in ('base', 'conflict0.3', 'far9'):
        family, kw, cells, _ = mz.VARIANTS[variant]
        recs = [mz.make_maze(variant, 7, i, n_traj=2, eps=0.0) for i in range(32)]
        for rec in recs:
            open_ = rec['grid'] != mz.WALL
            assert open_.shape == (2 * cells + 1, 2 * cells + 1)
            s, g, k, lmax = rec['start'], rec['goal'], rec['key'], rec['lmax']
            d_s = mz.bfs(open_, s)
            d_ng, d_kg = mz.bfs(open_, s, block=g)[k], mz.bfs(open_, k)[g]
            det = d_ng + d_kg - d_s[g]
            if family == 'base':
                assert 14 <= d_s[g] <= 22 and 6 <= det <= 12 and lmax == d_ng + d_kg + 4
            elif family == 'far':
                assert 18 <= d_s[g] <= 30 and 16 <= det <= 28 and d_ng >= d_s[g] and lmax == d_ng + d_kg + 2
            else:      # fixed budget d(S, G) + 12: both rewards fit iff the detour is short
                assert lmax == d_s[g] + 12 and (14 <= det <= 20 if rec['excl'] else 6 <= det <= 8)
                assert (d_ng + d_kg > lmax) == bool(rec['excl'])
            # noise-free teacher: no bumps, within the budget; goal plan reaches G without K, decoy plan stops elsewhere
            for pi, plan in enumerate(mz.PLANS):
                acts = [int(a) for a in rec['traj'][pi, 0] if a]
                o = mz.simulate(rec['grid'], s, g, k, lmax, acts)
                assert o['bumps'] == 0 and len(acts) <= lmax
                if plan == 'goal':
                    assert o['goal'] and not o['key']
                if plan == 'key':
                    assert o['key'] and o['goal'] == (not rec['excl'])
                if plan == 'decoy':
                    assert o['stopped'] and not (o['goal'] or o['key'])
        # vectorized env == reference simulator on random token sequences
        arr = _arrays(recs)
        b = MazeBatch(arr, device)
        M, T = 32, int(arr['lmax'].max())
        probs = np.array([0.002] * mz.VOCAB); probs[[mz.U, mz.D, mz.L, mz.R]] = 0.24; probs[mz.STOP] = 0.01
        toks = rng.choice(mz.VOCAB, size=(len(recs), M, T), p=probs / probs.sum())
        for i in range(len(recs)):      # half of the rollouts follow a noisy teacher so that G and K are actually hit
            fb = mz.make_maze(variant, 7, i, n_traj=M // 2, eps=0.15)['traj']
            for j in range(M // 2):
                seq = fb[j % (fb.shape[0] - 1), j]
                n = int((seq != 0).sum())
                toks[i, j, :n] = seq[:n]
        env = Env(b, M)
        tt = torch.as_tensor(toks, device=device)
        for t in range(T):
            env.step(tt[:, :, t])
        bits = env.bits(mz.EVAL_BITS).cpu().numpy()
        hit = np.zeros(len(mz.EVAL_BITS))
        for i, rec in enumerate(recs):
            for j in range(M):
                o = mz.simulate(rec['grid'], rec['start'], rec['goal'], rec['key'], rec['lmax'], [int(a) for a in toks[i, j]])
                ref = dict(valid=o['bumps'] == 0 and not o['malformed'], goal=o['goal'], key=o['key'])
                for bi, n in enumerate(mz.EVAL_BITS):
                    assert bits[i, bi, j] == ref[n], (variant, i, j, n)
                    hit[bi] += ref[n]
                assert env.steps[i, j].item() == o['steps'] and env.bumps[i, j].item() == o['bumps'] and env.stopped[i, j].item() == o['stopped']
        assert (hit > 0).all(), (variant, hit)
    print('PASS env: placement constraints, budgets, teacher plans, vectorized env == reference simulator')


def test_model(device=torch.device('cpu')):
    torch.manual_seed(0)
    b = MazeBatch(_arrays([mz.make_maze('base', 7, i) for i in range(6)]), device)
    model = MazeLM().to(device).double()
    for p in model.parameters():                        # non-trivial weights
        p.data.normal_(0, 0.15)
    P, M = len(b), 5
    acts, lengths, _ = rollout(model, b, M)
    T = acts.shape[2]
    # incremental decoding == prefix/suffix scoring == plain causal forward
    prompt = model.prompt(b.grid)
    logits0, cache = model.prefix(prompt)
    suf = model.suffix(acts[:, :, :-1], cache)
    full = model.full(torch.cat([prompt[:, None].expand(P, M, -1), acts], -1).view(P * M, -1))
    full = full.view(P, M, -1, model.vocab)[:, :, model.lp - 1:-1]
    two = torch.cat([logits0[:, None, None].expand(P, M, 1, -1), suf], 2)
    assert (two - full).abs().max() < 1e-8
    buf = model.gen_buffers(P, M, T, logits0)
    for t in range(T - 1):
        assert (model.gen_step(acts[:, :, t], t, cache, buf) - full[:, :, t + 1]).abs().max() < 1e-8
    logp, _ = score(model, b, acts, lengths)
    lp = torch.log_softmax(full, -1).gather(-1, acts[..., None]).squeeze(-1)
    mask = torch.arange(T, device=device) < lengths[..., None]
    assert (logp - (lp * mask).sum(-1)).abs().max() < 1e-8
    assert (lengths >= 1).all() and (lengths <= b.lmax[:, None]).all()
    n15, n19 = (sum(p.numel() for p in make_model(g).parameters()) for g in (15, 19))
    assert round(n15 / 1e6, 2) == 4.84 and round(n19 / 1e6, 2) == 4.89, (n15, n19)
    print(f'PASS model: incremental sampling, prefix-shared scoring and plain causal forward agree; {n15 / 1e6:.2f}M / {n19 / 1e6:.2f}M parameters')


def test_tree(device=torch.device('cpu')):
    torch.manual_seed(1)
    b = MazeBatch(_arrays([mz.make_maze('far9', 7, i) for i in range(8)]), device)
    model = make_model(grid=19).to(device).double()
    with torch.no_grad():
        model.head.bias[[mz.U, mz.D, mz.L, mz.R]] += 6.0      # mostly moves: long rollouts with shared prefixes
    g = lambda: torch.Generator(device=device).manual_seed(5)  # noqa: E731
    acts, lengths, env = rollout(model, b, 16, g())
    acts_t, lengths_t, env_t = rollout_tree(model, b, 16, g())
    assert float(lengths.double().mean()) > 10
    assert torch.equal(acts, acts_t) and torch.equal(lengths, lengths_t) and torch.equal(env.bits(mz.EVAL_BITS), env_t.bits(mz.EVAL_BITS))
    A = torch.randn(8, 16, device=device, dtype=torch.float64)
    params = list(model.parameters())
    out = {}
    for name, fn in (('ref', score), ('tree', score_tree)):
        logp, ent = fn(model, b, acts, lengths)
        gr = torch.autograd.grad((A * logp).sum(), params, allow_unused=True)
        out[name] = (logp.detach(), float(ent), torch.cat([x.reshape(-1) for x in gr if x is not None]))
    assert (out['ref'][0] - out['tree'][0]).abs().max() < 1e-8 and abs(out['ref'][1] - out['tree'][1]) < 1e-10
    assert float((out['ref'][2] - out['tree'][2]).norm() / out['ref'][2].norm()) < 1e-8
    print(f'PASS prefix tree: same samples, log-probabilities and gradient as the reference (mean rollout length {float(lengths.double().mean()):.1f})')


def test_advantage():
    g = torch.Generator().manual_seed(0)
    P, G = 16, 8
    R = (torch.rand(P, 2, G, generator=g) < torch.tensor([0.4, 0.1])[None, :, None]).double()
    R[0], R[1] = 0, 1                                     # groups without a success / with only successes
    lam = torch.tensor([0.3, 0.7], dtype=torch.float64)
    # r = 1: RLOO on the weighted reward
    A1 = powerrl_advantage(R, lam, 1.0)
    rw = (lam[None, :, None] * R).sum(1)
    assert (A1 - (rw - (rw.sum(-1, keepdim=True) - rw) / (G - 1))).abs().max() < 1e-12
    # the binary-reward estimator with the leave-one-out baseline, for every r
    for r in (0.0, 0.25, 0.5, 0.75):
        w = lambda n: 0.0 if n == 0 else G / n * float(np.prod([1 - r / l for l in range(n + 1, G + 1)]))  # noqa: E731
        A = powerrl_advantage(R, lam, r)
        for p in range(P):
            for j in range(G):
                ref = 0.0
                for i in range(2):
                    n = int(R[p, i].sum()); nm = n - int(R[p, i, j])
                    ref += float(lam[i]) * (float(R[p, i, j]) * w(n) - nm / (G - 1) * w(nm + 1))
                assert abs(float(A[p, j]) - ref) < 1e-12
        assert A[0].abs().max() == 0 and A[1].abs().max() < 1e-12
    assert abs(pass_at_k([1, 0], 2, 1) - 0.25) < 1e-12 and abs(pass_at_k([1, 0], 2, 2) - 0.5) < 1e-12
    # baselines: GRPO standardizes the weighted reward per group; GDPO standardizes each reward per group, then the batch
    Ag, Ad = grpo_advantage(R, lam), gdpo_advantage(R, lam)
    assert Ag[0].abs().max() == 0 and Ag[1].abs().max() == 0 and Ag.sum(-1).abs().max() < 1e-9
    p = 5; s = 0.3 * R[p, 0] + 0.7 * R[p, 1]
    assert (Ag[p] - (s - s.mean()) / (s.std() + 1e-4)).abs().max() < 1e-12
    z = torch.stack([(R[:, i] - R[:, i].mean(-1, keepdim=True)) / (R[:, i].std(-1, keepdim=True) + 1e-4) for i in range(2)], 1)
    tot = 0.3 * z[:, 0] + 0.7 * z[:, 1]
    assert (Ad - (tot - tot.mean()) / (tot.std() + 1e-4)).abs().max() < 1e-12 and abs(float(Ad.mean())) < 1e-12 and abs(float(Ad.std()) - 1) < 1e-3
    print('PASS advantage: the binary-reward estimator with the leave-one-out baseline through powerrl/advantage.py; r = 1 is RLOO; GDPO and GRPO baselines; pass@k')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='cpu')
    dev = torch.device(ap.parse_args().device)
    test_env(dev); test_model(dev); test_tree(dev); test_advantage(); print('4/4 maze tests passed')
