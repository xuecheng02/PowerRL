"""Supervised initialization on noisy-teacher trajectories (paper Appendix B.2 and C.5).

Each batch is P mazes x m teacher trajectories; the plan of every trajectory is drawn independently from --plans
(a mixture over maze.PLANS, e.g. "goal=0.105,key=0.001,decoy=0.894"). Every --eval_every steps the sampling policy is
evaluated on the eval mazes and a snapshot is written, so select_init.py can pick the snapshot whose success rates
match the intended initial rates (goal moderately hard, key rare).

    python maze/sft.py --variant far9 --name far9 --plans goal=0.105,key=0.001,decoy=0.894 --steps 12000
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import maze as mz
from model import MazeBatch, evaluate, make_model, score

ROOT = mz.WORK


def rates(counts, names):
    """pass@1 of every eval bit from outcome-pattern counts."""
    tot = counts.sum()
    pat = np.arange(counts.shape[1])
    return {n: float(counts[:, (pat >> i) & 1 == 1].sum() / tot) for i, n in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=list(mz.VARIANTS))
    ap.add_argument('--name', required=True)
    ap.add_argument('--plans', type=str, required=True, help='plan mixture, e.g. goal=0.9,key=0.1')
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--init', type=str, default=None, help='warm-start from a state dict')
    ap.add_argument('--data_tag', type=str, default='')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--n_prompts', type=int, default=256)
    ap.add_argument('--n_traj', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--eval_every', type=int, default=250)
    ap.add_argument('--eval_samples', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', type=str, default='cuda:0')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    dev = torch.device(args.device)
    out_dir = os.path.join(args.root, 'sft', args.name)
    os.makedirs(out_dir, exist_ok=True)

    d = os.path.join(args.root, 'data', args.variant)
    sft = np.load(os.path.join(d, f'sft{args.data_tag}.npz'))
    data = MazeBatch(sft, dev)
    eval_set = MazeBatch(np.load(os.path.join(d, 'eval.npz')), dev)
    n, n_plans, n_stored = data.traj.shape[:3]
    assert n_plans == len(mz.PLANS)
    mix = {k: float(v) for k, v in (kv.split('=') for kv in args.plans.split(','))}
    plan_p = torch.tensor([mix.get(p, 0.0) for p in mz.PLANS], device=dev)
    assert abs(plan_p.sum().item() - 1) < 1e-6 and set(mix) <= set(mz.PLANS), mix
    print(f'[{args.name}] {n} mazes, plans {mix}, teacher eps={float(sft["eps"])}', flush=True)

    model = make_model(grid=data.grid.shape[1]).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev))
    print(f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    log = open(os.path.join(out_dir, 'log.jsonl'), 'w')
    json.dump(vars(args), open(os.path.join(out_dir, 'args.json'), 'w'))
    P, m = args.n_prompts, args.n_traj
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            counts, stats = evaluate(model, eval_set, args.eval_samples, generator=gen)
            rec = dict(step=step, t=time.time() - t0, **rates(counts, mz.EVAL_BITS), **stats)
            log.write(json.dumps(rec) + '\n'); log.flush()
            torch.save(model.state_dict(), os.path.join(out_dir, f'step{step}.pt'))
            print(json.dumps(rec), flush=True)
        if step == args.steps:
            break
        idx = torch.randint(0, n, (P,), device=dev, generator=gen)
        b = data.take(idx)
        plan = torch.multinomial(plan_p, P * m, replacement=True, generator=gen).view(P, m)
        which = torch.randint(0, n_stored, (P, m), device=dev, generator=gen)
        acts = b.traj[torch.arange(P, device=dev)[:, None], plan, which]              # [P, m, TCAP]
        lengths = (acts != mz.PAD).sum(-1)
        for g in opt.param_groups:
            g['lr'] = args.lr * min(1.0, (step + 1) / args.warmup)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            logp, _ = score(model, b, acts, lengths)
        loss = -logp.float().sum() / lengths.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f'[{args.name}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
