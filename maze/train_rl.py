"""One RL run on the maze task (paper Appendix B.2): pure on-policy, one optimizer step per batch, no ratio clipping,
KL or entropy term. The advantage is the PowerRL estimator of powerrl/advantage.py (eq. 9 with the leave-one-out
baseline); r = 1 is RLOO. --method gdpo / grpo run the baselines of maze/baselines.py in the same loop.

    loss = -(1 / (P G)) sum_x sum_j A_j sum_t log pi(a_jt | .)      P prompts x G rollouts per step

Evaluation is two-level: a light one (--eval_samples per maze) every --eval_every steps for the learning curves, and a
full one (--full_samples per maze) every --full_every steps and at the end for pass@k.

Outputs in --out: args.json, log.jsonl (one record per step; eval fields on eval steps), evals.npz (per-maze
outcome-pattern counts of every evaluation, enough to recompute any pass@k afterwards), state.pt (resumable checkpoint;
holds the final weights), DONE. With --resume a run continues from state.pt.

    python maze/train_rl.py --variant far9 --r 0.5 --lam 0.5,0.5 --G 32 --rollouts 4096 --lr 1e-4 --steps 10000 \
        --full_every 500 --engine tree --seed 0 --out $POWERRL_WORK/maze/runs/far9_r0.5_s0
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

import maze as mz
from baselines import gdpo_advantage, grpo_advantage
from model import MazeBatch, evaluate, make_model, rollout, score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root: the shared estimator
from powerrl.advantage import powerrl_weights  # noqa: E402


def powerrl_advantage(R, lam, r):
    """R [P, N, G] binary rewards of N objectives, lam [N] -> advantages [P, G] (float64, on the CPU)."""
    omega, beta = powerrl_weights(R.permute(0, 2, 1).double().cpu(), r, 'loo')       # [P, G, N]
    return ((omega - beta) * lam.double().cpu()).sum(-1)


def pass_at_k(c, n, k):
    """Unbiased pass@k from c successes in n samples (per maze), averaged over mazes (Chen et al., 2021)."""
    c = np.asarray(c, dtype=np.float64)
    lg = np.vectorize(math.lgamma)
    with np.errstate(invalid='ignore'):
        log_fail = lg(n - c + 1) - lg(np.maximum(n - c - k, 0) + 1) - lg(n + 1) + lg(n - k + 1)
    return float(np.where(n - c >= k, 1 - np.exp(log_fail), 1.0).mean())


def eval_metrics(counts, lam, n, passk, excl=None):
    """Scalar metrics from pattern counts [n_mazes, 2**bits]. With `excl` (per-maze 0/1 flag of the conflict variants:
    1 = no rollout can get both rewards) the pass@1 metrics are also reported on the two subsets."""
    names, obj = mz.EVAL_BITS, mz.OBJECTIVES
    pat = np.arange(counts.shape[1])
    has = {nm: (pat >> i) & 1 == 1 for i, nm in enumerate(names)}
    per_maze = {nm: counts[:, has[nm]].sum(1) for nm in names}
    per_maze['all'] = counts[:, np.all([has[nm] for nm in obj], 0)].sum(1)
    out = {f'eval/{nm}': float(c.sum() / (n * len(c))) for nm, c in per_maze.items()}
    if excl is not None and excl.any() and not excl.all():
        for tag, sel in (('comp', excl == 0), ('excl', excl == 1)):
            for nm, c in per_maze.items():
                out[f'eval_{tag}/{nm}'] = float(c[sel].sum() / (n * sel.sum()))
    out['eval/weighted'] = float(sum(l * out[f'eval/{nm}'] for l, nm in zip(lam, obj)))
    if passk:
        ks = [2 ** i for i in range(1, int(math.log2(n)) + 1)]
        out['passk'] = {nm: [pass_at_k(per_maze[nm], n, k) for k in ks] for nm in obj + ['all']}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=list(mz.VARIANTS))
    ap.add_argument('--root', default=mz.WORK, help='holds data/<variant>/ and init/')
    ap.add_argument('--init', default=None, help='initial policy (default <root>/init/<variant>.pt; conflict<q> uses base.pt)')
    ap.add_argument('--method', default='powerrl', choices=['powerrl', 'gdpo', 'grpo'])
    ap.add_argument('--r', type=float, default=0.5, help='exponent of the PowerRL objective (r = 1 is RLOO)')
    ap.add_argument('--lam', type=str, default='0.5,0.5', help='weights of (goal, key)')
    ap.add_argument('--G', type=int, default=32, help='rollouts per maze')
    ap.add_argument('--rollouts', type=int, default=4096, help='rollouts per step = prompts x G')
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train_tag', type=str, default='', help='training mazes from data/<variant>/train_seed<seed><tag>.npz')
    ap.add_argument('--eval_every', type=int, default=100)
    ap.add_argument('--eval_samples', type=int, default=128)
    ap.add_argument('--full_every', type=int, default=500)
    ap.add_argument('--full_samples', type=int, default=1024)
    ap.add_argument('--eval_chunk_rollouts', type=int, default=8192, help='rollouts per eval chunk; smaller lowers peak memory')
    ap.add_argument('--ckpt_every', type=int, default=1000)
    ap.add_argument('--score_chunk', type=int, default=256, help='rollouts per backward chunk')
    ap.add_argument('--max_grad_norm', type=float, default=1.0)
    ap.add_argument('--tree_chunk', type=int, default=64, help='engine tree: mazes per backward chunk on the tree path')
    ap.add_argument('--engine', default='ref', choices=['ref', 'tree'],
                    help="'tree' = prefix-tree rollout / scoring (fast.py): same samples and gradients up to float round-off")
    ap.add_argument('--out', required=True)
    ap.add_argument('--wandb', type=str, default='', help='wandb project (empty: no wandb)')
    ap.add_argument('--resume', action='store_true', help='continue from <out>/state.pt if present')
    ap.add_argument('--device', type=str, default='cuda:0')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.engine == 'tree':
        import fast
        # Sampling through the tree only where the reference is GPU-bound (many samples per maze at evaluation, at least
        # 4096 rollouts per training step). Scoring: mazes whose rollouts share prefixes go through the tree in large
        # chunks, the others through the reference scorer in small chunks (see the training loop).
        roll = lambda model, b, G, g=None: (fast.rollout_tree if G >= 512 else rollout)(model, b, G, g)  # noqa: E731
        roll_train = fast.rollout_tree if args.rollouts >= 4096 else rollout
    else:
        roll, roll_train = rollout, rollout
    torch.set_float32_matmul_precision('high')
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, 'args.json'), 'w'), indent=1)

    d = os.path.join(args.root, 'data', args.variant)
    # training mazes stay on the CPU; one block is moved per step
    with np.load(os.path.join(d, f'train_seed{args.seed}{args.train_tag}.npz')) as z:
        train = {k: z[k] for k in ('grid', 'start', 'goal', 'key', 'lmax')}
        per_step = int(z['per_step'])
    P, G = args.rollouts // args.G, args.G
    stride = max(per_step, P)                         # non-overlapping blocks of mazes, one per step
    assert len(train['lmax']) >= args.steps * stride, (len(train['lmax']), args.steps, stride)
    eval_set = MazeBatch(np.load(os.path.join(d, 'eval.npz')), dev)
    eval_excl = eval_set.excl.cpu().numpy()
    obj = mz.OBJECTIVES
    lam = torch.tensor([float(x) for x in args.lam.split(',')], dtype=torch.float64)
    assert len(lam) == len(obj), (obj, args.lam)
    lam = lam / lam.sum()

    init = args.init or os.path.join(args.root, 'init', ('base' if args.variant.startswith('conflict') else args.variant) + '.pt')
    model = make_model(grid=eval_set.grid.shape[1]).to(dev)
    model.load_state_dict(torch.load(init, map_location=dev))
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.99))
    gen = torch.Generator(device=dev).manual_seed(1_000_003 * args.seed + 17)

    start, wandb_id = 0, None
    ev = dict(light_counts=[], light_steps=[], full_counts=[], full_steps=[])
    state_path = os.path.join(args.out, 'state.pt')
    log_path = os.path.join(args.out, 'log.jsonl')
    if args.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        gen.set_state(st['gen'])
        start, ev, wandb_id = st['step'], st['ev'], st.get('wandb_id')
        keep = [l for l in open(log_path) if json.loads(l)['step'] < start]
        open(log_path, 'w').writelines(keep)
        print(f'resumed at step {start}', flush=True)
    else:
        open(log_path, 'w').close()

    run = None
    if args.wandb:
        try:
            import wandb
            run = wandb.init(project=args.wandb, id=wandb_id, resume='allow', name=os.path.basename(os.path.normpath(args.out)),
                             config=dict(vars(args), lam_used=lam.tolist(), objectives=obj))
            wandb_id = run.id
        except Exception as e:                       # logging must never kill a run
            print(f'wandb disabled: {e!r}', flush=True)

    def save_state(step):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                        step=step, ev=ev, wandb_id=wandb_id), state_path + '.tmp')
        os.replace(state_path + '.tmp', state_path)

    def do_eval(step, rec):
        full = step % args.full_every == 0 or step == args.steps
        n = args.full_samples if full else args.eval_samples
        g_ev = torch.Generator(device=dev).manual_seed(7_000_000 + step)
        ecr = args.eval_chunk_rollouts
        if args.engine == 'tree' and n >= 512:
            ecr = max(ecr, 8192)                         # the tree sampler needs few, large chunks to pay off
        counts, stats = evaluate(model, eval_set, n, chunk=max(1, ecr // n), generator=g_ev, rollout_fn=roll)
        kind = 'full' if full else 'light'
        if step not in ev[kind + '_steps']:
            ev[kind + '_counts'].append(counts.astype(np.int32))
            ev[kind + '_steps'].append(step)
        np.savez(os.path.join(args.out, 'evals.npz'), bits=np.array(mz.EVAL_BITS), excl=eval_excl,
                 light_n=args.eval_samples, full_n=args.full_samples, **{k: np.array(v) for k, v in ev.items()})
        rec.update(eval_metrics(counts, lam.tolist(), n, passk=full, excl=eval_excl))
        rec.update({f'eval/{k}': v for k, v in stats.items()})
        rec['eval/n_samples'] = n
        msg = ' '.join(f'{k[5:]} {v:.3f}' for k, v in rec.items() if k.startswith('eval/') and isinstance(v, float))
        print(f'[{step:5d}] {msg} ({time.time() - t0:.0f}s)', flush=True)

    log = open(log_path, 'a')
    t0 = time.time()
    status = 'ok'
    for step in range(start, args.steps + 1):
        rec = dict(step=step)
        if step % args.eval_every == 0 or step == args.steps:
            do_eval(step, rec)
        if step == args.steps:
            log.write(json.dumps(rec) + '\n'); log.flush()
            if run is not None:
                run.log({k: v for k, v in rec.items() if k != 'passk'}, step=step)
            break
        if step > start and step % args.ckpt_every == 0:
            save_state(step)

        b = MazeBatch(train, dev, index=slice(step * stride, step * stride + P))
        acts, lengths, env = roll_train(model, b, G, gen)
        R = env.bits(obj).double()                                         # [P, N, G]
        if args.method == 'powerrl':
            A = powerrl_advantage(R, lam, args.r)                           # [P, G]
        else:
            A = (gdpo_advantage if args.method == 'gdpo' else grpo_advantage)(R, lam)
        A = A.float().to(dev)

        cp = max(1, args.score_chunk // G)
        opt.zero_grad(set_to_none=True)
        loss, ent = 0.0, 0.0
        if args.engine == 'tree':
            heavy = fast.heavy_mask(acts, lengths)
            hi, li = heavy.nonzero().squeeze(1), (~heavy).nonzero().squeeze(1)
            chunks = [(hi[s:s + cp], score) for s in range(0, len(hi), cp)] + \
                     [(li[s:s + args.tree_chunk], fast.score_tree) for s in range(0, len(li), args.tree_chunk)]
            rec['tree_frac'] = len(li) / P
        else:
            chunks = [(slice(s, s + cp), score) for s in range(0, P, cp)]
        for sl, fn in chunks:
            logp, e = fn(model, b.take(sl), acts[sl], lengths[sl])
            part = -(A[sl] * logp).sum() / (P * G)
            part.backward()
            loss += part.item(); ent += e.item() * logp.shape[0] / P
        if not math.isfinite(loss):
            status = f'diverged at step {step}'
            print(status, flush=True)
            break
        gn = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
        opt.step()

        K = R.sum(-1)
        rec.update(loss=loss, grad_norm=gn, entropy=ent, mean_len=float(lengths.float().mean()),
                   bump_rate=float(env.bumps.sum() / lengths.sum()), stop_rate=float(env.stopped.float().mean()),
                   malformed_rate=float(env.malformed.float().mean()), adv_abs=float(A.abs().mean()), t=time.time() - t0,
                   mem_gb=torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == 'cuda' else 0.0)
        for i, nm in enumerate(obj):
            rec[f'train/{nm}'] = float(R[:, i].mean())
            rec[f'K0/{nm}'] = float((K[:, i] == 0).double().mean())      # groups without a success
            rec[f'KG/{nm}'] = float((K[:, i] == G).double().mean())      # groups where every rollout succeeds
        rec['train/all'] = float(R.prod(1).mean())

        log.write(json.dumps(rec) + '\n'); log.flush()
        if run is not None:
            run.log({k: v for k, v in rec.items() if k != 'passk'}, step=step)
        if step % 100 == 0:
            tr = ' '.join(f'{nm} {rec[f"train/{nm}"]:.3f}' for nm in obj)
            print(f'  step {step} loss {loss:.4f} |g| {gn:.3f} H {ent:.3f} train {tr} ({time.time() - t0:.0f}s)', flush=True)

    log.close()
    if status == 'ok':
        save_state(args.steps)                       # the final weights are state.pt['model']
    if run is not None:
        run.summary['status'] = status
        run.finish()
    json.dump(dict(status=status, steps=args.steps), open(os.path.join(args.out, 'DONE'), 'w'))
    print(f'finished: {status} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
