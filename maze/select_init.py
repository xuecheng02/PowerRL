"""Pick a snapshot of an sft.py run as the initial policy of RL and measure its success rates.

    python maze/select_init.py --run far9 --variant far9 --target valid=0.75,goal=0.105 [--step N]

Without --step the snapshot whose logged rates are closest to --target (largest |log(p / target)| smallest) is taken.
The snapshot is re-evaluated with 1,024 samples per eval maze and written to <root>/init/<variant>.pt, with its rates in
<root>/init/<variant>.json.
"""
import argparse
import json
import math
import os
import shutil

import numpy as np
import torch

import maze as mz
from model import MazeBatch, evaluate, make_model
from sft import ROOT, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--variant', required=True, choices=list(mz.VARIANTS))
    ap.add_argument('--target', required=True, help='rates of maze.EVAL_BITS, e.g. valid=0.75,goal=0.105')
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--step', type=int, default=None)
    ap.add_argument('--min_step', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    target = {k: float(v) for k, v in (kv.split('=') for kv in args.target.split(','))}
    run_dir = os.path.join(args.root, 'sft', args.run)
    rows = [json.loads(l) for l in open(os.path.join(run_dir, 'log.jsonl'))]

    def err(r):
        return max(abs(math.log(max(r[k], 1e-9) / v)) for k, v in target.items())

    if args.step is None:
        cand = [r for r in rows if r['step'] >= args.min_step and os.path.exists(os.path.join(run_dir, f'step{r["step"]}.pt'))]
        args.step = min(cand, key=err)['step']
    dev = torch.device(args.device)
    torch.set_float32_matmul_precision('high')
    ev = MazeBatch(np.load(os.path.join(args.root, 'data', args.variant, 'eval.npz')), dev)
    model = make_model(grid=ev.grid.shape[1]).to(dev)
    src = os.path.join(run_dir, f'step{args.step}.pt')
    model.load_state_dict(torch.load(src, map_location=dev))
    counts, stats = evaluate(model, ev, 1024, generator=torch.Generator(device=dev).manual_seed(0))
    p = rates(counts, mz.EVAL_BITS)
    rel = {k: p[k] / v - 1 for k, v in target.items()}
    os.makedirs(os.path.join(args.root, 'init'), exist_ok=True)
    shutil.copy(src, os.path.join(args.root, 'init', args.variant + '.pt'))
    json.dump(dict(run=args.run, step=args.step, p=p, stats=stats, target=target, rel_err=rel),
              open(os.path.join(args.root, 'init', args.variant + '.json'), 'w'), indent=1)
    print(f'{args.variant}: step {args.step}  ' + '  '.join(f'{k} {v:.4f}' for k, v in p.items())
          + '  | relative error ' + '  '.join(f'{k} {v:+.0%}' for k, v in rel.items()))


if __name__ == '__main__':
    main()
