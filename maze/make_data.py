"""Generate maze sets under <root>/data/<variant>/ (root = $POWERRL_WORK/maze by default):

  eval          fixed held-out mazes
  sft           mazes + noisy-teacher trajectories for every plan (--n_traj per plan, noise --eps), for the initialization
  train_seed<k> --steps x --per_step fresh mazes; step t of a run takes the block [t * per_step, t * per_step + prompts),
                so every run at one seed sees the same maze sequence.

Splits use disjoint seed streams and are additionally hash-deduplicated against eval.

    python maze/make_data.py --variant far9 --what eval
    python maze/make_data.py --variant far9 --what sft
    python maze/make_data.py --variant far9 --what train --seeds 0,1,2 --steps 10000 --per_step 128
"""
import argparse
import os
import time

import numpy as np

import maze as mz

ROOT = mz.WORK


def path(root, variant, name):
    d = os.path.join(root, 'data', variant)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + '.npz')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=list(mz.VARIANTS))
    ap.add_argument('--what', required=True, choices=['eval', 'sft', 'train'])
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--seeds', type=str, default='0')
    ap.add_argument('--n_eval', type=int, default=512)
    ap.add_argument('--n_sft', type=int, default=1_000_000)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--per_step', type=int, default=128)
    ap.add_argument('--eps', type=float, default=0.03)
    ap.add_argument('--n_traj', type=int, default=4)
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--procs', type=int, default=48)
    args = ap.parse_args()

    t0 = time.time()
    if args.what == 'eval':
        arr, dup = mz.build_set(args.variant, mz.SPLIT_EVAL, args.n_eval, procs=args.procs)
        np.savez(path(args.root, args.variant, 'eval'), **arr)
        print(f'[{args.variant}] eval: {args.n_eval} mazes, {dup} duplicates dropped, {time.time() - t0:.0f}s', flush=True)
        return
    ev = set(np.load(path(args.root, args.variant, 'eval'))['hash'].tolist())
    if args.what == 'sft':
        arr, dup = mz.build_set(args.variant, mz.SPLIT_SFT, args.n_sft, n_traj=args.n_traj, eps=args.eps,
                                procs=args.procs, exclude=ev)
        arr['eps'] = np.float64(args.eps)
        np.savez(path(args.root, args.variant, 'sft' + args.tag), **arr)
        print(f'[{args.variant}] sft{args.tag}: {args.n_sft} mazes eps={args.eps}, {dup} dropped, {time.time() - t0:.0f}s', flush=True)
    else:
        for seed in [int(s) for s in args.seeds.split(',')]:
            t1 = time.time()
            arr, dup = mz.build_set(args.variant, mz.SPLIT_TRAIN + seed, args.steps * args.per_step,
                                    procs=args.procs, exclude=ev)
            arr['per_step'] = np.int64(args.per_step)
            np.savez(path(args.root, args.variant, f'train_seed{seed}' + args.tag), **arr)
            print(f'[{args.variant}] train seed {seed}: {len(arr["lmax"])} mazes, {dup} dropped, {time.time() - t1:.0f}s', flush=True)


if __name__ == '__main__':
    main()
