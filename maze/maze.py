"""Text mazes of the maze-navigation testbed (paper Appendix B.2).

A maze with c x c cells is a (2c+1) x (2c+1) token grid: cells sit at odd (row, col), passages between them at mixed
parity, everything else (including the border) is wall. One action moves one *token*; all distances and step budgets
below are in token steps. S, G and K may sit on any open token (cell or passage).

A rollout has two binary rewards: `goal` (it reaches G, which ends the episode) and `key` (it visits K on the way). The
key needs a detour off the S -> G route. Reaching G ends the episode, so the S -> K leg must not run through G:
d_ng(S, K) below is the S -> K distance with G blocked.

Variants
  base          7 x 7 cells, 10% of the remaining inner walls opened, detour of 6-12 steps, budget = shortest S -> K -> G
                route + 4. Used for the supervised initialization of the conflict experiment.
  conflict<q>   the base maze with a fixed budget d(S, G) + 12. The detour of the key is 6-8 steps (both rewards fit in
                the budget) or, on a fraction q of the mazes, 14-20 steps (no rollout can get both). The policy can read
                which case it is from the maze text.
  far9          9 x 9 cells without loops, a key at least as far from S as G with a detour of 16-28 steps, budget =
                shortest S -> K -> G route + 2. Used for the study of the exponent r.
"""
import hashlib
import os
from collections import deque
from multiprocessing import Pool

import numpy as np

# Token ids are fixed: a trained policy depends on them. Ids marked <unused*> are reserved and never appear in a prompt.
TOKENS = ['<PAD>', '#', '.', 'S', 'G', '<unused5>', '<unused6>', 'K', '\n',
          '<unused9>', '<TASK>', '<unused11>', '<unused12>', '<SEP>', 'U', 'D', 'L', 'R', '<STOP>']
PAD, WALL, OPEN, S_, G_, K_, NL, TASK, SEP, U, D, L, R, STOP = 0, 1, 2, 3, 4, 7, 8, 10, 13, 14, 15, 16, 17, 18
VOCAB = len(TOKENS)
MOVES = (U, D, L, R)
DELTA = {U: (-1, 0), D: (1, 0), L: (0, -1), R: (0, 1)}
INF = 10 ** 6
# data, initializations and runs live under $POWERRL_WORK/maze (env/local.sh), or under maze/work without it
WORK = (os.path.join(os.environ['POWERRL_WORK'], 'maze') if os.environ.get('POWERRL_WORK')
        else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
TCAP = 96                      # padded length of stored teacher trajectories

# variant -> (family, placement arguments, cells, eta)
VARIANTS = {'base': ('base', {}, 7, 0.1),
            'far9': ('far', dict(g=(18, 30), det=(16, 28), slack=2), 9, 0.0)}
for _q in ('0.1', '0.3', '0.5', '1.0'):
    VARIANTS[f'conflict{_q}'] = ('conflict', dict(q=float(_q), slack=12, comp=(6, 8), excl=(14, 20)), 7, 0.1)
# Seed stream of every variant. A maze is a deterministic function of (stream, split, index): do not renumber.
STREAM = {'base': 1, 'conflict0.1': 11, 'conflict0.3': 12, 'conflict0.5': 13, 'conflict1.0': 14, 'far9': 15}
SPLIT_EVAL, SPLIT_SFT, SPLIT_TRAIN = 0, 1, 2        # train split id = SPLIT_TRAIN + seed

OBJECTIVES = ['goal', 'key']                 # rewards optimized by RL
EVAL_BITS = ['goal', 'key', 'valid']         # outcome bits recorded at evaluation (valid = no wall bump, no malformed action)
# teacher plans of the supervised initialization; 'decoy' walks to an unmarked random token and emits <STOP> there
PLANS = ['goal', 'key', 'decoy']


def gen_grid(cells, eta, rng):
    """Perfect maze by randomized DFS, then open a fraction eta of the remaining inner walls."""
    g = 2 * cells + 1
    open_ = np.zeros((g, g), dtype=bool)
    open_[1::2, 1::2] = True
    seen = np.zeros((cells, cells), dtype=bool)
    r, c = int(rng.integers(cells)), int(rng.integers(cells))
    seen[r, c] = True
    stack = [(r, c)]
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while stack:
        r, c = stack[-1]
        cand = [(dr, dc) for dr, dc in dirs
                if 0 <= r + dr < cells and 0 <= c + dc < cells and not seen[r + dr, c + dc]]
        if not cand:
            stack.pop()
            continue
        dr, dc = cand[int(rng.integers(len(cand)))]
        open_[2 * r + 1 + dr, 2 * c + 1 + dc] = True
        seen[r + dr, c + dc] = True
        stack.append((r + dr, c + dc))
    closed = [(rr, cc) for rr in range(1, g - 1) for cc in range(1, g - 1)
              if (rr + cc) % 2 == 1 and not open_[rr, cc]]
    k = int(round(eta * len(closed)))
    for i in rng.permutation(len(closed))[:k]:
        open_[closed[i]] = True
    return open_


def bfs(open_, src, block=None):
    """Token-step distances from src; `block` is a token treated as a wall."""
    dist = np.full(open_.shape, INF, dtype=np.int32)
    if src == block:
        return dist
    dist[src] = 0
    dq = deque([src])
    while dq:
        r, c = dq.popleft()
        d = dist[r, c] + 1
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if open_[nr, nc] and dist[nr, nc] == INF and (nr, nc) != block:
                dist[nr, nc] = d
                dq.append((nr, nc))
    return dist


def bfs_multi(open_, src, blocks):
    o = open_.copy()
    for b in blocks:
        o[b] = False
    o[src] = True
    return bfs(o, src)


def _pick(mask, rng):
    cand = np.argwhere(mask)
    if len(cand) == 0:
        return None
    r, c = cand[int(rng.integers(len(cand)))]
    return int(r), int(c)


def _place(open_, family, kw, rng):
    """Returns dict(start, goal, key, lmax, excl, aux, maps) or None if the grid admits no placement."""
    s = _pick(open_, rng)
    d_s = bfs(open_, s)
    glo, ghi = kw['g'] if family == 'far' else (14, 22)
    g = _pick((d_s >= glo) & (d_s <= ghi), rng)
    if g is None:
        return None
    d_g = bfs(open_, g)
    d_s_ng = bfs(open_, s, block=g)                       # S -> . without touching G
    detour = d_s_ng.astype(np.int64) + d_g - int(d_s[g])
    excl = 0
    if family == 'conflict':
        excl = int(rng.random() < kw['q'])
        lo, hi = kw['excl'] if excl else kw['comp']
        lmax = int(d_s[g]) + kw['slack']
        ok = open_ & (d_s_ng < INF) & (detour >= lo) & (detour <= hi) & (d_s_ng <= lmax)
    elif family == 'far':                                 # far key with a long detour
        lo, hi = kw['det']
        ok = open_ & (d_s_ng < INF) & (detour >= lo) & (detour <= hi) & (d_s_ng >= int(d_s[g]))
    else:
        ok = open_ & (d_s_ng < INF) & (detour >= 6) & (detour <= 12)
    ok[s] = False
    ok[g] = False
    k = _pick(ok, rng)
    if k is None:
        return None
    tot = int(d_s_ng[k]) + int(d_g[k])
    if family == 'base':
        lmax = tot + 4
    elif family == 'far':
        lmax = tot + kw['slack']
    to_g_nk = bfs(open_, g, block=k)
    return dict(start=s, goal=g, key=k, lmax=lmax, excl=excl,
                aux=(int(d_s[g]), int(d_s_ng[k]), int(d_g[k])),
                maps=dict(to_g=d_g, to_k_ng=bfs(open_, k, block=g),
                          to_g_nk=to_g_nk if to_g_nk[s] < INF else d_g))


def teacher(open_, start, stages, fallback, goal, lmax, eps, rng):
    """Noisy executor of a plan.

    stages: [(distance map, sub-goal)]; follow a shortest path to each sub-goal in turn. With probability eps a step is
    a uniformly random move instead (it may bump into a wall). Stops on G or after lmax actions. If the last sub-goal
    is not G (decoy plan) the teacher emits <STOP> on reaching it."""
    pos, acts, si = start, [], 0
    while len(acts) < lmax:
        dist, tgt = stages[si]
        if dist[pos] >= INF:
            dist = fallback
        if rng.random() < eps:
            a = MOVES[int(rng.integers(4))]
        else:
            best = [m for m in MOVES
                    if dist[pos[0] + DELTA[m][0], pos[1] + DELTA[m][1]] == dist[pos] - 1]
            if not best:
                best = [m for m in MOVES if open_[pos[0] + DELTA[m][0], pos[1] + DELTA[m][1]]]
            a = best[int(rng.integers(len(best)))]
        acts.append(a)
        nxt = (pos[0] + DELTA[a][0], pos[1] + DELTA[a][1])
        if open_[nxt]:
            pos = nxt
            if pos == goal:
                break
            if pos == tgt:
                si += 1
                if si == len(stages):
                    if len(acts) < lmax:
                        acts.append(STOP)
                    break
    return acts


def decoy_stages(open_, p, rng):
    """A random unmarked token at a goal-like distance, reached without touching G or K."""
    blocks = (p['goal'], p['key'])
    d_s = bfs_multi(open_, p['start'], blocks)
    ok = (d_s >= 6) & (d_s <= p['lmax'] - 3)
    d = _pick(ok, rng)
    if d is None:
        d = _pick((d_s >= 1) & (d_s < INF), rng)
    return [(bfs_multi(open_, d, blocks), d)], bfs(open_, d)


def plan_stages(plan, p):
    m = p['maps']
    if plan == 'goal':
        return [(m['to_g_nk'], p['goal'])], m['to_g']
    if plan == 'key':
        return [(m['to_k_ng'], p['key']), (m['to_g'], p['goal'])], m['to_g']
    raise ValueError(plan)


def make_maze(variant, split, index, n_traj=0, eps=0.0):
    """Deterministic in (variant, split, index). Returns a flat record."""
    family, kw, cells, eta = VARIANTS[variant]
    rng = np.random.default_rng([STREAM[variant], split, index])
    while True:
        open_ = gen_grid(cells, eta, rng)
        p = _place(open_, family, kw, rng)
        if p is not None:
            break
    grid = np.where(open_, OPEN, WALL).astype(np.uint8)
    grid[p['start']], grid[p['goal']], grid[p['key']] = S_, G_, K_
    rec = dict(grid=grid, start=p['start'], goal=p['goal'], key=p['key'], lmax=p['lmax'], aux=p['aux'], excl=p['excl'])
    if n_traj:
        traj = np.zeros((len(PLANS), n_traj, TCAP), dtype=np.uint8)
        for pi, plan in enumerate(PLANS):
            for j in range(n_traj):
                stages, fb = decoy_stages(open_, p, rng) if plan == 'decoy' else plan_stages(plan, p)
                acts = teacher(open_, p['start'], stages, fb, p['goal'], p['lmax'], eps, rng)
                traj[pi, j, :len(acts)] = acts
        rec['traj'] = traj
    return rec


def _worker(args):
    return make_maze(*args)


def maze_hash(grid, lmax):
    return int.from_bytes(hashlib.blake2b(grid.tobytes() + bytes([lmax % 256]),
                                          digest_size=8).digest(), 'little') >> 1


def build_set(variant, split, n, n_traj=0, eps=0.0, procs=48, exclude=None):
    """n distinct mazes (hash-deduplicated, also against `exclude`), stacked into arrays."""
    exclude = set() if exclude is None else set(exclude)
    out, seen, nxt, dup = [], set(), 0, 0
    with Pool(procs) as pool:
        while len(out) < n:
            need = n - len(out)
            jobs = [(variant, split, i, n_traj, eps) for i in range(nxt, nxt + need)]
            nxt += need
            for rec in pool.imap(_worker, jobs, chunksize=256):
                h = maze_hash(rec['grid'], rec['lmax'])
                if h in seen or h in exclude:
                    dup += 1
                    continue
                seen.add(h)
                rec['hash'] = h
                out.append(rec)
    arr = dict(grid=np.stack([r['grid'] for r in out]),
               start=np.array([r['start'] for r in out], dtype=np.int16),
               goal=np.array([r['goal'] for r in out], dtype=np.int16),
               key=np.array([r['key'] for r in out], dtype=np.int16),
               lmax=np.array([r['lmax'] for r in out], dtype=np.int16),
               aux=np.array([r['aux'] for r in out], dtype=np.int16),
               hash=np.array([r['hash'] for r in out], dtype=np.int64),
               excl=np.array([r['excl'] for r in out], dtype=np.int8))
    if n_traj:
        arr['traj'] = np.stack([r['traj'] for r in out])
    return arr, dup


def render(grid):
    return '\n'.join(''.join(TOKENS[t] for t in row) for row in grid)


def simulate(grid, start, goal, key, lmax, acts):
    """Slow reference dynamics used by the unit tests.
    Returns dict(goal, key, bumps, malformed, stopped, steps)."""
    pos = tuple(start)
    out = dict(goal=False, key=False, bumps=0, malformed=False, stopped=False, steps=0)
    for a in acts:
        out['steps'] += 1
        if a == STOP:
            out['stopped'] = True
            break
        if a not in DELTA:
            out['malformed'] = True
            break
        nxt = (pos[0] + DELTA[a][0], pos[1] + DELTA[a][1])
        if grid[nxt] == WALL:
            out['bumps'] += 1
        else:
            pos = nxt
            if pos == tuple(key):
                out['key'] = True
            if pos == tuple(goal):
                out['goal'] = True
                break
        if out['steps'] >= lmax:
            break
    return out
