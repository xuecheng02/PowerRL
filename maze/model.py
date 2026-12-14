"""Decoder-only transformer over maze text + action tokens, and the GPU-vectorized rollout / scoring code shared by
the supervised initialization and RL (paper Appendix B.2).

The prompt (maze text) is identical for the M rollouts of a group, so it is encoded once
per maze and its keys/values are shared: `prefix` -> per-layer (K, V), `suffix` scores
action sequences against them (with grad, gradients flow back into the prefix), and
`gen_step` decodes one token incrementally for sampling.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import maze as mz


class Block(nn.Module):
    def __init__(self, d, nh, ff):
        super().__init__()
        self.nh = nh
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)

    def split(self, x):
        """[..., L, d] -> q, k, v each [..., nh, L, dh]"""
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        f = lambda t: t.unflatten(-1, (self.nh, -1)).transpose(-2, -3)
        return f(q), f(k), f(v)

    def finish(self, x, a):
        """a: [..., nh, L, dh]"""
        x = x + self.proj(a.transpose(-2, -3).flatten(-2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class MazeLM(nn.Module):
    def __init__(self, grid=15, d=256, nh=8, ff=1024, layers=6, max_act=64, vocab=mz.VOCAB):
        super().__init__()
        self.grid, self.d, self.nh, self.vocab = grid, d, nh, vocab
        self.lp = 1 + grid * (grid + 1) + 1                 # <TASK> rows+'\n' <SEP>
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(self.lp + max_act, d)
        self.row = nn.Embedding(grid + 1, d)                # 0 = not a grid token
        self.col = nn.Embedding(grid + 2, d)                # grid+1 = line break
        self.blocks = nn.ModuleList([Block(d, nh, ff) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        rows = torch.zeros(self.lp, dtype=torch.long)
        cols = torch.zeros(self.lp, dtype=torch.long)
        body = torch.arange(grid * (grid + 1))
        rows[1:-1] = body // (grid + 1) + 1
        cols[1:-1] = body % (grid + 1) + 1
        self.register_buffer('rows', rows, persistent=False)
        self.register_buffer('cols', cols, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def prompt(self, grid_tok):
        """grid_tok [P, G, G] long -> prompt tokens [P, lp]"""
        P, G, _ = grid_tok.shape
        body = torch.cat([grid_tok, torch.full((P, G, 1), mz.NL, device=grid_tok.device)], 2)
        head = torch.full((P, 1), mz.TASK, device=grid_tok.device)
        return torch.cat([head, body.flatten(1), torch.full((P, 1), mz.SEP, device=grid_tok.device)], 1)

    def prefix(self, prompt):
        """prompt [P, lp] -> (logits of the first action [P, V], cache [(K, V)] per layer)"""
        x = (self.tok(prompt) + self.pos.weight[:self.lp] + self.row(self.rows)
             + self.col(self.cols))
        cache = []
        for blk in self.blocks:
            q, k, v = blk.split(x)
            x = blk.finish(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))
            cache.append((k, v))
        return self.head(self.lnf(x[:, -1])), cache

    def suffix(self, acts, cache):
        """acts [P, M, T] (inputs) -> next-token logits [P, M, T, V]"""
        P, M, T = acts.shape
        x = self.tok(acts) + self.pos.weight[self.lp:self.lp + T]
        mask = torch.ones(T, self.lp + T, dtype=torch.bool, device=acts.device)
        mask[:, self.lp:] = torch.tril(mask[:, self.lp:])
        for blk, (kp, vp) in zip(self.blocks, cache):
            q, k, v = blk.split(x)                                        # [P, M, nh, T, dh]
            kk = torch.cat([kp[:, None].expand(-1, M, -1, -1, -1), k], dim=-2)
            vv = torch.cat([vp[:, None].expand(-1, M, -1, -1, -1), v], dim=-2)
            x = blk.finish(x, F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask))
        return self.head(self.lnf(x))

    def gen_buffers(self, P, M, T, like):
        dh = self.d // self.nh
        return [(like.new_zeros(P, self.nh, M, T, dh), like.new_zeros(P, self.nh, M, T, dh))
                for _ in self.blocks]

    def gen_step(self, tok, t, cache, buf):
        """tok [P, M] is the action at suffix index t -> logits of action t+1, [P, M, V]"""
        P, M = tok.shape
        dh = self.d // self.nh
        x = self.tok(tok) + self.pos.weight[self.lp + t]                  # [P, M, d]
        for blk, (kp, vp), (ks, vs) in zip(self.blocks, cache, buf):
            q, k, v = blk.qkv(blk.ln1(x)).chunk(3, dim=-1)
            f = lambda z: z.view(P, M, self.nh, dh).transpose(1, 2)       # [P, nh, M, dh]
            q, k, v = f(q), f(k), f(v)
            ks[:, :, :, t] = k
            vs[:, :, :, t] = v
            sp = q @ kp.transpose(-1, -2)                                  # [P, nh, M, lp]
            ss = (ks[:, :, :, :t + 1] @ q.unsqueeze(-1)).squeeze(-1)       # [P, nh, M, t+1]
            att = torch.softmax(torch.cat([sp, ss], -1) / math.sqrt(dh), -1)
            a = att[..., :self.lp] @ vp                                    # [P, nh, M, dh]
            a = a + (att[..., self.lp:].unsqueeze(-2) @ vs[:, :, :, :t + 1]).squeeze(-2)
            a = a.transpose(1, 2).reshape(P, M, self.d)
            x = x + blk.proj(a)
            x = x + blk.fc2(F.gelu(blk.fc1(blk.ln2(x))))
        return self.head(self.lnf(x))

    def full(self, tokens):
        """Plain causal forward over [B, lp + T] (prompt + actions); used by the unit tests."""
        T = tokens.shape[1] - self.lp
        x = self.tok(tokens) + self.pos.weight[:tokens.shape[1]]
        x = x.clone()
        x[:, :self.lp] = x[:, :self.lp] + self.row(self.rows) + self.col(self.cols)
        for blk in self.blocks:
            q, k, v = blk.split(x)
            x = blk.finish(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))
        return self.head(self.lnf(x))


def make_model(grid=15):
    """4.84M parameters on the 15 x 15 grid, 4.89M on the 19 x 19 grid (room for longer action sequences)."""
    return MazeLM(grid=grid, max_act=64 if grid <= 15 else 128)


class MazeBatch:
    """A set of mazes on the GPU. Arrays as produced by maze.build_set."""

    def __init__(self, arr, device, index=None):
        sel = (lambda a: a) if index is None else (lambda a: a[index])
        t = lambda name, dt: torch.as_tensor(sel(arr[name]), device=device).to(dt)
        self.grid = t('grid', torch.long)
        self.start, self.goal, self.key = (t(n, torch.long) for n in ('start', 'goal', 'key'))
        self.lmax = t('lmax', torch.long)
        self.traj = t('traj', torch.long) if 'traj' in arr else None
        self.excl = t('excl', torch.long) if 'excl' in arr else torch.zeros_like(self.lmax)

    def __len__(self):
        return self.grid.shape[0]

    def take(self, idx):
        out = object.__new__(MazeBatch)
        for n in ('grid', 'start', 'goal', 'key', 'lmax', 'excl'):
            setattr(out, n, getattr(self, n)[idx])
        out.traj = None if self.traj is None else self.traj[idx]
        return out


_MOVE_DELTA = torch.zeros(mz.VOCAB, 2, dtype=torch.long)
for _a, _d in mz.DELTA.items():
    _MOVE_DELTA[_a] = torch.tensor(_d)


class Env:
    """Vectorized maze dynamics for [P, M] rollouts."""

    def __init__(self, b, M):
        P, G = len(b), b.grid.shape[1]
        dev = b.grid.device
        self.G = G
        self.open = (b.grid != mz.WALL).flatten(1)                        # [P, G*G]
        self.pos = b.start[:, None, :].expand(P, M, 2).clone()
        self.goalpos, self.keypos = b.goal[:, None, :], b.key[:, None, :]
        self.lmax = b.lmax[:, None]
        z = lambda dt: torch.zeros(P, M, dtype=dt, device=dev)
        self.alive = torch.ones(P, M, dtype=torch.bool, device=dev)
        self.steps, self.bumps = z(torch.long), z(torch.long)
        self.goal, self.key = z(torch.bool), z(torch.bool)
        self.malformed, self.stopped = z(torch.bool), z(torch.bool)
        self.delta = _MOVE_DELTA.to(dev)

    def step(self, tok):
        alive = self.alive
        is_move = (tok >= mz.U) & (tok <= mz.R)
        new = self.pos + self.delta[tok]
        free = self.open.gather(1, new[..., 0] * self.G + new[..., 1])
        moved = alive & is_move & free
        self.bumps += (alive & is_move & ~free).long()
        self.pos = torch.where(moved[..., None], new, self.pos)
        self.steps += alive.long()
        self.stopped |= alive & (tok == mz.STOP)
        self.malformed |= alive & ~is_move & (tok != mz.STOP)
        self.key |= moved & (self.pos == self.keypos).all(-1)
        self.goal |= moved & (self.pos == self.goalpos).all(-1)
        self.alive = alive & is_move & ~self.goal & (self.steps < self.lmax)

    def bits(self, names):
        """[P, len(names), M] bool"""
        valid = (self.bumps == 0) & ~self.malformed
        table = dict(valid=valid, goal=self.goal, key=self.key)
        return torch.stack([table[n] for n in names], 1)


@torch.no_grad()
def rollout(model, b, M, generator=None):
    """Sample M action sequences per maze at temperature 1.
    Returns acts [P, M, T] (PAD after the end), lengths [P, M], env."""
    P = len(b)
    T = int(b.lmax.max())
    logits0, cache = model.prefix(model.prompt(b.grid))
    env = Env(b, M)
    acts = torch.zeros(P, M, T, dtype=torch.long, device=b.grid.device)
    buf = model.gen_buffers(P, M, T, logits0)
    probs = torch.softmax(logits0.float(), -1)
    tok = torch.multinomial(probs, M, replacement=True, generator=generator)
    for t in range(T):
        acts[:, :, t] = torch.where(env.alive, tok, torch.zeros_like(tok))
        env.step(tok)
        if t == T - 1 or not env.alive.any():
            break
        logits = model.gen_step(acts[:, :, t], t, cache, buf)
        tok = torch.multinomial(torch.softmax(logits.float(), -1).view(P * M, -1), 1,
                                generator=generator).view(P, M)
    return acts, env.steps.clone(), env


def score(model, b, acts, lengths):
    """Log-probabilities of sampled sequences, with grad.
    Returns logp [P, M] (summed over the sequence) and mean per-action entropy (detached)."""
    P, M, T = acts.shape
    T = int(lengths.max())
    acts = acts[:, :, :T]
    logits0, cache = model.prefix(model.prompt(b.grid))
    lp0 = F.log_softmax(logits0, -1)                                       # [P, V]
    if T > 1:
        lps = F.log_softmax(model.suffix(acts[:, :, :-1], cache), -1)      # [P, M, T-1, V]
        lp_all = torch.cat([lp0[:, None, None, :].expand(P, M, 1, -1), lps], 2)
    else:
        lp_all = lp0[:, None, None, :].expand(P, M, 1, -1)
    mask = torch.arange(T, device=acts.device) < lengths[..., None]
    tok_lp = lp_all.gather(-1, acts[..., None]).squeeze(-1) * mask
    with torch.no_grad():
        ent = (-(lp_all.exp() * lp_all).sum(-1) * mask).sum() / mask.sum()
    return tok_lp.sum(-1), ent


@torch.no_grad()
def evaluate(model, eval_set, n_samples, chunk=None, generator=None, rollout_fn=None):
    """Sample n_samples rollouts on every eval maze.
    Returns counts [n_mazes, 2**n_bits] (joint outcome pattern histogram, bit i = EVAL_BITS[i])
    and a dict of scalar behaviour statistics."""
    names = mz.EVAL_BITS
    nb = len(names)
    chunk = chunk or max(1, 8192 // n_samples)          # ~8k rollouts per chunk
    w = (2 ** torch.arange(nb, device=eval_set.grid.device))[None, :, None]
    counts, tot_len, tot_bump, tot_stop, tot_malf = [], 0, 0, 0, 0
    was_training = model.training
    model.eval()
    order = torch.argsort(eval_set.lmax)               # similar step limits share a chunk
    for s in range(0, len(eval_set), chunk):
        b = eval_set.take(order[s:s + chunk])
        _, lengths, env = (rollout_fn or rollout)(model, b, n_samples, generator)
        pat = (env.bits(names).long() * w).sum(1)                          # [P, M]
        counts.append(F.one_hot(pat, 2 ** nb).sum(1))
        tot_len += int(lengths.sum()); tot_bump += int(env.bumps.sum())
        tot_stop += int(env.stopped.sum()); tot_malf += int(env.malformed.sum())
    model.train(was_training)
    counts = torch.cat(counts)[torch.argsort(order)].cpu().numpy()
    n = len(eval_set) * n_samples
    stats = dict(mean_len=tot_len / n, bump_rate=tot_bump / max(tot_len, 1),
                 stop_rate=tot_stop / n, malformed_rate=tot_malf / n)
    return counts, stats
