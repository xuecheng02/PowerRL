"""Prefix-tree inference engine for the maze policy.

The M rollouts of a maze share the prompt, and with a low-entropy policy most of them also share long
action prefixes: on a trained far9 policy only ~6% of the (rollout, step) positions are distinct prefixes.
The transformer output depends only on the prefix, so both functions below run the network once per
distinct prefix (a node of the per-maze prefix tree) instead of once per rollout position.

  rollout_tree(model, b, M, generator)   drop-in for model.rollout  (same sampling distribution; it draws one
                                         multinomial per rollout per step exactly like the reference, so with the
                                         same generator the samples agree up to float round-off)
  score_tree(model, b, acts, lengths)    drop-in for model.score    (same logp [P, M] and entropy, with grad)

The reference implementations are in model.py; tests/test_maze.py checks that both agree.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from model import Env


@torch.no_grad()
def rollout_tree(model, b, M, generator=None):
    """Nodes of one step are kept flat ([N], sorted by maze).  Keys / values of every node ever created live in an
    append-only store; a node carries the store ids of its ancestors, so nothing is copied when the tree branches.
    Attention to the prompt is done in a padded [P, W] layout (W = most nodes of any maze at this step) so the
    prompt keys / values are never gathered per node."""
    P, V, nh, d = len(b), model.vocab, model.nh, model.d
    dh, lp, L = d // nh, model.lp, len(model.blocks)
    T = int(b.lmax.max())
    dev = b.grid.device
    logits0, cache = model.prefix(model.prompt(b.grid))
    kpT = [k.transpose(-1, -2).contiguous() for k, _ in cache]            # [P, nh, dh, lp]
    env = Env(b, M)
    acts = torch.zeros(P, M, T, dtype=torch.long, device=dev)
    tok = torch.multinomial(torch.softmax(logits0.float(), -1), M, replacement=True, generator=generator)
    cap = max(4096, 4 * P * T)
    KV = logits0.new_zeros(L, cap, 2, nh, dh)                              # keys / values of every node created
    base = 0
    n_maze = torch.arange(P, device=dev)                                   # maze of each current node (roots)
    anc = torch.zeros(P, 0, dtype=torch.long, device=dev)                  # store ids of each node's ancestors
    nid = n_maze[:, None].expand(P, M).contiguous()                        # current node of each rollout
    scale = 1.0 / math.sqrt(dh)
    for t in range(T):
        acts[:, :, t] = torch.where(env.alive, tok, torch.zeros_like(tok))
        env.step(tok)
        if t == T - 1 or not env.alive.any():
            break
        alive = env.alive
        uniq, inv = torch.unique((nid * V + tok)[alive], return_inverse=True)   # visited children, sorted by maze
        par = torch.div(uniq, V, rounding_mode='floor')
        N = len(uniq)
        n_maze = n_maze[par]
        cnt = torch.bincount(n_maze, minlength=P)
        W = int(cnt.max())
        lin = n_maze * W + torch.arange(N, device=dev) - (cnt.cumsum(0) - cnt)[n_maze]   # row in the padded layout
        if base + N > cap:
            grow = max(cap, base + N - cap)
            KV = torch.cat([KV, KV.new_zeros(L, grow, 2, nh, dh)], 1)
            cap += grow
        anc = torch.cat([anc[par], torch.arange(base, base + N, device=dev)[:, None]], 1)   # [N, t + 1]
        aflat = anc.reshape(-1)
        x = model.tok(uniq % V) + model.pos.weight[lp + t]                 # [N, d]
        for l, blk in enumerate(model.blocks):
            qkv = blk.qkv(blk.ln1(x)).view(N, 3, nh, dh)
            q = qkv[:, 0]                                                  # [N, nh, dh]
            KV[l, base:base + N] = qkv[:, 1:]
            g = KV[l].index_select(0, aflat).view(N, t + 1, 2, nh, dh)     # ancestors' (and own) keys / values
            qp = q.new_zeros(P * W, nh, dh).index_copy_(0, lin, q).view(P, W, nh, dh).transpose(1, 2)
            sp = (qp @ kpT[l]).transpose(1, 2).reshape(P * W, nh, lp).index_select(0, lin)   # [N, nh, lp]
            ss = torch.einsum('nthd,nhd->nht', g[:, :, 0], q)                           # [N, nh, t + 1]
            att = torch.softmax(torch.cat([sp, ss], -1) * scale, -1)
            ap = att.new_zeros(P * W, nh, lp).index_copy_(0, lin, att[..., :lp]).view(P, W, nh, lp).transpose(1, 2)
            a = (ap @ cache[l][1]).transpose(1, 2).reshape(P * W, nh, dh).index_select(0, lin)   # [N, nh, dh]
            a = a + torch.einsum('nht,nthd->nhd', att[..., lp:], g[:, :, 1])
            x = x + blk.proj(a.reshape(N, d))
            x = x + blk.fc2(F.gelu(blk.fc1(blk.ln2(x))))
        base += N
        probs = torch.softmax(model.head(model.lnf(x)).float(), -1)        # [N, V]
        nid = torch.zeros_like(nid)
        nid[alive] = inv
        tok = torch.multinomial(probs[nid.view(-1)], 1, generator=generator).view(P, M)
    return acts, env.steps.clone(), env


def build_tree(acts, lengths, V):
    """Prefix tree of the sampled sequences.  acts [P, M, T], lengths [P, M].
    Node = a distinct non-empty prefix acts[p, m, :t] (t >= 1) that is followed by another action.
    Returns flat node arrays (maze, tok = last action of the prefix, depth t, anc [N, T]: node id of the ancestor
    at each depth 1..t, in columns 1..t) and gid [P, M, T]: the node that predicts acts[p, m, t] (t >= 1)."""
    # Built on the CPU with numpy: a per-depth torch.unique on the GPU needs several synchronizations per depth.
    P, M, T = acts.shape
    dev = acts.device
    a = acts.cpu().numpy()
    L = lengths.cpu().numpy()
    ar = np.arange(P, dtype=np.int64)[:, None]
    flat = np.arange(P * M, dtype=np.int64).reshape(P, M)
    prev = np.zeros((P, M), dtype=np.int64)                               # global id + 1 of the parent, 0 = root
    gid = np.zeros((P, M, T), dtype=np.int64)
    mz_l, tok_l, rep_l, dep_l, ntot = [], [], [], [], 0
    for t in range(1, T):
        need = L > t
        if not need.any():
            break
        base = ntot + 1
        uniq, first, inv = np.unique(((ar * base + prev) * V + a[:, :, t - 1])[need], return_index=True, return_inverse=True)
        n = len(uniq)
        mz_l.append(uniq // (base * V))
        tok_l.append(uniq % V)
        rep_l.append(flat[need][first])                                   # one rollout through the node
        dep_l.append(n)
        g = np.zeros((P, M), dtype=np.int64)
        g[need] = ntot + inv.reshape(-1)
        gid[:, :, t] = g
        prev = g + 1
        ntot += n
    if ntot == 0:
        return None
    depth = np.repeat(np.arange(1, len(dep_l) + 1, dtype=np.int64), dep_l)
    anc = gid.reshape(P * M, T)[np.concatenate(rep_l)]                    # [N, T]
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    return tt(np.concatenate(mz_l)), tt(np.concatenate(tok_l)), tt(depth), tt(anc), tt(gid)


def heavy_mask(acts, lengths, ref_frac=0.35):
    """[P] bool: mazes whose prefix tree has more than ref_frac x (number of sampled actions) nodes."""
    P, M, _ = acts.shape
    T = int(lengths.max())
    dev = acts.device
    a = acts[:, :, :T]
    # distinct prefixes per maze, counted without building the tree: hash every prefix incrementally
    h = torch.zeros(P, M, dtype=torch.long, device=dev)
    n_nodes = torch.zeros(P, dtype=torch.long, device=dev)
    for t in range(1, T):
        h = (h * 1000003 + a[:, :, t - 1] + 1) % 2305843009213693951
        hs = torch.where(lengths > t, h, torch.full_like(h, -1)).sort(1).values
        n_nodes += ((hs[:, 1:] != hs[:, :-1]) & (hs[:, 1:] >= 0)).sum(1) + (hs[:, 0] >= 0).long()
    return n_nodes.float() > ref_frac * lengths.sum(1).float()


def score_auto(model, b, acts, lengths, ref_frac=0.35, ref_chunk=8):
    """score_tree for the mazes whose rollouts share prefixes, model.score for the rest.
    A maze whose tree has more than ref_frac x (number of sampled actions) nodes gains nothing from the tree
    (early in training, when the policy is still spread out): there the per-rollout reference scorer is cheaper,
    because its attention is T x (prompt + T) per rollout instead of N x (prompt + N) per maze."""
    from model import score
    P, dev = acts.shape[0], acts.device
    heavy = heavy_mask(acts, lengths, ref_frac)
    if not heavy.any():
        return score_tree(model, b, acts, lengths)
    hi, li = heavy.nonzero().squeeze(1), (~heavy).nonzero().squeeze(1)
    parts, ents, ws = [], [], []
    for s0 in range(0, len(hi), ref_chunk):
        ix = hi[s0:s0 + ref_chunk]
        lp_, e = score(model, b.take(ix), acts[ix], lengths[ix])
        parts.append(lp_); ents.append(e); ws.append(lengths[ix].sum())
    if len(li):
        lp_, e = score_tree(model, b.take(li), acts[li], lengths[li])
        parts.append(lp_); ents.append(e); ws.append(lengths[li].sum())
    inv = torch.empty(P, dtype=torch.long, device=dev)
    inv[torch.cat([hi, li])] = torch.arange(P, device=dev)
    w = torch.stack(ws).float()
    return torch.cat(parts)[inv], (torch.stack(ents) * w).sum() / w.sum()


def score_tree(model, b, acts, lengths, groups=4):
    """Same contract as model.score: logp [P, M] (with grad) and the mean per-action entropy (detached).
    One parallel forward over the tree nodes (each attends to the prompt and its ancestors).  Mazes are sorted by
    tree size and processed in `groups` groups so a few large trees do not set the padding for all."""
    P, M, _ = acts.shape
    T = int(lengths.max())
    acts = acts[:, :, :T]
    V, lp = model.vocab, model.lp
    dev = acts.device
    logits0, cache = model.prefix(model.prompt(b.grid))
    lp0 = F.log_softmax(logits0, -1)                                       # [P, V]
    valid = torch.arange(T, device=dev) < lengths[..., None]               # [P, M, T]
    lp_first = lp0.gather(1, acts[:, :, 0])                                # [P, M]
    with torch.no_grad():
        ent0 = -(lp0.exp() * lp0).sum(-1)                                  # [P]
        ent_sum = (ent0[:, None] * valid[:, :, 0]).sum()
    tree = build_tree(acts, lengths, V) if T > 1 else None
    if tree is None:
        return lp_first * valid[:, :, 0], ent_sum / valid.sum()
    maze, tok, depth, anc, gid = tree
    ntot = len(maze)
    cnt = torch.bincount(maze, minlength=P)
    order = torch.argsort(maze, stable=True)
    loc = torch.empty_like(order)                                          # slot of each node inside its maze
    loc[order] = torch.arange(ntot, device=dev) - (cnt.cumsum(0) - cnt)[maze[order]]
    by_size = torch.argsort(cnt)
    G = groups if P >= 4 * groups else 1
    rest = torch.zeros(P, M, device=dev, dtype=lp0.dtype)
    out = []
    dcol = torch.arange(1, T, device=dev)
    for sel in by_size.tensor_split(G):
        Pg, N = len(sel), int(cnt[sel].max())
        if N == 0:
            out.append((sel, rest[sel]))
            continue
        row = torch.full((P,), -1, dtype=torch.long, device=dev)
        row[sel] = torch.arange(Pg, device=dev)
        ng = (row[maze] >= 0).nonzero().squeeze(1)                         # nodes of this group
        r, c = row[maze[ng]], loc[ng]
        tokp = torch.zeros(Pg, N, dtype=torch.long, device=dev)
        posp = torch.zeros(Pg, N, dtype=torch.long, device=dev)
        tokp[r, c], posp[r, c] = tok[ng], depth[ng] - 1
        mask = torch.zeros(Pg, N, lp + N, dtype=torch.bool, device=dev)
        mask[:, :, :lp] = True
        vd = dcol[None, :] <= depth[ng][:, None]                           # [n, T - 1] ancestor (or self) exists
        mask[r[:, None].expand_as(vd)[vd], c[:, None].expand_as(vd)[vd], lp + loc[anc[ng][:, 1:]][vd]] = True
        x = model.tok(tokp) + model.pos.weight[lp + posp]                  # [Pg, N, d]
        for blk, (kp, vp) in zip(model.blocks, cache):
            q, k, v = blk.split(x)                                         # [Pg, nh, N, dh]
            x = blk.finish(x, F.scaled_dot_product_attention(q, torch.cat([kp[sel], k], -2), torch.cat([vp[sel], v], -2),
                                                             attn_mask=mask[:, None]))
        lpn = F.log_softmax(model.head(model.lnf(x)), -1)                  # [Pg, N, V]
        node = loc[gid[sel][:, :, 1:]]                                     # [Pg, M, T - 1]
        vg = valid[sel][:, :, 1:]
        node = torch.where(vg, node, torch.zeros_like(node))
        tl = lpn.flatten(1).gather(1, (node * V + acts[sel][:, :, 1:]).flatten(1)).view(Pg, M, T - 1)
        out.append((sel, (tl * vg).sum(-1)))
        with torch.no_grad():
            entn = -(lpn.exp() * lpn).sum(-1)                              # [Pg, N]
            ent_sum = ent_sum + (entn.gather(1, node.flatten(1)).view(Pg, M, T - 1) * vg).sum()
    inv = torch.empty_like(by_size)
    inv[torch.cat([s for s, _ in out])] = torch.arange(P, device=dev)
    logp = lp_first * valid[:, :, 0] + torch.cat([x for _, x in out])[inv]
    return logp, ent_sum / valid.sum()
