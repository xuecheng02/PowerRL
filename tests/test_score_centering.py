"""Score centering tests (powerrl/score_centering): the PPO-clip weight, the drift it removes, the chunked correction against
plain autograd, the vLLM top-k conversion, the per-micro-batch term and the config checks. No verl needed.
    python tests/test_score_centering.py      or     python -m pytest tests/ -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from powerrl.score_centering import (BATCH_KEY, SamplerTopK, ScoreCenteringConfig, TopKCollector, build_term,  # noqa: E402
                                     centering_coefficients, head_correction, ppo_clip_weight, topk_from_vllm_logprobs)

CFG = ScoreCenteringConfig(center=True, topk=4, eps=1e-6, chunk_size=3, clip_low=0.2, clip_high=0.28, clip_c=3.0)
D = torch.float64


def _verl_ppo_clip(log_prob, old_log_prob, adv, cfg):
    """Per-token loss of verl's compute_policy_loss_vanilla (core_algos.py)."""
    ratio = torch.exp(torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0))
    l1 = -adv * ratio
    l2 = -adv * torch.clamp(ratio, 1 - cfg.clip_low, 1 + cfg.clip_high)
    c1 = torch.maximum(l1, l2)
    c2 = torch.min(-adv * cfg.clip_c, c1)
    return torch.where(adv < 0, c2, c1)


# ---------------------------------------------------------------- 1. the weight is the gradient weight of verl's PPO-clip loss
def test_weight_is_ppo_clip_gradient():
    g = torch.Generator().manual_seed(0)
    old = torch.randn(4000, generator=g, dtype=D) * 0.1 - 1.0
    logp = (old + torch.randn(4000, generator=g, dtype=D) * 0.6).requires_grad_(True)   # ratios from ~0.2 to ~5
    adv = torch.randn(4000, generator=g, dtype=D)
    _verl_ppo_clip(logp, old, adv, CFG).sum().backward()
    ratio = torch.exp(logp.detach() - old)
    w, band = ppo_clip_weight(ratio, adv >= 0, CFG.clip_low, CFG.clip_high, CFG.clip_c)
    assert torch.allclose(logp.grad, -adv * w, atol=1e-12)
    assert 0.2 < float(band.float().mean()) < 0.9                                        # both branches of the band are exercised


# ---------------------------------------------------------------- 2. the centered update has no drift; the PPO-clip update does
def _expected_grad(theta, q, adv, centered):
    """d/d theta of E_{y ~ q}[loss(y)] at one prefix: vocabulary V, head = the V - 1 most likely sampler tokens (exact tail)."""
    V = theta.shape[0]
    head = torch.argsort(q, descending=True)[: V - 1]
    total = torch.zeros_like(theta)
    for y in range(V):
        th = theta.clone().requires_grad_(True)
        logp = torch.log_softmax(th, 0)
        a = torch.tensor([adv], dtype=D)
        loss = _verl_ppo_clip(logp[y:y + 1], q[y:y + 1].log(), a, CFG).sum()
        if centered:
            corr, _ = head_correction(th[None], torch.tensor([0]), head[None], q[head].log()[None], a, CFG)
            loss = loss + (a * corr).sum()
        loss.backward()
        total += q[y] * th.grad
    return total


def test_drift_removed():
    """Inside the clip band the PPO-clip weight is the importance ratio, which has no drift, and the correction is zero.
    Once the clip is active for some token the update drifts under a constant advantage, and the centered update does not."""
    g = torch.Generator().manual_seed(1)
    seen = {True: 0, False: 0}
    for trial in range(8):
        theta = torch.randn(6, generator=g, dtype=D)
        q = torch.softmax(theta + torch.randn(6, generator=g, dtype=D) * (0.05 if trial < 3 else 0.5), 0)   # mild / strong mismatch
        ratio = torch.softmax(theta, 0) / q
        for adv in (1.0, -1.0, 0.37):
            _, band = ppo_clip_weight(ratio, torch.tensor(adv >= 0), CFG.clip_low, CFG.clip_high, CFG.clip_c)
            clipped = not bool(band.all()); seen[clipped] += 1
            plain = _expected_grad(theta, q, adv, centered=False)
            centered = _expected_grad(theta, q, adv, centered=True)
            assert (float(plain.abs().max()) > 1e-4) == clipped, (trial, adv, plain)
            assert float(centered.abs().max()) < 1e-10, (trial, adv, centered)
    assert seen[True] >= 6 and seen[False] >= 6, seen


def test_no_mismatch_no_correction():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(7, 9, generator=g, dtype=D)
    logp = torch.log_softmax(logits, 1)
    ids = torch.argsort(logp, 1, descending=True)[:, :4]
    head = logp.gather(1, ids)
    coef, st = centering_coefficients(head, head.clone(), torch.randn(7, generator=g, dtype=D), CFG)
    assert float(coef.abs().max()) < 1e-12 and float(st["kl_head"].abs().max()) < 1e-12


# ---------------------------------------------------------------- 3. the chunked Function equals plain autograd
def _naive_correction(logits, rows, ids, head_logq, adv, cfg):
    head_logp = torch.log_softmax(logits[rows], 1).gather(1, ids)
    coef, _ = centering_coefficients(head_logp.detach(), head_logq, adv, cfg)
    return (coef * head_logp).sum(1)


def _case(seed, N=11, V=13, k=4, M=8):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(N, V, generator=g, dtype=D)
    rows = torch.randperm(N, generator=g)[:M]
    sampler = torch.log_softmax(logits[rows] + torch.randn(M, V, generator=g, dtype=D) * 0.4, 1)
    head_logq, ids = torch.sort(sampler, 1, descending=True)
    head_logq, ids = head_logq[:, :k].clone(), ids[:, :k].clone()
    head_logq[0, -1] = float("-inf"); ids[0, -1] = 0                                     # one empty slot
    adv = torch.randn(M, generator=g, dtype=D)
    return logits, rows, ids, head_logq, adv, sampler


def test_function_matches_autograd():
    for seed in range(4):
        logits, rows, ids, head_logq, adv, _ = _case(seed)
        upstream = torch.randn(rows.shape[0], generator=torch.Generator().manual_seed(seed + 50), dtype=D)
        a = logits.clone().requires_grad_(True); b = logits.clone().requires_grad_(True)
        out, stats = head_correction(a, rows, ids, head_logq, adv, CFG)                  # chunk_size 3: three chunks
        ref = _naive_correction(b, rows, ids, head_logq, adv, CFG)
        assert torch.allclose(out, ref, atol=1e-12)
        (out * upstream).sum().backward(); (ref * upstream).sum().backward()
        assert torch.allclose(a.grad, b.grad, atol=1e-12), (a.grad - b.grad).abs().max()
        assert float(a.grad.abs().max()) > 1e-3 and set(stats) == {"p_head_mass", "q_head_mass", "kl_head"}
        unused = torch.ones(logits.shape[0], dtype=torch.bool); unused[rows] = False
        assert float(a.grad[unused].abs().max()) == 0.0                                  # only the trained positions get a gradient


def test_half_precision_logits():
    logits, rows, ids, head_logq, adv, _ = _case(7)
    x = logits.to(torch.bfloat16).requires_grad_(True)
    out, _ = head_correction(x, rows, ids, head_logq.float(), adv.float(), CFG)
    out.sum().backward()
    assert out.dtype == torch.float32 and x.grad.dtype == torch.bfloat16 and bool(torch.isfinite(x.grad.float()).all())


# ---------------------------------------------------------------- 4. vLLM log-probs -> SamplerTopK
class _LP:
    def __init__(self, logprob):
        self.logprob = logprob


class _Flat:
    def __init__(self, dicts):
        self.token_ids, self.logprobs, self.start_indices, self.end_indices = [], [], [], []
        for d in dicts:
            self.start_indices.append(len(self.token_ids))
            self.token_ids += list(d); self.logprobs += [v.logprob for v in d.values()]
            self.end_indices.append(len(self.token_ids))

    def __len__(self):
        return len(self.start_indices)


def test_topk_from_vllm_logprobs():
    # vLLM order: sampled token first, then the top-k by rank. Step 2 samples a token outside the top 3.
    dicts = [{7: _LP(-0.2), 3: _LP(-2.0), 9: _LP(-3.0)},
             {5: _LP(-6.0), 1: _LP(-0.5), 2: _LP(-1.5), 8: _LP(-2.5)},
             {4: _LP(-1.0), 6: _LP(-0.9)}]
    for src in (dicts, _Flat(dicts)):
        rec = topk_from_vllm_logprobs(src, 3)
        assert rec.length == 3 and rec.ids.dtype == np.int32 and rec.logprobs.dtype == np.float32
        assert rec.ids.tolist() == [[7, 3, 9], [1, 2, 8], [6, 4, 0]]
        assert np.allclose(rec.logprobs[:2], [[-0.2, -2.0, -3.0], [-0.5, -1.5, -2.5]]) and np.isneginf(rec.logprobs[2, 2])
    flat = _Flat(dicts); flat.token_ids.insert(1, 7); flat.logprobs.insert(1, -0.2)         # the sampled token listed twice
    flat.end_indices[0] += 1; flat.start_indices[1:] = [s + 1 for s in flat.start_indices[1:]]; flat.end_indices[1:] = [e + 1 for e in flat.end_indices[1:]]
    assert topk_from_vllm_logprobs(flat, 3).ids.tolist() == [[7, 3, 9], [1, 2, 8], [6, 4, 0]]
    assert topk_from_vllm_logprobs([], 3).length == 0


def test_topk_collector():
    """A response made of two generations around three inserted tokens: the first generation is cut after 2 of its 4 tokens."""
    def gen(n, base):
        ids = (np.arange(n * 3).reshape(n, 3) + base).astype(np.int32)
        return type("Out", (), {"extra_fields": {BATCH_KEY: SamplerTopK(ids, -ids.astype(np.float32))}})()
    a, b = gen(4, 100), gen(5, 200)
    c = TopKCollector(); c.add(a, 2); c.skip(3); c.add(b, 5); c.skip(0); c.add(gen(0, 0), 0)
    rec = c.result(8)                                                                    # response capped at 8 tokens
    assert rec.length == 8 and rec.ids.dtype == np.int32 and rec.logprobs.dtype == np.float32
    assert rec.ids[:2].tolist() == a.extra_fields[BATCH_KEY].ids[:2].tolist() and rec.ids[5:].tolist() == b.extra_fields[BATCH_KEY].ids[:3].tolist()
    assert np.isneginf(rec.logprobs[2:5]).all() and np.isfinite(rec.logprobs[:2]).all() and np.isfinite(rec.logprobs[5:]).all()
    plain = type("Out", (), {"extra_fields": {}})()
    c = TopKCollector(); c.add(plain, 4); c.skip(2); c.add(type("Out", (), {})(), 3)
    assert c.result(9) is None                                                           # validation: no records at all
    c = TopKCollector(); c.add(a, 4); c.add(plain, 2)
    for bad in (lambda: c.result(), lambda: TopKCollector().add(a, 5)):
        try:
            bad(); raise AssertionError("accepted an incomplete record")
        except RuntimeError:
            pass


# ---------------------------------------------------------------- 5. the term of a micro batch
def _micro_batch(seed=3, V=17, k=5):
    """Two packed sequences (prompt 2 + response 4, prompt 3 + response 2), response slots padded to T = 4."""
    g = torch.Generator().manual_seed(seed)
    lens = [(2, 4), (3, 2)]; N = sum(p + r for p, r in lens); T = 4
    logits = torch.randn(N, V, generator=g, dtype=D)
    sampler = torch.log_softmax(logits + torch.randn(N, V, generator=g, dtype=D) * 0.3, 1)
    pos = torch.full((2, T), -1, dtype=torch.long); mask = torch.zeros(2, T, dtype=torch.bool)
    labels = torch.zeros(N, dtype=torch.long); sampler_logp = torch.zeros(2, T, dtype=D); payload = []; off = 0
    for b, (p, r) in enumerate(lens):
        top_lp, top_id = torch.sort(sampler[off + p - 1: off + p - 1 + r], 1, descending=True)
        payload.append(SamplerTopK(top_id[:, :k].numpy().astype(np.int32), top_lp[:, :k].numpy().astype(np.float32)))
        for t in range(r):
            row = off + p - 1 + t                                                        # the position before the token predicts it
            pos[b, t] = row; mask[b, t] = True
            labels[row] = int(top_id[t, t % 2])                                          # sampled token: most or second most likely
            sampler_logp[b, t] = sampler[row, labels[row]]
        off += p + r
    adv = torch.tensor([[0.8] * T, [-0.6] * T], dtype=D)
    token_logp = torch.log_softmax(logits, 1).gather(1, labels[:, None])[:, 0]
    return logits, token_logp, labels, pos, mask, adv, sampler_logp, payload


def test_build_term():
    cfg = ScoreCenteringConfig(center=True, topk=5, chunk_size=4, clip_low=0.2, clip_high=0.28)
    logits, token_logp, labels, pos, mask, adv, sampler_logp, payload = _micro_batch()
    x = logits.clone().requires_grad_(True)
    term, metrics = build_term(x, token_logp, labels, pos, mask, adv, sampler_logp, payload, cfg)
    assert term.shape == mask.shape and float(term[~mask].abs().max()) == 0.0
    rows = pos[mask]
    ids = torch.cat([torch.from_numpy(payload[0].ids), torch.from_numpy(payload[1].ids)]).long()
    lq = torch.cat([torch.from_numpy(payload[0].logprobs), torch.from_numpy(payload[1].logprobs)]).to(D)
    ref = adv[mask] * _naive_correction(logits, rows, ids, lq, adv[mask], cfg)
    assert torch.allclose(term[mask], ref, atol=1e-9) and float(ref.abs().max()) > 1e-5
    term.sum().backward(); assert float(x.grad.abs().max()) > 0
    names = {"correction_abs", "kl_head", "kl_sampler_trainer", "p_head_mass", "q_head_mass", "token_weight", "token_weight_changed", "sampled_in_head"}
    assert set(metrics) == {f"actor/sc_{n}" for n in names}
    assert metrics["actor/sc_sampled_in_head"] == 1.0 and 0.5 < metrics["actor/sc_q_head_mass"] <= 1.0
    assert abs(metrics["actor/sc_kl_sampler_trainer"] - float((sampler_logp[mask] - token_logp[rows]).mean())) < 1e-6
    for bad, msg in (([payload[1], payload[0]], "covers"), ([payload[0], None], "no sampler top-k"), ([payload[0]], "one sampler top-k record")):
        try:
            build_term(logits, token_logp, labels, pos, mask, adv, sampler_logp, bad, cfg); raise AssertionError("accepted a bad payload")
        except RuntimeError as exc:
            assert msg in str(exc), exc
    shifted = [SamplerTopK(np.roll(p.ids, 1, axis=0), np.roll(p.logprobs, 1, axis=0)) for p in payload]   # off by one token
    try:
        build_term(logits, token_logp, labels, pos, mask, adv, sampler_logp, shifted, cfg); raise AssertionError("accepted misaligned top-k")
    except RuntimeError as exc:
        assert "do not match" in str(exc), exc
    empty, m = build_term(logits, token_logp, labels, pos, torch.zeros_like(mask), adv, sampler_logp, payload, cfg)
    assert float(empty.abs().max()) == 0.0 and m == {}


# ---------------------------------------------------------------- 6. config
class _Cfg(dict):
    __getattr__ = dict.__getitem__


def _config(sc=None, bypass=True, max_logprobs=32, **actor):
    rollout = _Cfg(name="vllm", calculate_log_probs=True, engine_kwargs=_Cfg(vllm=_Cfg(max_logprobs=max_logprobs)),
                   custom=None if sc is None else _Cfg(score_centering=_Cfg(sc)))
    a = _Cfg(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, clip_ratio_c=3.0, ppo_epochs=1); a.update(actor)
    return _Cfg(actor_rollout_ref=_Cfg(rollout=rollout, actor=a, model=_Cfg(use_remove_padding=True)),
                algorithm=_Cfg(rollout_correction=_Cfg(bypass_mode=bypass, loss_type="ppo_clip", rollout_is=None, rollout_rs=None)))


def test_config():
    assert ScoreCenteringConfig.from_trainer_config(_config()).center is False
    assert ScoreCenteringConfig.from_trainer_config(_config(bypass=False)).center is False          # off: nothing is checked
    block = dict(center=True, topk=32, eps=1e-6, weight="ppo_clip", chunk_size=2048)
    sc = ScoreCenteringConfig.from_trainer_config(_config(block))
    assert (sc.center, sc.topk, sc.clip_low, sc.clip_high, sc.clip_c) == (True, 32, 0.2, 0.28, 3.0)
    old = os.environ.get("POWERRL_SCORE_CENTERING")
    os.environ["POWERRL_SCORE_CENTERING"] = sc.to_json()
    assert ScoreCenteringConfig.from_env() == sc
    os.environ.pop("POWERRL_SCORE_CENTERING") if old is None else os.environ.__setitem__("POWERRL_SCORE_CENTERING", old)
    assert ScoreCenteringConfig.from_env().center is (False if old is None else ScoreCenteringConfig.from_env().center)
    for bad in (_config(block, bypass=False), _config(block, max_logprobs=20), _config(dict(block, weight="tis")),
                _config(dict(block, top_k=8)), _config(block, ppo_epochs=2)):
        try:
            ScoreCenteringConfig.from_trainer_config(bad); raise AssertionError("accepted an invalid config")
        except ValueError:
            pass
    assert BATCH_KEY == "sc_topk"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print(f"PASS {f.__name__}")
    print(f"{len(fns)}/{len(fns)} tests passed")
