"""Wire the PowerRL estimator into verl 0.9's v0 RayPPOTrainer without editing site-packages.
Patched names in verl.trainer.ppo.ray_trainer:
  RayPPOTrainer.__init__  -> read the top-level ``powerrl`` block of the hydra config
  compute_advantage       -> adv_estimator == "powerrl" (PowerRL advantage, Algorithm 1 / eq. 11 of the paper), and
                             adv_estimator == "gdpo_lambda" (GDPO baseline with one preference level per prompt, powerrl/baselines.py);
                             any other estimator (e.g. verl's "grpo") is left to verl
  compute_data_metrics    -> per-objective / per-level / per-stratum reward means, group spread, advantage statistics
  _log_rollout_data       -> per-sample dump fields (uid, extra_info, scalar advantage, trained tokens)
Agent loops (pdb/, search/) supply ``response_mask`` (environment tokens = 0); single-turn tasks fall back to the attention mask.
With ``actor_rollout_ref.rollout.custom.score_centering.center=true`` the actor worker, the agent-loop worker and the vLLM
server are replaced by the subclasses of powerrl.score_centering (per-token score centering of the PPO-clip update).

The ``powerrl`` block (every key optional):
  r                     exponent r of the PowerRL objective (0.5 in Sections 5.2 to 5.4 of the paper)
  objective_keys        reward_extra_info keys produced by the task's reward manager, one per objective
  objective_weights     fixed lambda (used when row_lambda_key is unset)
  row_lambda_key        extra_info key b of each prompt -> lambda = (1 - b, b) (preference-conditioned training, Section 4.4)
  baseline              loo (leave-one-out, default) | none
  extra_log_keys / strata_keys   reward_extra_info keys to average in the metrics; numeric extra_info keys for breakdowns
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from .advantage import compute_powerrl_advantage, to_group_index
from .baselines import gdpo_scalar_advantage
from .score_centering import ScoreCenteringConfig

logger = logging.getLogger(__name__)
ESTIMATOR = "powerrl"
GDPO = "gdpo_lambda"
DEFAULTS: dict[str, Any] = {
    "r": 0.5,
    "objective_keys": ["correctness_reward", "length_reward"],
    "objective_names": None,
    "objective_weights": None,
    "normalize_objective_weights": True,
    "baseline": "loo",
    "row_lambda_key": None,
    "normalize_batch_std": False,
    "min_adv_std": 0.05,
    "extra_log_keys": ["acc", "response_length", "truncated"],
    "strata_keys": [],
}
_STATE: dict[str, Any] = {"cfg": None, "pending": {}, "patched": False}


def _plain(o):
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(o):
            return OmegaConf.to_container(o, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    return o


def _est_name(x) -> str:
    return str(getattr(x, "value", x))


def resolve_config(trainer_config) -> dict[str, Any]:
    block = _plain(trainer_config.get("powerrl", None)) or {}
    if "score_centering" in block:
        raise ValueError("powerrl.score_centering was removed: score centering is configured in "
                         "actor_rollout_ref.rollout.custom.score_centering (SCORE_CENTERING in scripts/run_ppo.sh)")
    cfg = dict(DEFAULTS); cfg.update({k: v for k, v in block.items() if v is not None})
    keys = list(cfg["objective_keys"]); N = len(keys)
    names = cfg.get("objective_names") or [k[:-7] if k.endswith("_reward") else k for k in keys]
    w = cfg.get("objective_weights") or [1.0] * N
    w = [float(x) for x in w]
    if len(w) != N or any(x < 0 for x in w) or sum(w) <= 0:
        raise ValueError("powerrl.objective_weights must be non-negative, positive-sum, same length as objective_keys")
    r = float(cfg["r"])
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"powerrl.r must be in [0,1], got {r}")
    bl = str(cfg["baseline"]).lower()
    if bl not in ("none", "loo"):
        raise ValueError(f"powerrl.baseline must be none|loo, got {bl!r}")
    loss_agg = str(trainer_config.actor_rollout_ref.actor.get("loss_agg_mode", "token-mean"))
    if bool(trainer_config.algorithm.get("use_kl_in_reward", False)):
        raise ValueError("powerrl ignores token_level_rewards; use actor.use_kl_loss instead of algorithm.use_kl_in_reward")
    if cfg.get("row_lambda_key") and N != 2:
        raise ValueError("row_lambda_key needs exactly 2 objectives (lambda = (1-b, b))")
    rc = _plain(trainer_config.algorithm.get("rollout_correction", None)) or {}
    cfg.update({"r": r, "objective_keys": keys, "objective_names": list(names), "objective_weights": w, "baseline": bl,
                "score_centering": ScoreCenteringConfig.from_trainer_config(trainer_config).center,
                "loss_agg_mode": loss_agg, "adv_estimator": _est_name(trainer_config.algorithm.adv_estimator),
                "inference_policy_ratio": bool(rc.get("bypass_mode", False))})
    logger.warning("[powerrl] resolved config: %s", cfg)
    return cfg


def _rewards(nt: dict, keys: list[str]) -> torch.Tensor:
    cols = []
    for k in keys:
        if k not in nt:
            raise KeyError(f"objective key {k!r} missing from non_tensor_batch (have {sorted(nt.keys())}); the reward manager must return it")
        cols.append(torch.as_tensor(np.asarray(nt[k], dtype=np.float32)))
    return torch.stack(cols, -1)


def _row_lambda(nt: dict, key: str) -> torch.Tensor:
    b = torch.tensor([float(dict(x)[key]) for x in nt["extra_info"]], dtype=torch.float64)
    return torch.stack([1.0 - b, b], -1)


def _response_mask(data):
    if "response_mask" not in data.batch.keys():
        from verl.trainer.ppo.ray_trainer import compute_response_mask
        data.batch["response_mask"] = compute_response_mask(data)
    return data.batch["response_mask"]


def powerrl_compute_advantage(data, cfg):
    mask = _response_mask(data)
    nt = data.non_tensor_batch
    R = _rewards(nt, cfg["objective_keys"])
    lam = _row_lambda(nt, cfg["row_lambda_key"]) if cfg.get("row_lambda_key") else cfg["objective_weights"]
    adv, ret, diag = compute_powerrl_advantage(R.to(mask.device), nt["uid"], mask, cfg["r"], lam,
                                               normalize_weights=cfg["normalize_objective_weights"], baseline=cfg["baseline"])
    scal = diag["scalar_advantages"]
    raw_std = float(scal.std()) if scal.numel() > 1 else 0.0
    if cfg.get("normalize_batch_std") and raw_std > 0:
        adv = adv / raw_std; ret = adv.clone(); scal = scal / raw_std
    assert torch.isfinite(adv).all(), "powerrl produced non-finite advantages"
    std = float(scal.std()) if scal.numel() > 1 else 0.0
    if not _STATE.get("first_logged"):
        _STATE["first_logged"] = True
        logger.warning("[powerrl] first batch: G=%d score_centering=%s inference_ratio=%s adv std=%.4f nonzero=%.3f",
                       diag["M"], cfg.get("score_centering"), cfg.get("inference_policy_ratio"), std,
                       float((scal != 0).float().mean()))
        assert std >= float(cfg.get("min_adv_std", 0.0)), f"powerrl: first-batch advantage std {std:.4f} < min_adv_std; mis-scaled? set +powerrl.min_adv_std=0 to override"
    data.batch["advantages"] = adv; data.batch["returns"] = ret
    names = cfg["objective_names"]
    m = {"powerrl/adv_std": std, "powerrl/adv_std_raw": raw_std, "config/r": cfg["r"],
         "config/G": float(diag["M"]), "config/baseline_loo": float(cfg["baseline"] == "loo"),
         "config/score_centering": float(bool(cfg.get("score_centering"))), "config/inference_policy_ratio": float(bool(cfg.get("inference_policy_ratio")))}
    for i, n in enumerate(names):
        m[f"powerrl/omega_{n}_mean"] = float(diag["omega"][:, i].mean()); m[f"powerrl/beta_{n}_mean"] = float(diag["beta"][:, i].mean())
        m[f"powerrl/contrib_{n}_absmean"] = float(diag["per_objective_contrib"][:, i].abs().mean())
        m[f"groups/zero_spread_fraction_{n}"] = float((diag["group_spread"][:, i] <= 1e-9).float().mean())
    _STATE["pending"] = m
    return data


def gdpo_compute_advantage(data, cfg):
    """GDPO with the weights of each row: per-reward group z-scores, weighted, then whitened over the response tokens of the batch."""
    from verl.utils import torch_functional as verl_F
    mask = _response_mask(data)
    nt = data.non_tensor_batch
    R = _rewards(nt, cfg["objective_keys"])
    if cfg.get("row_lambda_key"):
        lam = _row_lambda(nt, cfg["row_lambda_key"])
    else:
        lam = torch.tensor(cfg["objective_weights"], dtype=torch.float64)
        lam = lam / lam.sum() if cfg["normalize_objective_weights"] else lam
    scal, _ = gdpo_scalar_advantage(R, nt["uid"], lam)
    adv = verl_F.masked_whiten(scal.float().to(mask.device)[:, None] * torch.ones_like(mask), mask) * mask
    assert torch.isfinite(adv).all(), "gdpo produced non-finite advantages"
    data.batch["advantages"] = adv; data.batch["returns"] = adv
    _STATE["pending"] = {"gdpo/adv_std_raw": float(scal.std()) if scal.numel() > 1 else 0.0, "gdpo/nonzero_fraction": float((scal != 0).float().mean())}
    return data


def common_metrics(batch, cfg) -> dict[str, float]:
    """Reward means per objective, per level (/b<lam_b>) and per stratum (/<key><value>), group spread, length and search
    histograms when present, advantage statistics."""
    m: dict[str, float] = {}; nt = batch.non_tensor_batch
    keys, names = cfg["objective_keys"], cfg["objective_names"]
    if "uid" not in nt or any(k not in nt for k in keys):
        return m
    R = _rewards(nt, keys); B = R.shape[0]
    idx, G = to_group_index(nt["uid"])
    extras = {k: torch.as_tensor(np.asarray(nt[k], dtype=np.float32)) for k in cfg["extra_log_keys"] if k in nt}
    ei = nt.get("extra_info")
    sel_sets: dict[str, torch.Tensor] = {"": torch.ones(B, dtype=torch.bool)}
    if ei is not None:
        rk = cfg.get("row_lambda_key")
        cols = [rk] if rk else []
        cols += [s for s in cfg.get("strata_keys") or [] if s]
        for c in cols:
            try:
                v = np.asarray([float(dict(x).get(c, np.nan)) for x in ei], dtype=np.float64)
            except Exception:  # noqa: BLE001
                continue
            tag = "b" if c == rk else c
            for val in sorted(set(np.round(v[~np.isnan(v)], 4).tolist())):
                sel_sets[f"/{tag}{val:g}"] = torch.as_tensor(np.abs(v - val) < 1e-6)
    for suf, sel in sel_sets.items():
        if not bool(sel.any()):
            continue
        for i, n in enumerate(names):
            m[f"reward/{n}_mean{suf}"] = float(R[sel, i].mean())
        if len(names) >= 2:
            m[f"reward/joint_mean{suf}"] = float(((R[sel, 0] >= 0.999) & (R[sel, 1] >= 0.999)).float().mean())
        for k, v in extras.items():
            m[f"reward/{k}_mean{suf}"] = float(v[sel].mean())
        m[f"count/samples{suf}"] = float(sel.sum())
    gmax = torch.full((G, len(keys)), -1.0).scatter_reduce_(0, idx[:, None].expand(B, len(keys)), R, reduce="amax")
    gmin = torch.full((G, len(keys)), 2.0).scatter_reduce_(0, idx[:, None].expand(B, len(keys)), R, reduce="amin")
    for i, n in enumerate(names):
        m[f"groups/zero_spread_fraction_{n}"] = float(((gmax - gmin)[:, i] <= 1e-9).float().mean())
        m[f"groups/all_one_fraction_{n}"] = float((gmin[:, i] >= 0.999).float().mean())
        m[f"groups/all_zero_fraction_{n}"] = float((gmax[:, i] <= 1e-9).float().mean())
    if "response_length" in extras:
        L = extras["response_length"]
        for lo, hi in ((0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)):
            m[f"length/hist_{lo}_{hi}"] = float(((L >= lo) & (L < hi)).float().mean())
        m["length/ge_16384"] = float((L >= 16384).float().mean())
    if "n_search" in extras:
        ns = extras["n_search"]
        for k in range(0, 9):
            m[f"search/n_search_hist/{k}"] = float((ns == k).float().mean())
        m["search/n_search_ge9"] = float((ns >= 9).float().mean())
    if "advantages" in batch.batch.keys() and "response_mask" in batch.batch.keys():
        adv, mask = batch.batch["advantages"].float().cpu(), batch.batch["response_mask"].float().cpu()
        seq = (adv * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        m.update({"advantage/mean": float(seq.mean()), "advantage/std": float(seq.std(unbiased=False)), "advantage/max": float(seq.max()),
                  "advantage/min": float(seq.min()), "advantage/nonzero_fraction": float((seq.abs() > 1e-8).float().mean()),
                  "response/trained_tokens_mean": float(mask.sum(-1).mean())})
    return m


DUMP_KEYS = ("acc", "response_length", "truncated", "pred", "n_search", "has_answer", "hit_length", "precision", "recall", "edited")


def rollout_dump_fields(batch) -> dict[str, list]:
    nt, bt = batch.non_tensor_batch, batch.batch; B = len(batch); out: dict[str, list] = {}
    plain = lambda v: v.item() if hasattr(v, "item") else (v.tolist() if hasattr(v, "tolist") else v)  # noqa: E731
    if "uid" in nt: out["uid"] = [str(x) for x in nt["uid"]]
    if "extra_info" in nt: out["extra_info"] = [{k: plain(v) for k, v in dict(x).items()} if x is not None else None for x in nt["extra_info"]]
    for k in DUMP_KEYS:
        if k in nt: out[k] = [plain(x) for x in nt[k]]
    if "response_mask" in bt.keys():
        mask = bt["response_mask"].float().cpu(); out["trained_tokens"] = mask.sum(-1).tolist()
        if "advantages" in bt.keys(): out["advantage"] = ((bt["advantages"].float().cpu() * mask).sum(-1) / mask.sum(-1).clamp(min=1)).tolist()
    return {k: v for k, v in out.items() if len(v) == B}


def apply_patches() -> None:
    if _STATE["patched"]:
        return
    from verl.trainer.ppo import core_algos, ray_trainer
    orig_init = ray_trainer.RayPPOTrainer.__init__

    def patched_init(self, config, *args, **kwargs):
        _STATE["cfg"] = resolve_config(config)
        return orig_init(self, config, *args, **kwargs)
    ray_trainer.RayPPOTrainer.__init__ = patched_init

    orig_adv = ray_trainer.compute_advantage

    def patched_adv(data, adv_estimator, *args, **kwargs):
        if _est_name(adv_estimator) == ESTIMATOR:
            return powerrl_compute_advantage(data, _STATE["cfg"])
        if _est_name(adv_estimator) == GDPO:
            return gdpo_compute_advantage(data, _STATE["cfg"])
        return orig_adv(data, adv_estimator, *args, **kwargs)
    ray_trainer.compute_advantage = patched_adv

    orig_metrics = ray_trainer.compute_data_metrics

    def patched_metrics(batch, use_critic=True):
        metrics = orig_metrics(batch=batch, use_critic=use_critic)
        try:
            metrics.update(common_metrics(batch, _STATE["cfg"]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[powerrl] metrics failed: %r", exc)
        metrics.update(_STATE["pending"]); _STATE["pending"] = {}
        return metrics
    ray_trainer.compute_data_metrics = patched_metrics

    orig_dump = ray_trainer.RayPPOTrainer._log_rollout_data

    def patched_dump(self, batch, reward_extra_infos_dict, timing_raw, rollout_data_dir):
        try:
            extra = dict(reward_extra_infos_dict); extra.update(rollout_dump_fields(batch)); reward_extra_infos_dict = extra
        except Exception as exc:  # noqa: BLE001
            logger.warning("[powerrl] dump enrichment failed: %r", exc)
        return orig_dump(self, batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)
    ray_trainer.RayPPOTrainer._log_rollout_data = patched_dump

    if ScoreCenteringConfig.from_env().center:   # the trainer creates its Ray actors from these module attributes
        import importlib

        from verl.workers import engine_workers
        from verl.workers.rollout.vllm_rollout import vllm_async_server

        from .score_centering.actor import ScActorRolloutRefWorker
        from .score_centering.agent_loop import ScAgentLoopWorker
        from .score_centering.server import ScVLLMHttpServer
        engine_workers.ActorRolloutRefWorker = ScActorRolloutRefWorker
        importlib.import_module("verl.experimental.agent_loop.agent_loop").AgentLoopWorker = ScAgentLoopWorker
        vllm_async_server.vLLMHttpServer = ScVLLMHttpServer
        logger.warning("[powerrl] score centering: actor worker, agent-loop worker and vLLM server replaced")

    for name in (ESTIMATOR, GDPO):
        if name not in core_algos.ADV_ESTIMATOR_REGISTRY:
            @core_algos.register_adv_est(name)
            def _entry(**kwargs):
                raise RuntimeError("powerrl / gdpo_lambda must run through powerrl.main_ppo (patched compute_advantage)")
    _STATE["patched"] = True
    logger.warning("[powerrl] verl patches applied")
