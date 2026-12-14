"""Entry point: ``python -m powerrl.main_ppo <hydra overrides>`` (same CLI as verl.trainer.main_ppo, v0 trainer) plus a
top-level ``powerrl`` block, e.g.::

    algorithm.adv_estimator=powerrl +powerrl.r=0.5 +powerrl.objective_keys='["correctness_reward","length_reward"]'
    +powerrl.baseline=loo +powerrl.row_lambda_key=lam_b

Score centering (powerrl/score_centering) is switched on with
``++actor_rollout_ref.rollout.custom='{score_centering:{center:true,topk:32,eps:1e-6,weight:ppo_clip,chunk_size:2048}}'``.

scripts/run_ppo.sh assembles the full command for the verl tasks of the paper.
"""
from __future__ import annotations

import logging
import os

import hydra
import verl.trainer as _verl_trainer
from omegaconf import OmegaConf
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device

from powerrl.score_centering import ENV as SCORE_CENTERING_ENV
from powerrl.score_centering import ScoreCenteringConfig
from powerrl.task_runner import PowerRLTaskRunner

logger = logging.getLogger(__name__)
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(_verl_trainer.__file__)), "config")
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _export_env(config) -> None:
    """Make the repo importable in every Ray worker and forward POWERRL_* / wandb resume variables."""
    parts = [PACKAGE_ROOT] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    pythonpath = os.pathsep.join(dict.fromkeys(parts))
    os.environ["PYTHONPATH"] = pythonpath
    OmegaConf.set_struct(config, False)
    OmegaConf.update(config, "ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH", pythonpath, force_add=True)
    for k, v in os.environ.items():
        if k.startswith(("POWERRL_", "PDB_", "WANDB_RUN_ID", "WANDB_RESUME")):
            OmegaConf.update(config, f"ray_kwargs.ray_init.runtime_env.env_vars.{k}", v, force_add=True)
    OmegaConf.set_struct(config, True)


@hydra.main(config_path=CONFIG_DIR, config_name="ppo_trainer", version_base=None)
def main(config):
    if bool(config.trainer.get("use_v1", False)):
        raise SystemExit("powerrl patches target the v0 RayPPOTrainer; run with trainer.use_v1=False")
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    os.environ[SCORE_CENTERING_ENV] = ScoreCenteringConfig.from_trainer_config(config).to_json()   # read by every Ray worker
    _export_env(config)
    run_ppo(config, task_runner_class=PowerRLTaskRunner)


if __name__ == "__main__":
    main()
