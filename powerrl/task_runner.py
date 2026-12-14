"""Ray TaskRunner that applies the PowerRL patches inside the trainer process (verl 0.9 v0 trainer)."""
from __future__ import annotations

import ray
from verl.trainer.main_ppo_v0 import TaskRunner as _V0TaskRunner

_BaseTaskRunner = _V0TaskRunner.__ray_metadata__.modified_class


@ray.remote(num_cpus=1)
class PowerRLTaskRunner(_BaseTaskRunner):
    def ping(self) -> str:
        return "ok"

    def run(self, config):
        from powerrl.verl_patch import apply_patches

        apply_patches()
        return super().run(config)
