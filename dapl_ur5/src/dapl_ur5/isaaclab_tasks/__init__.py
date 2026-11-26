"""Gym registration for the isolated UR5e Isaac Lab smoke task.

This module registers a six-joint UR5e reach baseline.  It is deliberately
named as a smoke baseline: it validates the simulator/training plumbing, but
it is not a reproduction of DAPL's clutter manipulation training.
"""

import gymnasium as gym


TASK_ID = "Isaac-Reach-UR5e-DAPL-Smoke-v0"


def _register() -> None:
    if TASK_ID in gym.registry:
        return
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "dapl_ur5.isaaclab_tasks.ur5e_reach_cfg:UR5eReachEnvCfg",
            "rsl_rl_cfg_entry_point": "dapl_ur5.isaaclab_tasks.rsl_rl_ppo_cfg:UR5eReachPPORunnerCfg",
        },
    )


_register()

__all__ = ["TASK_ID"]
