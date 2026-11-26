"""Finite, headless smoke test for the public IsaacLab-nonPrehensile task."""

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Run a finite public-release environment smoke test.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Isaac-nonPrehensile-Franka-v0")
parser.add_argument("--steps", type=int, default=2)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import IsaacLab_nonPrehensile.tasks  # noqa: F401


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    print(f"SMOKE_ENV_CREATED num_envs={args_cli.num_envs} action_shape={env.action_space.shape}", flush=True)
    env.reset()
    for step in range(args_cli.steps):
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        env.step(actions)
        print(f"SMOKE_STEP_COMPLETED step={step + 1}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
