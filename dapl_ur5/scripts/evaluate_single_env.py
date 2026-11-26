#!/usr/bin/env python3
"""Run a bounded, simulation-only evaluation of the restored reach checkpoint."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, default=ROOT / "runtime/checkpoint_evaluation.json")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.steps < 1:
    parser.error("--steps must be positive")
args.checkpoint = args.checkpoint.resolve(strict=True)
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.managers import SceneEntityCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.manager_based.manipulation.reach.mdp.rewards import (
    orientation_command_error,
    position_command_error,
)

sys.path.insert(0, str(ROOT / "src"))
from dapl_ur5.isaaclab_tasks import TASK_ID
from dapl_ur5.isaaclab_tasks.ur5e_reach_cfg import UR5eReachEnvCfg
from dapl_ur5.isaaclab_tasks.rsl_rl_ppo_cfg import UR5eReachPPORunnerCfg


def main():
    cfg = UR5eReachEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    agent = UR5eReachPPORunnerCfg()
    agent.seed = args.seed
    agent.device = args.device
    env = RslRlVecEnvWrapper(gym.make(TASK_ID, cfg=cfg), clip_actions=agent.clip_actions)
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=args.device)
        body = SceneEntityCfg("robot", body_names=["tool0"])
        body.resolve(env.unwrapped.scene)
        obs, _ = env.get_observations()
        errors = []
        resets = 0
        with torch.inference_mode():
            for _ in range(args.steps):
                if not app.is_running():
                    raise RuntimeError("Simulator stopped before the requested step count")
                actions = policy(obs)
                if not torch.isfinite(obs).all() or not torch.isfinite(actions).all():
                    raise RuntimeError("Non-finite observations or actions")
                position = position_command_error(env.unwrapped, "ee_pose", body).item()
                orientation = orientation_command_error(env.unwrapped, "ee_pose", body).item()
                errors.append([position, orientation])
                obs, reward, done, _ = env.step(actions)
                if not torch.isfinite(reward).all() or not torch.isfinite(obs).all():
                    raise RuntimeError("Non-finite simulator outputs")
                resets += int(done.sum().item())
        values = torch.tensor(errors)
        if not torch.isfinite(values).all():
            raise RuntimeError("Non-finite pose errors")
        report = {
            "task": TASK_ID,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "seed": args.seed,
            "steps": args.steps,
            "episode_resets": resets,
            "observation_shape": list(obs.shape),
            "action_shape": list(actions.shape),
            "finite_outputs": True,
            "mean_position_error_m": values[:, 0].mean().item(),
            "mean_orientation_error_rad": values[:, 1].mean().item(),
            "final_sample_position_error_m": errors[-1][0],
            "final_sample_orientation_error_rad": errors[-1][1],
            "measurement": "Pre-action errors over every step, including initial states and resets",
            "scope": "Reach baseline runtime check; task success has no configured threshold",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
