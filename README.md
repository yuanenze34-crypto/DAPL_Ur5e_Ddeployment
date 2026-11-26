# DAPL UR5e Deployment — Development Snapshot

Snapshot date: November 26, 2026. This repository contains the current simulation setup, adaptation code, and validation status. Reproduction of the DAPL paper and deployment on a physical UR5e are not yet complete.

## Current Status

| Component | Completed | Remaining |
| --- | --- | --- |
| `author_release/` | Franka Panda non-prehensile template; two zero-action steps in a single environment; one evaluation episode with the public checkpoint | UR5e integration, multi-object DAPL scenes, and full training validation |
| `dapl_ur5/` | Historical six-axis UR5e reaching baseline; interfaces, action constraints, and model prototypes based on the paper | World-model training on collected interaction data and the complete dynamics-representation/PPO training loop |
| Physical robot | Calibration checks retained locally and a user-reported successful block grasp | Perception, contact control, and closed-loop execution with the new policy |

`model_624.pt` is the historical UR5e reaching baseline. `model_46000.pt` is the authors' publicly released Franka CORN/ICP policy. Neither is a trained UR5e DAPL policy. Model weights are not included in this Git repository.

Local validation on November 20, 2026: the Franka task used 1,580-dimensional observations and 7-dimensional actions. The evaluation script reported one success in one episode with the public checkpoint; this demonstrates minimal end-to-end execution, not a reliable success-rate estimate. A 600-step check of the historical UR5e baseline produced finite outputs, with a mean position error of 0.242364 m and a mean orientation error of 2.237203 rad. These statistics include initial states and resets.

## Current Scene

![Geometry preview of the current Franka scene](docs/current_environment_geometry.png)

This image was generated from the actual USD meshes and physics poses loaded on November 21, 2026. Grey represents the Franka robot; orange represents the target object. It is a software-rendered geometry preview, not an RTX screenshot. RTX rendering crashed during startup, and that issue remains unresolved. The robot in the public non-prehensile task has not yet been replaced with a UR5e.

## Repository Layout

- `author_release/`: Source snapshot of the public non-prehensile repository with local compatibility patches. The launcher is `run_public_release.sh`.
- `dapl_ur5/`: Historical six-axis adaptation code, UR5e assets, tests, and reaching-task training scripts. Laboratory identifiers and paths have been sanitized; internal daily logs and handoff documents are excluded.
- `vft/`: Isolated import entry point for the historical project.
- `docs/`: Scene preview and source provenance.

## Running the Code

This is a source snapshot, not a ready-to-run environment bundle. Python environments, CUDA build tools, Isaac Lab source dependencies, datasets, model weights, original calibration files, and runtime logs are excluded.

The public environment uses Isaac Sim 5.0 and Isaac Lab 2.2.0. Local validation used PyTorch 2.7.0+cu128, FlashAttention 2.8.3, and PyTorch3D 0.7.8. See the [upstream README](author_release/README.md) for installation requirements and download links, and [LOCAL_SETUP.md](author_release/LOCAL_SETUP.md) for the historical local setup notes. On a new machine, recreate `.venv`, install the task extension, and set `DGN_DATA_ROOT`.

After configuring the dependencies, run the following commands from `author_release/`:

```bash
./run_public_release.sh scripts/smoke_public_env.py --headless --num_envs 1 --steps 2
./run_public_release.sh scripts/preview_public_env.py --headless --geometry-only \
  --output runtime/current_environment_geometry.png
```

To evaluate the public policy, first download `model_46000.pt` and the ICP encoder weights referenced in the upstream README into `author_release/ckpts/`, then run:

```bash
./run_public_release.sh scripts/eval.py --headless \
  --task Isaac-nonPrehensile-Franka-v0 --num_envs 1 --num_episodes 1 \
  --checkpoint ckpts/model_46000.pt
```

The EULA setting in `run_public_release.sh` reflects the original user's acceptance during setup on the original machine. Before running it on another machine, review and accept the applicable NVIDIA license terms yourself.

The historical project's `config/lab_ur5.json` is now an unconfigured template, with the loopback address `127.0.0.1` as the robot-address placeholder. Configure your own device parameters before using the hardware tools; physical motion remains disabled by default. Paths beginning with `/path/to/` in the documentation are also placeholders.

## Next Steps

Build multi-object contact scenes and collect time-aligned dynamics data. Validate world-model training, then integrate PPO with a frozen dynamics encoder and alternating world-model/policy training. After validating the method in simulation, adapt it to the UR5e and integrate physical perception and control.

Paper: https://arxiv.org/abs/2603.09882. This repository contains independently developed adaptation code and third-party source snapshots. It is not the authors' complete official DAPL implementation.
