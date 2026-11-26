# DAPL-to-UR5 adaptation workspace

本机运行环境已于 2026-11-20 验证。启动命令、依赖版本和测试限制见 [本机环境说明](docs/LOCAL_ENVIRONMENT.md)。

This directory is an isolated adaptation layer. It does **not** modify or claim
to reproduce the unpublished DAPL implementation.

## Provenance labels

- `PAPER_SPEC`: behavior or dimensions stated in DAPL arXiv v2.
- `PUBLIC_UPSTREAM`: code present in `SteveOUO/IsaacLab-nonPrehensile`.
- `UR5_ADAPTATION`: code written here for the laboratory six-axis UR robot.
- `BASELINE_ONLY`: connectivity or control-path validation, not DAPL.

Current public status (checked 2026-11-05): the DAPL project page still labels
both code and dataset as "In preparation", but the linked Hugging Face dataset
now contains 153.4 GB of static simulation assets. It contains no interaction
trajectories or weights and has no README/license. The linked GitHub repository
is a Franka Panda non-prehensile template / DyWA adaptation, not the complete
DAPL world model, Clutter6D release, weights, or real-robot deployment stack.

## What is implemented

- A strict six-joint observation/action contract for UR5 (`UR5_ADAPTATION`).
- Paper-derived Cartesian clipping of residual joint actions (`PAPER_SPEC`,
  reimplemented for six joints as `UR5_ADAPTATION`).
- A dry-run-first RTDE adapter. Motion is impossible unless both the adapter and
  each command are explicitly armed (`BASELINE_ONLY`).
- A `DAPLUR5eEnvironment` that implements the paper's observation dimensions,
  six-joint residual action scaling, Jacobian-based Cartesian clipping, joint
  limit gates, and a dry-run-first step boundary (`PAPER_SPEC` plus
  `UR5_ADAPTATION`).
- An optional UR RTDE `servoJ` backend for interface validation only
  (`BASELINE_ONLY`); it is not the paper's impedance controller.
- A read-only host probe and tests.
- A strict world-model transition schema and metadata-only dataset auditor.
- A clean PyTorch reimplementation of the paper-described 40-patch/12-block
  world model and a six-action UR actor-critic (`UR5_ADAPTATION`, not official
  released DAPL code).
- A paper-derived training configuration and readiness checker which blocks
  a full-DAPL claim while storage, dataset license, robot identity, missing task
  code/data, and unpublished reward values are unresolved.
- A pinned Isaac Lab v2.2.0 single-environment UR5e reach task and completed
  20,000-transition RSL-RL run (`UR5_ADAPTATION`, `BASELINE_ONLY`). This proves
  the local six-joint simulator/trainer path, not clutter pushing or DAPL.

This is foundation work only. Passing these tests demonstrates dimension and
safety-layer consistency; it is not evidence of DAPL reproduction.

The original DAPL implementation, Clutter6D task generator, interaction data,
trained weights, student-distillation trainer, SAM2/XMem/FoundationPose
perception stack, and UR impedance controller are not present. The UR5e
environment therefore accepts processed point clouds, object poses, and
physics estimates from future perception components instead of fabricating
them.

See `docs/TRAINING_UR5E.md` for the audited dataset decision, exact embodiment
split, implemented model boundaries, and retraining sequence.

The VFT-adjacent, single-file import entry point is:

`vft/vft_and_model/third_party/vft/environment_dapl_ur5e.py`

It re-exports the full adapted environment API without modifying the historical
`environment_real.py`. Running it directly prints a read-only status manifest.

## Run without installing

```bash
cd dapl_ur5
python3 -m pytest -q
python3 scripts/probe_host.py
python3 scripts/check_training_readiness.py
bash scripts/run_single_env_training.sh 1   # simulator-only preflight
bash scripts/run_single_env_training.sh     # 20k-step one-env reach baseline
```

The training commands never connect to the real robot. Their generated models
and TensorBoard events are written under the ignored `logs/` directory. See
`docs/TRAINING_UR5E.md` for the verified final checkpoint and honest result
boundary.

Verified laboratory controller status can be read without creating a control
connection:

```bash
/path/to/lab_user/miniforge3/envs/dipn_real/bin/python scripts/robot_status.py
```

Run the complete non-motion setup check from the repository root:

```bash
bash dapl_ur5/scripts/setup_robot.sh
```

It verifies the environment, controller identity, ports, RTDE receive path,
camera enumeration, calibration-matrix structure, and explicit motion gates.
The latest report is written under the ignored `dapl_ur5/runtime/` directory.

The verified address and still-unknown safety/calibration fields are recorded
in `config/lab_ur5.json`. `motion_enabled` deliberately remains `false`.

The model, controller version, and IP have now been verified through read-only
queries. Do not command motion until TCP, payload, workspace, emergency-stop
procedure, and calibration have also been verified on site.

