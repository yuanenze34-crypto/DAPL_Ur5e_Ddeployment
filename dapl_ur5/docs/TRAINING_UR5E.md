# DAPL → UR5e retraining procedure

Status: **20k-step single-environment UR5e reach baseline completed; full DAPL
training remains blocked by audited prerequisites**. This document never treats
the public Panda/DyWA template, this reach baseline, or a scripted push as a
DAPL reproduction.

## Dataset decision

The metadata-only audit at commit
`1645ac5c9448ba2aebc732a2df95c70fe17951e1` found 96,474 files and
153,407,094,927 reported bytes. The contents are USD/OBJ/GLB meshes and static
point-cloud geometry caches. No trajectory, rollout, action/observation record,
checkpoint, README, or license was present.

Therefore:

- **Usable conditionally:** as the object asset library for procedural Isaac
  Lab scenes, after the author/license question and storage are resolved.
- **Not usable:** as world-model transition supervision.
- **Not usable:** as UR5/UR5e policy demonstrations or weights.
- **Do not download on this host now:** only about 11 GB is free after installing
  the minimal training stack, versus a
  153.4 GB repository before simulator caches and checkpoints.

The reproducible audit is implemented in `scripts/audit_dapl_dataset.py`; the
captured result is `docs/dataset_audit_2026-11-05.json`.

## Correct embodiment split

The paper has two different action contracts:

1. The world model sees a **3-D end-effector flow** and predicts positions and
   velocities at `t + 0.1 s`. This representation can in principle transfer
   across robot embodiments if the point/action coordinate conventions match.
2. The policy emits **7-D Franka joint residuals** in the paper. The UR
   adaptation emits **6-D UR joint residuals**, observes six positions plus six
   velocities, and must be retrained. Dropping one Franka output is invalid.

The point input is three semantic groups, not a single 512-point scene cloud:

- target object: `512 × 7`;
- environmental obstacles: `512 × 7`;
- end effector: `256 × 7`;
- features: `(x, y, z, mass/N, vx, vy, vz)`.

`src/dapl_ur5/dataset_contract.py`, `world_model.py`, `policy.py`, and
`environment_ur5e.py` enforce these dimensions.

## Completed single-environment baseline

On 2026-11-05, the isolated task
`Isaac-Reach-UR5e-DAPL-Smoke-v0` ran in Isaac Lab v2.2.0 with one UR5e
environment on the RTX 3090. It uses a six-joint action and a 25-value policy
observation (`6 joint positions + 6 velocities + 7 pose command + 6 previous
actions`). It deliberately uses a procedural table and local URDF meshes so it
does not depend on remote Nucleus assets.

The completed run used:

```bash
cd /path/to/lab_user/REU_Project/researchArm/dapl_ur5
bash scripts/run_single_env_training.sh 625
```

This produced 20,000 transitions (`625 × 32 × 1`), completed in about 2 minutes
51 seconds, and saved checkpoints at iterations 0/100/200/300/400/500/600/624.
The final artifact is:

```text
logs/rsl_rl/ur5e_reach_single_env_smoke/
  2026-11-05_16-28-46_baseline_only/model_624.pt
SHA-256: aabb761d2ed773d5f9be7d84c4d37197e6f88a13ac9fdc2ff6048e3330e17beb
```

Read-back validation confirmed checkpoint iteration 624, actor dimensions
`25 → 64 → 64 → 6`, and finite weights. The first/last 50-iteration mean
position errors were about `0.364 m` and `0.235 m`; orientation error means were
about `1.960 rad` and `2.100 rad`. This is evidence that the complete training
pipeline executes and that position tracking showed some improvement, **not**
evidence that the policy converged. It contains no clutter, target-object point
cloud, DAPL world-model conditioning, pushing reward, orientation-placement
success test, domain randomization, or sim-to-real deployment.

The exact event file, all checkpoints, configs and a machine-readable summary
are under `logs/` and `runtime/single_env_training_report.json`. Generated logs
are intentionally excluded from source rollback archives.

## Retraining sequence

1. **Resolve prerequisites.** The local Isaac Sim/Isaac Lab/PyTorch CUDA stack
   now works. Still confirm the dataset license, add at least 200 GB of working
   space (more is preferable), and confirm whether the physical robot is truly
   UR5e: its Dashboard currently reports `UR5`.
2. **Build the UR simulation task.** Replace the Franka asset, joint selectors,
   hand/finger frames, joint limits, Jacobian, actuator gains, TCP geometry and
   contact properties with the verified six-axis UR model. Generate stable
   sparse scenes first; do not train against the real arm.
3. **Initial PPO exploration.** Train the six-action policy from scratch without
   a pretrained dynamics representation. The paper reports roughly 20k RL
   steps to plateau per stage. Use the paper PPO values in
   `config/ur5e_dapl_training.json`; 64 environments is only a local smoke-test
   setting, while the paper used 2,048 environments on eight L40 GPUs.
4. **Collect interactions.** Roll out about 60k simulation steps, preserving
   collisions and imperfect behaviors. Save the six world-model arrays defined
   by `WORLD_MODEL_ARRAY_SHAPES`; save UR joint/action fields separately for
   policy diagnostics.
5. **Train/refine the world model.** Train for 500k update steps or until
   validation loss stabilizes. Use 16/16/8 semantic patches, k=32, latent 128,
   12 Transformer blocks, 8 heads, and loss weights `1/1/100`.
6. **Freeze the dynamics encoder and retrain PPO.** Feed its tokens through the
   task-state cross attention and `[512, 256, 128]` fusion MLP. Repeat rollout →
   world-model update → PPO until both policy and validation loss converge. The
   paper reports three curriculum rounds in its ablation.
7. **Distill for sim-to-real.** Train a student to match teacher latent features
   and actions while injecting Gaussian noise with sigma `0.05`. Recreate the
   missing perception/velocity stack before hardware deployment.
8. **Deploy only after hardware gates.** Implement a real UR joint-position
   impedance controller, verify TCP/payload/workspace/joint limits and camera
   calibration, and validate conservative Jacobian clipping. The present
   RTDE `servoJ` backend remains `BASELINE_ONLY`.

## Reproducibility gaps that remain

The paper does not publish the complete simulator task, world-model optimizer,
scene graphs, checkpoints, or real deployment package. It also uses obstacle
motion normalizers `d_max` and `theta_max` without numerical values and does not
state the duration of the `0.1 → 0.01` action-scale decay. The config leaves the
two reward normalizers null and labels the linear decay as an adaptation choice.
They must not be silently guessed in a claimed reproduction.

## Safe commands available now

```bash
cd dapl_ur5
python3 scripts/check_training_readiness.py
python3 scripts/audit_dapl_dataset.py
python3 -m pytest -q
bash scripts/run_single_env_training.sh 1   # one-env simulator preflight
bash scripts/run_single_env_training.sh     # one-env 20k-step reach baseline
```

The first two commands are read-only. The readiness command intentionally exits
with status 2 while full-DAPL blockers remain. The last two commands start only
the simulator and write under `dapl_ur5/logs/`; no command here connects to the
real robot.
