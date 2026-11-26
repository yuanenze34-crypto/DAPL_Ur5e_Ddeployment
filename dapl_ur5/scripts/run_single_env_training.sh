#!/usr/bin/env bash
set -euo pipefail

# BASELINE_ONLY: validates a six-joint UR5e Isaac Lab/RSL-RL path with one env.
# It does not claim to reproduce DAPL clutter manipulation.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_SIM_PYTHON="${ISAAC_SIM_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
ITERATIONS="${1:-625}"
# NVIDIA terms accepted by the user for this restored environment on 2026-11-20.
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
if (( $# > 0 )); then
  shift
fi

cd "${PROJECT_ROOT}"
exec "${ISAAC_SIM_PYTHON}" scripts/train_ur5e_single_env.py \
  --task Isaac-Reach-UR5e-DAPL-Smoke-v0 \
  --num_envs 1 \
  --max_iterations "${ITERATIONS}" \
  --seed 42 \
  --headless "$@"
