#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_PYTHON="${1:?Pass the Python interpreter of the existing Isaac Sim installation}"

"${BASE_PYTHON}" -m venv --system-site-packages "${PROJECT_ROOT}/.venv"
"${PROJECT_ROOT}/.venv/bin/python" -m pip install --no-deps --no-build-isolation \
  -e "${PROJECT_ROOT}/vendor/IsaacLab/source/isaaclab" \
  -e "${PROJECT_ROOT}/vendor/IsaacLab/source/isaaclab_assets" \
  -e "${PROJECT_ROOT}/vendor/IsaacLab/source/isaaclab_tasks" \
  -e "${PROJECT_ROOT}/vendor/IsaacLab/source/isaaclab_rl" \
  rsl-rl-lib==2.3.3
