#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_PYTHON="${PROJECT_ROOT}/.venv/bin/python"
export DGN_DATA_ROOT="${DGN_DATA_ROOT:-${PROJECT_ROOT}/data/extracted/DGN}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

# Torch Inductor/Triton builds a CUDA helper on the first point-cloud pass.
# This host has no system gcc, so prefer the project-local CUDA toolchain.
if [[ -z "${CC:-}" && -x "${PROJECT_ROOT}/.cuda/bin/x86_64-conda-linux-gnu-gcc" ]]; then
  export CC="${PROJECT_ROOT}/.cuda/bin/x86_64-conda-linux-gnu-gcc"
fi
if [[ -z "${CXX:-}" && -x "${PROJECT_ROOT}/.cuda/bin/x86_64-conda-linux-gnu-g++" ]]; then
  export CXX="${PROJECT_ROOT}/.cuda/bin/x86_64-conda-linux-gnu-g++"
fi

exec "${PROJECT_PYTHON}" "$@"
