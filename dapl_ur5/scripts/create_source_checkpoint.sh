#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="$(cd "${ROOT}/.." && pwd)"
LABEL="${1:-}"

if [[ ! "${LABEL}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "usage: $0 LABEL" >&2
  echo "LABEL may contain letters, numbers, dot, underscore, and dash only" >&2
  exit 2
fi

CHECKPOINT_DIR="${ROOT}/checkpoints"
ARCHIVE="${CHECKPOINT_DIR}/${LABEL}.tar.gz"

if [[ -e "${ARCHIVE}" ]]; then
  echo "refusing to overwrite existing checkpoint: ${ARCHIVE}" >&2
  exit 3
fi

mkdir -p "${CHECKPOINT_DIR}"
tar \
  --exclude='dapl_ur5/checkpoints' \
  --exclude='dapl_ur5/logs' \
  --exclude='dapl_ur5/outputs' \
  --exclude='dapl_ur5/runtime' \
  --exclude='dapl_ur5/vendor' \
  --exclude='dapl_ur5/.venv' \
  --exclude='*/__pycache__' \
  --exclude='*/.pytest_cache' \
  --exclude='*.pyc' \
  -czf "${ARCHIVE}" \
  -C "${WORKSPACE}" \
  dapl_ur5 \
  vft/vft_and_model/third_party/vft/environment_dapl_ur5e.py

sha256sum "${ARCHIVE}"
