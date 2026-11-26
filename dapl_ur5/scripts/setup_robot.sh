#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="/path/to/lab_user/miniforge3/envs/dipn_real/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: expected robot environment is missing: $PYTHON_BIN" >&2
  exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/setup_robot.py" "$@"

