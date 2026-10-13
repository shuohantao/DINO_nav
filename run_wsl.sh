#!/usr/bin/env bash
# Run any pipeline command in the isolated Linux/WSL environment.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"
ENV_PATH="${DINO_ENV_PATH:-$HOME/.local/share/dino-nav-env}"
if [[ ! -x "$ENV_PATH/bin/python" ]]; then
    echo "Environment missing: run bash setup_wsl.sh first." >&2
    exit 1
fi
export TORCH_HOME="${TORCH_HOME:-$REPO_DIR/.cache/torch}"
export PYTHONUNBUFFERED=1
export MAGNUM_LOG="${MAGNUM_LOG:-quiet}"
export HABITAT_SIM_LOG="${HABITAT_SIM_LOG:-quiet}"
if [[ $# -eq 0 ]]; then
    set -- run_pipeline.py
fi
exec "$ENV_PATH/bin/python" "$@"
