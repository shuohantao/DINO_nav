#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'This setup supports x86-64 Linux and WSL2. See README.md.' >&2
    exit 1
fi
for command in curl tar; do
    command -v "$command" >/dev/null || { echo "Missing prerequisite: $command" >&2; exit 1; }
done

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$REPO_DIR/.tools/mamba}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$REPO_DIR/.cache/pip}"
ENV_PATH="${DINO_ENV_PATH:-$HOME/.local/share/dino-nav-env}"
TORCH_INDEX_URL="${DINO_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
if [ ! -x .tools/bin/micromamba ]; then
    mkdir -p .tools
    curl -L --fail --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/latest -o .tools/micromamba.tar.bz2
    tar -xjf .tools/micromamba.tar.bz2 -C .tools bin/micromamba
fi
if [ ! -x "$ENV_PATH/bin/python" ]; then
    .tools/bin/micromamba create -y -p "$ENV_PATH" -f environment.yml
else
    # A standalone PyTorch reinstall may upgrade NumPy and Pillow beyond the
    # versions required by Habitat-Sim before the full pip install can repair them.
    "$ENV_PATH/bin/python" -m pip install numpy==1.26.4 Pillow==10.4.0
    # An existing prefix must provide the same Habitat/Python base as a fresh install.
    "$ENV_PATH/bin/python" -c 'import sys, habitat_sim; assert sys.version_info[:2] == (3, 9), "Python 3.9 required"; assert habitat_sim.__version__ == "0.3.3", "Habitat-Sim 0.3.3 required"'
fi
"$ENV_PATH/bin/python" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX_URL"
"$ENV_PATH/bin/python" -m pip install -r requirements.txt
# Conda's shared LLVM 14 conflicts with Mesa's LLVM 20 in this WSL setup.
# The PyPI llvmlite wheel embeds its LLVM implementation privately.
"$ENV_PATH/bin/python" -m pip install --force-reinstall --no-deps --only-binary=:all: llvmlite==0.43.0
"$ENV_PATH/bin/python" -m pip check
echo "Environment ready: $ENV_PATH"
echo 'Next: bash run_wsl.sh download_real_scene.py'
echo '      bash run_wsl.sh download_checkpoints.py'
