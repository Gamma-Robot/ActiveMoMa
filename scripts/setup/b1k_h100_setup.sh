#!/usr/bin/env bash
# Build nvdiffrast for physics-only BEHAVIOR-1K (activemoma/envs/simulators/b1k_h100) into <repo>/.b1k_h100/pylibs.
# The BEHAVIOR venv is only used to compile against its torch; nothing is installed into it.
#
#   B1K_PYTHON=/path/to/b1k/.venv/bin/python CUDA_HOME=/usr/local/cuda-12.1 scripts/setup/b1k_h100_setup.sh
#
# TORCH_CUDA_ARCH_LIST defaults to "8.9;9.0" (RTX 5880 Ada, H100); CUDA_HOME must match torch's major version.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO/.b1k_h100"
NVDIFFRAST_REF=253ac4fcea7de5f396371124af597e6cc957bfae  # pinned commit
: "${B1K_PYTHON:?set B1K_PYTHON to the BEHAVIOR venv python}"
: "${CUDA_HOME:=/usr/local/cuda}"
UV="${UV:-uv}"
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9;9.0}"

mkdir -p "$DEST/src"
if [ ! -d "$DEST/src/nvdiffrast/.git" ]; then
    git clone -q https://github.com/NVlabs/nvdiffrast.git "$DEST/src/nvdiffrast"
fi
git -C "$DEST/src/nvdiffrast" checkout -q "$NVDIFFRAST_REF"
"$UV" pip install --python "$B1K_PYTHON" --target "$DEST/pylibs" --no-build-isolation --no-deps \
    "$DEST/src/nvdiffrast"
PYTHONPATH="$DEST/pylibs" "$B1K_PYTHON" -c \
    "import nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print('nvdiffrast ok:', dr.__file__)"
