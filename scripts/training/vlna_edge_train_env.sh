#!/usr/bin/env bash
# Training venv for scripts/training/vlna_edge_sft.sh and scripts/serving/vlna_edge_serve.sh: Guava's tested stack (its
# requirements-train.txt: ms-swift 4.2.1 + transformers 5.8.1 + torch 2.11.0, with vLLM 0.21.0 for serving the student)
# without flash-attn, which has no wheel on common mirrors and takes about 25 minutes to build: train with
# ATTN_IMPL=sdpa. Every package is pinned in scripts/training/vlna_edge_train_requirements.txt (its header says how it was
# compiled).
#
#   scripts/training/vlna_edge_train_env.sh                          # from PyPI, or a mirror set in UV_INDEX_URL
#   WHEELS=<directory of wheels> scripts/training/vlna_edge_train_env.sh   # offline
#
# A mirror that has not cached a large wheel yet (vllm, flashinfer-cubin) may take longer than uv's timeout; then
# download the wheels elsewhere and install offline with WHEELS:
#   pip download --no-deps --only-binary=:all: --python-version 3.11 --implementation cp --abi cp311 --abi abi3 \
#       --abi none --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 --platform any ... \
#       -d wheels
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_TRAIN=${VENV_TRAIN:-$REPO/.venv-train}
PYTHON=${PYTHON:-python3.11}
export UV_CACHE_DIR=${TRAIN_UV_CACHE:-$REPO/.b1k_h100/cache/uv} UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
export UV_LINK_MODE=copy TMPDIR=${TMPDIR_TRAIN:-$REPO/.tmp}
# Ignore ActiveMoMa's pyproject.toml: uv finds it from any directory inside the repo, and its [tool.uv]
# override-dependencies (transformers<5.0, numpy==1.26.4, ...) silently replace the pins.
export UV_NO_CONFIG=1
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"
INDEX_ARGS=()
if [ -n "${WHEELS:-}" ]; then
    INDEX_ARGS=(--no-index --find-links "$(realpath "$WHEELS")")
fi

cd "$TMPDIR"
uv venv --allow-existing --python "$PYTHON" "$VENV_TRAIN"
uv pip install --python "$VENV_TRAIN/bin/python" ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"} \
    -r "$REPO/scripts/training/vlna_edge_train_requirements.txt"
"$VENV_TRAIN/bin/python" - <<'PY'
import importlib

for name in ("torch", "transformers", "swift", "peft", "deepspeed", "vllm"):
    module = importlib.import_module(name)
    print(f"{name:13s} {getattr(module, '__version__', '?')}")
import torch

print("cuda", torch.version.cuda, "available", torch.cuda.is_available())
PY
