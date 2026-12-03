#!/usr/bin/env bash
# Run a Python entry point with BEHAVIOR-1K in physics-only mode (nvdiffrast cameras, no RTX renderer).
# Needs scripts/setup/b1k_h100_setup.sh once. Caches go to <repo>/.b1k_h100/appdata, never into the OmniGibson
# checkout, and no .pyc files are written into it.
#
#   scripts/setup/b1k_h100_run.sh activemoma/envs/launch.py --config-path ...
#
# B1K_PYTHON defaults to the venv that scripts/setup/b1k_h100_install_env.sh builds (activemoma/third_party/b1k/.venv)
# and OMNIGIBSON_DATA_PATH to /data/activemoma/b1k_datasets (docs/DOWNLOADS.md); set them to use others.
# ACTIVEMOMA_B1K_PHYSICS_ONLY=0 runs the stock RTX renderer instead (RTX GPUs only). B1K_CPUS pins the process with
# taskset, e.g. B1K_CPUS=0-9,12-31.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO/.b1k_h100"
B1K_PYTHON=${B1K_PYTHON:-$REPO/activemoma/third_party/b1k/.venv/bin/python}
OMNIGIBSON_DATA_PATH=${OMNIGIBSON_DATA_PATH:-/data/activemoma/b1k_datasets}

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:$DEST/pylibs${PYTHONPATH:+:$PYTHONPATH}"
export OMNIGIBSON_DATA_PATH
export OMNIGIBSON_APPDATA_PATH="${OMNIGIBSON_APPDATA_PATH:-$DEST/appdata}"
export OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1 OMNIGIBSON_GPU_ID="${OMNIGIBSON_GPU_ID:-0}"
export ACTIVEMOMA_B1K_PHYSICS_ONLY="${ACTIVEMOMA_B1K_PHYSICS_ONLY:-1}"
# Kit opens a CUDA context on every GPU it can see, which shows up as our process on other jobs' GPUs. Physics-only
# mode has no graphics device, so the GPU is selected with CUDA_VISIBLE_DEVICES instead (Kit then warns that it skips
# the hidden GPUs). RTX mode keeps OMNIGIBSON_GPU_ID: its graphics foundation cannot use a GPU whose CUDA is hidden.
case "${ACTIVEMOMA_B1K_PHYSICS_ONLY,,}" in
    1|true|yes)
        if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
            export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$OMNIGIBSON_GPU_ID" OMNIGIBSON_GPU_ID=0
        fi
        ;;
esac
# Perception weights (SAM3) live in the repo, read offline.
if [ -d "$DEST/hf" ]; then
    export HF_HOME="$DEST/hf" HF_HUB_OFFLINE=1
fi
# System libraries a bare CUDA container lacks (e.g. libGL.so.1, which Isaac's USD libraries link even though
# nothing is rendered) can be dropped into .b1k_h100/syslibs.
if [ -d "$DEST/syslibs" ]; then
    export LD_LIBRARY_PATH="$DEST/syslibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Without python3.10-dev, torch.compile (inductor) and triton cannot build their C helpers; a copy of the
# headers in .b1k_h100/pyinclude (python3.10/ and x86_64-linux-gnu/python3.10/) is used instead.
if [ -d "$DEST/pyinclude" ]; then
    export CPATH="$DEST/pyinclude/python3.10:$DEST/pyinclude${CPATH:+:$CPATH}"
fi
# Compiler caches and temp files stay in the repo (a shared machine's TMPDIR, XDG_CACHE_HOME or TORCH_HOME may point
# into another project; Warp keeps its kernel cache under XDG_CACHE_HOME).
export TMPDIR="$DEST/tmp" XDG_CACHE_HOME="$DEST/cache" TORCH_HOME="$DEST/torch"
export TORCHINDUCTOR_CACHE_DIR="$DEST/torchinductor" TRITON_CACHE_DIR="$DEST/triton"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$DEST/torch_extensions}"
mkdir -p "$TMPDIR"
# A sim uses a few cores, but OpenMP/BLAS pools size themselves to every CPU the machine reports (192 on the H100
# pod): about 1200 threads per sim, plus 32 inductor compile workers. Nine sims and other jobs hit the pod's
# 30000-pid limit and a sim died creating a thread. Small pools by default; set the variables to override.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
# PyRoKi's IK solvers run on JAX (CPU) and compile on their first call in every process: a few seconds each, and a
# burst of compiler threads, which is where sims died at the pid limit. Cached on disk, later sims skip the compile.
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$DEST/jax_cache}"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="${JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS:-0}"

cd "$REPO"
[ -x "$B1K_PYTHON" ] || { echo "B1K_PYTHON: $B1K_PYTHON not found (docs/INSTALLATION.md)" >&2; exit 1; }
cmd=("$B1K_PYTHON" "$@")
# B1K_CPUS=<cores>: the simulator runs on these cores only, so its thread pools stay small.
if [ -n "${B1K_CPUS:-}" ]; then
    cmd=(taskset -c "$B1K_CPUS" "${cmd[@]}")
fi
exec "${cmd[@]}"
