#!/usr/bin/env bash
# Build the BEHAVIOR-1K (b1k) venv at activemoma/third_party/b1k/.venv, reproducing the package set of the experiments
# (scripts/setup/b1k_env/b1k_freeze.txt). Re-runnable: each finished step leaves a marker in $CACHE/steps; pass step numbers
# to run only those (default: all).
#
#   CACHE=<cache directory> CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=9.0 \
#       scripts/setup/b1k_h100_install_env.sh [step ...]
#
# CACHE must hold what is downloaded once (NVIDIA's index and extension registry can be slow or unreachable):
# isaac-wheels/ (the 26 Isaac Sim 4.5.0 wheels), src/curobo-stanfordvl (the StanfordVL fork at cbaf7d3),
# src/jaxls-6fe7cf9 and src/pyroki-95afccc (the freeze's git dependencies) and env/kit-exts-v2 (omni.flowusd and
# omni.usd.schema.flow). The b1k and sam3 sources must be in activemoma/third_party. Then build nvdiffrast with
# scripts/setup/b1k_h100_setup.sh.
#
# Without python3.10-dev on the machine (pyliblzfse has no wheel and needs Python.h), set PY_INCLUDE to a copy of another
# Ubuntu 22.04 host's headers: $PY_INCLUDE/python3.10 and $PY_INCLUDE/x86_64-linux-gnu/python3.10.
set -Eeuo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
B=$REPO/activemoma/third_party/b1k
V=$B/.venv
: "${CACHE:?set CACHE to the cache directory (isaac-wheels/, src/curobo-stanfordvl, env/kit-exts-v2)}"
PY=${PY:-/usr/bin/python3.10}
: "${CUDA_HOME:=/usr/local/cuda}"
UV=${UV:-uv}
M=$CACHE/steps
APPDATA=${OMNIGIBSON_APPDATA_PATH:-$REPO/.b1k_h100/appdata}

unset EXP_PATH CARB_APP_PATH ISAAC_PATH
export UV_CACHE_DIR=$CACHE/uv TMPDIR=$CACHE/tmp XDG_CACHE_HOME=$CACHE/xdg TORCH_HOME=$CACHE/torch
export UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=300 OMNI_KIT_ACCEPT_EULA=YES GIT_LFS_SKIP_SMUDGE=1
# Shared machines may rewrite https GitHub URLs to ssh in the global git config; uv's git deps need https.
export GIT_CONFIG_GLOBAL=/dev/null
if [ -n "${PY_INCLUDE:-}" ]; then
    export CPATH="$PY_INCLUDE/python3.10:$PY_INCLUDE${CPATH:+:$CPATH}"
fi
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$M"
cd "$CACHE"   # keep uv away from ActiveMoMa's pyproject.toml ([tool.uv] settings would change pinned versions)

pip_install() { "$UV" pip install --no-config --python "$V/bin/python" "$@"; }
run_step() {  # run_step <id> <title> <function>
    if [ -f "$M/$1" ]; then printf '\n=== skip %s (done)\n' "$2"; return; fi
    printf '\n=== [%s] %s\n' "$(date +%T)" "$2"; "$3"; touch "$M/$1"
}

s1() { [ -x "$V/bin/python" ] || "$UV" venv --no-config "$V" --python "$PY"; }
s2() {
    # Git deps come from $CACHE/src/<name>-<commit7> when present: fetching GitHub through the clusters'
    # proxy stalls (HTTP/2 resets, then timeouts on HTTP/1.1).
    python3 - "$REPO/scripts/setup/b1k_env/b1k_freeze.txt" "$CACHE" > "$CACHE/b1k_requirements.txt" <<'PY'
import os, re, sys
freeze, cache = sys.argv[1:]
for line in open(freeze):
    line = line.strip()
    if not line or line.startswith("-e ") or "@ file://" in line:
        continue
    m = re.match(r"(\S+) @ git\+\S+@([0-9a-f]{7})[0-9a-f]*$", line)
    local = m and os.path.join(cache, "src", f"{m.group(1)}-{m.group(2)}")
    print(f"{m.group(1)} @ file://{local}" if local and os.path.isdir(local) else line)
PY
    pip_install --no-deps --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        -r "$CACHE/b1k_requirements.txt"
}
s3() {
    [ "$(ls "$CACHE"/isaac-wheels/*.whl | wc -l)" -eq 26 ] || { echo "expected 26 Isaac wheels in $CACHE/isaac-wheels"; return 1; }
    pip_install --offline --no-deps "$CACHE"/isaac-wheels/*.whl
    local ip; ip=$("$V/bin/python" -c 'import isaacsim, os; print(os.path.dirname(isaacsim.__file__))')
    find "$ip/extscache" -type d -path '*/pip_prebundle/websockets' -prune -exec rm -rf {} + || true
}
s4() { pip_install --offline --no-deps --no-build-isolation -e "$B/bddl3" -e "$B/OmniGibson"; }
s5() { pip_install --offline --no-deps --no-build-isolation -e "$REPO/activemoma/third_party/sam3"; }
s6() {
    local src=$CACHE/src/curobo-stanfordvl
    # Start from the clean commit, then apply the rpath patch (CUDA 12.9 on the 5880) and the L-BFGS shared
    # memory fix (out-of-bounds write that faults on Hopper for some v_dim, e.g. R1 Pro's 21).
    # (hooks off: the repo's Git LFS post-checkout hook fails without git-lfs and would abort the step)
    git -C "$src" -c core.hooksPath=/dev/null -c advice.detachedHead=false checkout -q cbaf7d3 -- .
    git -C "$src" apply "$REPO/scripts/setup/b1k_env/curobo_stanfordvl_cbaf7d3_cuda129.patch"
    git -C "$src" apply "$REPO/scripts/setup/b1k_env/curobo_lbfgs_smem.patch"
    rm -rf "$src/build"   # objects built for another GPU arch / CUDA
    (
        export CUDA_HOME CUDA_PATH=$CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
        export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-} LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib
        export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}" MAX_JOBS=${MAX_JOBS:-16}
        pip_install --offline --no-deps --no-build-isolation "$src"
    )
}
s7() { pip_install --offline --no-deps --no-build-isolation -e "$REPO"; }
s8() {
    "$UV" pip check --no-config --python "$V/bin/python" || true
    "$V/bin/python" - <<'PY'
from importlib.metadata import version
for p in ["omnigibson", "isaacsim", "bddl", "torch", "torchvision", "jax", "sam3", "nvidia-curobo", "pyroki", "activemoma", "openai"]:
    print(f"{p:16s} {version(p)}")
import torch, activemoma, omnigibson, curobo.curobolib.geom_cu  # noqa: F401
print("torch.cuda", torch.cuda.is_available(), torch.version.cuda)
print("activemoma from", activemoma.__file__)
PY
}
# Kit needs omni.flowusd + omni.usd.schema.flow, which are not in the Isaac Sim wheels and normally come from
# NVIDIA's extension registry. Seed the appdata with the copy kept in the cache, as on the 5880.
s9() {
    local g=$APPDATA/global/data/exts/v2 loc=$APPDATA/local/data/Kit/OmniGibson/3.7/exts/3 e
    mkdir -p "$g" "$loc"
    [ -d "$g/omni.flowusd-106.5.2+106.5.0.lx64.r.cp310.ub3f" ] || cp -a "$CACHE"/env/kit-exts-v2/. "$g/"
    for e in omni.flowusd-106.5.2+106.5.0.lx64.r.cp310.ub3f omni.usd.schema.flow-107.0.0+106.1.0.ub3f; do
        ln -sfn "$g/$e" "$loc/$e"
    done
    python3 - "$g/cache_db.json" "$loc" <<'PY'
import json, os, sys, tempfile
p, loc = sys.argv[1], sys.argv[2]
db = json.load(open(p))
db["links"] = {name: [os.path.join(loc, name)] for name in db.get("links", {})}
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p))
with os.fdopen(fd, "w") as f:
    json.dump(db, f, indent=4)
os.replace(tmp, p)
PY
}

steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=(1 2 3 4 5 6 7 8 9)
for s in "${steps[@]}"; do
    case $s in
        1) run_step 1 "1/9 create venv ($PY)" s1 ;;
        2) run_step 2 "2/9 pinned requirements (exact versions of the 5880 env)" s2 ;;
        3) run_step 3 "3/9 Isaac Sim 4.5.0 wheels (offline)" s3 ;;
        4) run_step 4 "4/9 BDDL + OmniGibson (editable)" s4 ;;
        5) run_step 5 "5/9 SAM3 (editable)" s5 ;;
        6) run_step 6 "6/9 cuRobo (StanfordVL fork @ cbaf7d3 + rpath patch, arch $TORCH_CUDA_ARCH_LIST)" s6 ;;
        7) run_step 7 "7/9 ActiveMoMa (editable)" s7 ;;
        8) run_step 8 "8/9 verify" s8 ;;
        9) run_step 9 "9/9 seed kit extensions into $APPDATA" s9 ;;
        *) echo "unknown step $s"; exit 2 ;;
    esac
done
echo "done: ${steps[*]}"
