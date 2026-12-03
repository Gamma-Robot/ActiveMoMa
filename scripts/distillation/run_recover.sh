#!/usr/bin/env bash
# One episode of the collection of failure states: recover_probes.py --mode collect through scripts/setup/b1k_h100_run.sh
# on the given GPU, with CPUs pinned, proxies off (perception, the student server and the teacher endpoint are local)
# and unbuffered output. The student's model name (the launch arguments' --model) joins the names that get images.
# --sim-marker makes the GPU and CPU pickers count the process as a simulator.
#   scripts/distillation/run_recover.sh <gpu> <log> <recover_probes.py arguments ... -- launch arguments>
set -euo pipefail
gpu=$1 log=$2
shift 2
cd /workspace/ActiveMoMa
model=""
prev=""
for arg in "$@"; do  # the last --model is the launch arguments' (the driver has none of its own)
    [ "$prev" = "--model" ] && model=$arg
    prev=$arg
done
unset CUDA_VISIBLE_DEVICES http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export OMNIGIBSON_GPU_ID=$gpu PYTHONUNBUFFERED=1 no_proxy='*' NO_PROXY='*' ACTIVEMOMA_LLM_TIMEOUT_S=600
export ACTIVEMOMA_EXTRA_VLM_MODELS=${VLM_MODELS:-base,sft,activemoma}${model:+,$model}
export B1K_PYTHON=/workspace/ActiveMoMa/activemoma/third_party/b1k/.venv/bin/python
export OMNIGIBSON_DATA_PATH=/data/activemoma/b1k_datasets
mkdir -p "$(dirname "$log")"
exec scripts/setup/b1k_h100_run.sh scripts/distillation/recover_probes.py --sim-marker scripts/distillation/online_probes.py \
    "$@" > "$log" 2>&1
