#!/usr/bin/env bash
# Serve the student behind an OpenAI-compatible endpoint (vLLM) so that the evaluation can call it.
#
#   scripts/serving/vlna_edge_serve.sh
#
# By default it serves Qwen3-VL-8B-Instruct (read from HF_HOME=/data/activemoma/hf) as `base` and the released adapter
# (/data/activemoma/models/ActiveMoMa-8B) as `activemoma` on port 8120: the paths of docs/DOWNLOADS.md, and the model
# and port that activemoma/envs/launch.py queries by default. MODEL, NAME, PORT, HF_HOME and LORA_MODULES change them.
# LORA_MODULES is a whitespace-separated list of name=path (no whitespace in the paths); empty, it serves MODEL alone:
#   MODEL=<checkpoint> NAME=<name> LORA_MODULES= scripts/serving/vlna_edge_serve.sh
# Query a student under another name with launch.py --model <name>, and set ACTIVEMOMA_EXTRA_VLM_MODELS=<name> so that
# it receives the camera images. An adapter can also be merged into the base model first:
#   .venv-train/bin/swift export --adapters <adapter> --merge_lora true   # -> <adapter>-merged
#
# Prefix caching matters here: with chat_history every call repeats the conversation so far, so only the new feedback
# turn has to be prefilled. Each turn also adds an image (512x512, 256 tokens for Qwen3-VL), hence MAX_IMAGES per
# request. GPU_MEM (the share of the GPU vLLM takes) defaults to 0.75.
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
NAME=${NAME:-base}
PORT=${PORT:-8120}
LORA_MODULES=${LORA_MODULES-activemoma=/data/activemoma/models/ActiveMoMa-8B}  # unset: the released adapter; empty: none
export HF_HOME=${HF_HOME:-/data/activemoma/hf}
VENV_SERVE=${VENV_SERVE:-${VENV_TRAIN:-.venv-train}}  # scripts/training/vlna_edge_train_env.sh (has vLLM)

LORA_ARGS=()
if [[ -n "${LORA_MODULES:-}" ]]; then
    read -r -a lora_modules <<< "$LORA_MODULES"
    LORA_ARGS=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-16}"
        --max-loras "${MAX_LORAS:-${#lora_modules[@]}}"
        --max-cpu-loras "${MAX_CPU_LORAS:-${#lora_modules[@]}}"
        --lora-modules "${lora_modules[@]}")
fi

exec "$VENV_SERVE/bin/vllm" serve "$MODEL" \
    --served-model-name "$NAME" \
    --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 \
    --max-model-len "${MAX_MODEL_LEN:-32768}" \
    --limit-mm-per-prompt "{\"image\": ${MAX_IMAGES:-16}}" \
    --enable-prefix-caching \
    --gpu-memory-utilization "${GPU_MEM:-0.75}" \
    ${QUANTIZATION:+--quantization "$QUANTIZATION"} \
    "${LORA_ARGS[@]}"
