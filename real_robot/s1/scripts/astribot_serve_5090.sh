#!/usr/bin/env bash
# Serve the student on the 5090: Qwen3-VL-8B-Instruct with every LoRA adapter under $L/models/adapters, each as the
# model named after its folder. The runs call the one named activemoma (ASTRIBOT_MODEL overrides it):
# put ActiveMoMa's adapter (the Hugging Face model GammaRobotics/ActiveMoMa) at $L/models/adapters/activemoma.
# Settings that make it start on one RTX 5090 (32 GB, shared with other processes):
#   - VLLM_USE_FLASHINFER_SAMPLER=0: vLLM cannot read the GPU's capability here ("SM 12.x requires CUDA >= 12.9")
#     and FlashInfer's sampler then refuses the GPU;
#   - --max-num-seqs 4 and at most 4 images per request, GPU share 0.78: with LoRA and the defaults only 2 GiB were
#     left for the KV cache, short of one 20,480-token request; this leaves 5.2 GiB (about 27.7 GB of the GPU in use);
#   - caches on the data disk;
#   - VLLM_HOST_IP=127.0.0.1: with a proxy's tunnel interface up, the engine's start can hang on "The server socket on
#     ... has timed out, will retry"; one GPU, one process: the loopback address serves;
#   - --max-model-len 24576: the length the adapters were trained to, within the KV cache this GPU share gives (35,216
#     tokens); at 20480 a run ends when its request passes that, about 44 calls in, before the harness's 50 calls.
# Listens on 127.0.0.1 only.
#   scripts/astribot_serve_5090.sh > <log> 2>&1
set -euo pipefail
L=/data/activemoma/local
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$L/cache/vllm TORCHINDUCTOR_CACHE_DIR=$L/cache/inductor \
    TRITON_CACHE_DIR=$L/cache/triton XDG_CACHE_HOME=$L/cache TMPDIR=$L/tmp \
    NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost VLLM_HOST_IP=127.0.0.1
modules=()
for adapter in "$L"/models/adapters/*/; do
    [ -f "$adapter/adapter_config.json" ] && modules+=("$(basename "$adapter")=${adapter%/}")
done
[ ${#modules[@]} -gt 0 ] || { echo "no LoRA adapters under $L/models/adapters" >&2; exit 1; }
echo "serving: ${modules[*]}"
exec $L/venv-serve/bin/vllm serve $L/models/Qwen3-VL-8B-Instruct --served-model-name base \
    --host 127.0.0.1 --port "${PORT:-8131}" --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-24576}" \
    --limit-mm-per-prompt '{"image": 4}' --max-num-seqs 4 --enable-prefix-caching --gpu-memory-utilization 0.78 \
    --enable-lora --max-lora-rank 16 --max-loras ${#modules[@]} --max-cpu-loras ${#modules[@]} \
    --lora-modules "${modules[@]}"
