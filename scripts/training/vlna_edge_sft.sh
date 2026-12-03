#!/usr/bin/env bash
# SFT of the on-device student on teacher calls, with ms-swift: full-parameter on a node by
# default, or LoRA (TUNER=lora) on a single GPU.
#
# DATASET_DIR is a directory written by activemoma/cli/export_sft_dataset.py (train.jsonl + images/). Each sample is
# one teacher call: the conversation up to that call and the teacher's reply. Only the reply is trained
# (LOSS_SCALE=last_round); earlier turns of the conversation are context.
#
#   DATASET_DIR=data/sft/teacher_v1 MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct OUTPUT_DIR=runs/sft_v1 \
#       VENV_TRAIN=.venv-train scripts/training/vlna_edge_sft.sh
#   TUNER=lora CUDA_VISIBLE_DEVICES=1 DEEPSPEED= MAX_STEPS=20 REPORT_TO=none ... scripts/training/vlna_edge_sft.sh
#
# The training venv comes from scripts/training/vlna_edge_train_env.sh (Guava's tested pairing: ms-swift 4.2.1 +
# transformers 5.8 + torch 2.11). It has no flash-attn, hence ATTN_IMPL=sdpa by default. DEEPSPEED set to
# empty turns DeepSpeed off. A LoRA run saves adapters; merge them before serving (vlna_edge_serve.sh).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${DATASET_DIR:?set DATASET_DIR to an export_sft_dataset.py output directory}"
VENV_TRAIN=${VENV_TRAIN:-$REPO/.venv-train}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO/runs/vlna_edge_sft_$(date +%Y%m%d_%H%M%S)}
OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")
DATASET_DIR=$(realpath "$DATASET_DIR")

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NPROC_PER_NODE=${NPROC_PER_NODE:-$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")}
export IMAGE_MAX_TOKEN_NUM=${IMAGE_MAX_TOKEN_NUM:-768}  # per image; the harness sends 1-3 images per call
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT=${WANDB_PROJECT:-vlna-edge}

DEEPSPEED=${DEEPSPEED-zero3}
LORA_ARGS=()
if [ "${TUNER:-full}" = lora ]; then
    LORA_ARGS=(--lora_rank "${LORA_RANK:-16}" --lora_alpha "${LORA_ALPHA:-32}" --target_modules all-linear)
fi
# SAVE_STEPS=N: a checkpoint every N optimizer steps and at the end instead of at each epoch's end, so that a run
# killed from outside loses at most N steps (two runs killed 2 h 15 min in had nothing saved yet)
SAVE_ARGS=(--save_strategy epoch)
if [ -n "${SAVE_STEPS:-}" ]; then
    SAVE_ARGS=(--save_strategy steps --save_steps "$SAVE_STEPS")
fi

mkdir -p "$OUTPUT_DIR"
# Image paths in train.jsonl are relative to the dataset directory.
cd "$DATASET_DIR"
"$VENV_TRAIN/bin/swift" sft \
    --model "$MODEL_PATH" \
    --tuner_type "${TUNER:-full}" \
    ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
    --dataset "$DATASET_DIR/train.jsonl" \
    --loss_scale "${LOSS_SCALE:-last_round}" \
    --torch_dtype bfloat16 \
    --num_train_epochs "${N_EPOCHS:-3}" \
    --per_device_train_batch_size "${PER_DEVICE_BS:-1}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
    --learning_rate "${LR:-1e-5}" \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_checkpointing true \
    --max_length "${MAX_LENGTH:-16384}" \
    ${DEEPSPEED:+--deepspeed "$DEEPSPEED"} \
    --attn_impl "${ATTN_IMPL:-sdpa}" \
    ${MAX_STEPS:+--max_steps "$MAX_STEPS"} \
    ${RESUME:+--resume_from_checkpoint "$RESUME"} \
    ${SEED:+--seed "$SEED" --data_seed "$SEED"} \
    --output_dir "$OUTPUT_DIR" \
    --logging_steps 5 \
    "${SAVE_ARGS[@]}" \
    --save_total_limit 3 \
    --eval_strategy no \
    --dataset_num_proc 4 \
    --dataloader_num_workers 4 \
    --report_to "${REPORT_TO:-wandb}" \
    2>&1 | tee "$OUTPUT_DIR/train.log"
