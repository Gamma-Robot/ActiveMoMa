# Training

The student is Qwen3-VL-8B-Instruct with a LoRA adapter, first trained on the teacher's demonstrations. Verified
distillation then labels the student's own failure states from executed outcomes. All commands run from the repository
root; set up the environments first ([INSTALLATION.md](INSTALLATION.md)).

## 1. Failure States and Executed Candidates

The student plays training episodes. At each failure the simulator state is saved, and the teacher's proposed retries,
the student's sampled replies and a grid over the skill's parameters are executed from it, each judged by what followed:

```bash
MODEL=<student> ADAPTER=<checkpoint> PORT=8190 BACKENDS="8191:0 8192:1" bash scripts/serving/serve_student_recover.sh
python3 scripts/distillation/plan_recover.py --name main --model <student> \
    --policy-url http://127.0.0.1:8190/v1/chat/completions                # writes plan_main.json
NAME=main SLOTS='{"0": 1, "1": 1}' scripts/distillation/start_recover.sh  # the queue, in tmux
```

`recover_probes.py` runs an episode and its probes; `recover_common.py` judges the outcomes. In the scripts a failure
state is a recovery point, a retry a fix and a replan a give-up.

## 2. Labels

- **Recovery decision**: `build_recover_data.py` labels a state with the best passing retry, or with a replan where no
  retry passed.
- **Skill parameterization**: `param_rows.py` finds the rows whose parameters the executed runs refute,
  `param_labels.py` asks the teacher again with the outcomes, and `build_mix_param.py` writes the corrected mix.
- **Replan target**: at an Easter egg that the robot cannot bring to a tree, a second collection executes each replan
  the student samples and setting the egg down (`plan_giveup.py`, `start_giveup.sh`, `giveup_probes.py`);
  `giveup_labels.py` asks the teacher again with what each replan gained, and `build_mix_target.py` writes the final
  mix.

## 3. LoRA Training

```bash
CUDA_VISIBLE_DEVICES=0,1 TUNER=lora LORA_RANK=16 LORA_ALPHA=32 LR=1e-4 N_EPOCHS=3 PER_DEVICE_BS=1 GRAD_ACCUM=4 \
MAX_LENGTH=24576 DEEPSPEED= MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct DATASET_DIR=<mix> OUTPUT_DIR=<run> \
    scripts/training/vlna_edge_sft.sh
```

This is the paper's recipe: LoRA rank 16 on all linear layers, 8 samples per optimizer step, 3 epochs, only the last
reply trained.
