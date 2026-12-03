# Evaluation

All commands run from the repository root.

## Runs on the Unseen Instances

```bash
python3 scripts/evaluation/prepare_unseen.py --name <run> --set heldout --policy local --model <name> --port <p> \
    --adapter <checkpoint> --gpu-caps 0:2 1:2
python3 scripts/evaluation/controller_harness.py <run>        # in tmux
```

`prepare_unseen.py` writes one job per instance of `instances.json` (20 per task); the policies are `local` (a
student), `base`, `sft` and `gpt6` (the teacher through an OpenAI-compatible endpoint).

## Scores

```bash
python3 scripts/evaluation/main_table.py --root /data/activemoma/outputs/vlna_edge/unseen <name>=<group>/<model> ...
```

## Model Servers

`scripts/serving/vlna_edge_serve.sh` serves a student with vLLM (the [Quick Start](../README.md#-quick-start) uses it);
`hf_server_sft.py` serves one with Hugging Face transformers, as the evaluation runs did.

## Decision Test

The decision test is part of the dataset [ActiveMoMa-Data](https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data)
([DOWNLOADS.md](DOWNLOADS.md#2-download-the-decision-test)).
