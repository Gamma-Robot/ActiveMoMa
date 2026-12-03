# Downloads

This guide lists what the code needs besides the repository: the released student and data, the base model and the
simulator's assets.

> [!IMPORTANT]
> The released **ActiveMoMa-8B** adapter and the **Qwen3-VL-8B-Instruct** base model are what running the student
> needs; the BEHAVIOR-1K assets are needed to run episodes in simulation.

## Artifact Overview

| Artifact | Purpose | Where |
| --- | --- | --- |
| ActiveMoMa-8B | The student of the paper: a LoRA adapter on Qwen3-VL-8B-Instruct | [GammaRobotics/ActiveMoMa](https://huggingface.co/GammaRobotics/ActiveMoMa) |
| ActiveMoMa-Data | The decision test (154 failure states with the outcomes of the executed candidates, the stored replies of the paper's models and a scorer) and the 1,421 failure states collected for verified distillation | [GammaRobotics/ActiveMoMa-Data](https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data) |
| Qwen3-VL-8B-Instruct | The base model of every student | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| BEHAVIOR-1K assets | The scenes and objects of the six tasks | [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) |
| SAM 3, Contact-GraspNet | Weights of the perception servers | their projects (see [INSTALLATION.md](INSTALLATION.md#2-place-the-third-party-sources)) |

## 1. Download the Student

```bash
hf download GammaRobotics/ActiveMoMa --local-dir /data/activemoma/models/ActiveMoMa-8B
HF_HOME=/data/activemoma/hf hf download Qwen/Qwen3-VL-8B-Instruct \
    --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
```

The training scripts and the evaluation's server read the base model from that snapshot of the Hugging Face cache; the
[Quick Start](../README.md#-quick-start) serves the adapter next to the base model.

## 2. Download the Decision Test

```bash
hf download GammaRobotics/ActiveMoMa-Data --repo-type dataset --include "decision_test/*" \
    --local-dir /data/activemoma/ActiveMoMa-Data
```

Its own README describes the states, the stored replies and how to score a model's replies. Without `--include`,
the download also holds the 1,421 failure states (`failure_states/`).

## 3. BEHAVIOR-1K Assets

Download the BEHAVIOR-1K datasets as the BEHAVIOR-1K project describes and point `OMNIGIBSON_DATA_PATH` at them (the
scripts use `/data/activemoma/b1k_datasets`).
