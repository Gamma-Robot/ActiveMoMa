# ActiveMoMa Installation Guide

This guide sets up the three environments ActiveMoMa uses: the agent, the BEHAVIOR-1K simulator it runs in, and the
environment that trains and serves the student.

> [!IMPORTANT]
> The scripts expect the repository at `/workspace/ActiveMoMa` and their data (models, datasets, outputs, logs) under
> `/data/activemoma`. Clone the repository there, or link it.

## Environment Overview

| Component | Environment | Python | Main packages |
| --- | --- | ---: | --- |
| The agent: skills, tasks, harness, perception servers | the repository's own (`uv sync`) | 3.10-3.12 | see `pyproject.toml` |
| BEHAVIOR-1K, in which the episodes run | `activemoma/third_party/b1k/.venv` | 3.10 | OmniGibson 3.7.2, Isaac Sim 4.5.0 |
| Training and serving the student | `.venv-train` | 3.11 | ms-swift 4.2.1, transformers 5.8, torch 2.11, vLLM |

## Prerequisites

- Linux with NVIDIA GPUs and a compatible driver. The experiments ran on nodes with eight NVIDIA H100 GPUs; the
  student also serves from one RTX 5090.
- [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/).
- Room for the BEHAVIOR-1K assets, the base model and the outputs of the runs.

## 1. Clone the Repository

```bash
git clone https://github.com/Gamma-Robot/ActiveMoMa.git /workspace/ActiveMoMa
cd /workspace/ActiveMoMa
```

## 2. Place the Third-Party Sources

`activemoma` expects these sources under `activemoma/third_party/`; they are not part of this repository
([activemoma/third_party/README.md](../activemoma/third_party/README.md)):

| Directory | Source | Used for |
| --- | --- | --- |
| `b1k` | [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) (the experiments used the fork https://github.com/qingh097/b1k) | the simulator and the six tasks |
| `sam3` | [SAM 3](https://github.com/Max-Fu/sam3) | object detection and segmentation |
| `contact_graspnet_pytorch` | [Contact-GraspNet in PyTorch](https://github.com/uynitsuj/contact_graspnet_pytorch) | grasp proposals |
| `curobo` | [cuRobo](https://github.com/NVlabs/curobo); the BEHAVIOR-1K environment builds the StanfordVL fork at `cbaf7d3` with the patches in `scripts/setup/b1k_env/` | motion planning |

## 3. Install the Agent

```bash
uv sync --extra contactgraspnet
```

`uv` installs `sam3` and, with the `contactgraspnet` extra, `contact_graspnet_pytorch` from `activemoma/third_party/`
(`[tool.uv.sources]` in `pyproject.toml`). With pip, install those two sources first
(`pip install -e activemoma/third_party/sam3 -e activemoma/third_party/contact_graspnet_pytorch`), then
`pip install -e ".[contactgraspnet]"`.

## 4. Build the BEHAVIOR-1K Environment

The episodes run in BEHAVIOR-1K in physics-only mode: nvdiffrast renders the cameras, so GPUs without RTX rendering
can run them.

The H100 installer uses a prepared cache. Place the 26 Isaac Sim 4.5.0 wheels in `$CACHE/isaac-wheels/`,
a clean checkout of the StanfordVL cuRobo fork in `$CACHE/src/curobo-stanfordvl/` at commit `cbaf7d3`, and the two
Kit extensions with their `cache_db.json` in `$CACHE/env/kit-exts-v2/`. The installer header and freeze file
identify the expected inputs. [Installer](../scripts/setup/b1k_h100_install_env.sh) · [Package versions](../scripts/setup/b1k_env/b1k_freeze.txt)

```bash
export CACHE=/path/to/prepared-cache
export B1K_PYTHON="$PWD/activemoma/third_party/b1k/.venv/bin/python"
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=9.0 scripts/setup/b1k_h100_install_env.sh
CUDA_HOME=/usr/local/cuda-12.8 scripts/setup/b1k_h100_setup.sh        # nvdiffrast
```

`b1k_h100_install_env.sh` builds the venv at `activemoma/third_party/b1k/.venv` and reproduces the package set of the
experiments. An entry point then runs in that environment through
`scripts/setup/b1k_h100_run.sh`:

```bash
B1K_PYTHON=activemoma/third_party/b1k/.venv/bin/python OMNIGIBSON_DATA_PATH=<BEHAVIOR-1K datasets> \
    scripts/setup/b1k_h100_run.sh activemoma/envs/launch.py --config-path env_configs/r1pro/vlna_edge_radio_tool.yaml ...
```

## 5. Build the Training and Serving Environment

```bash
scripts/training/vlna_edge_train_env.sh          # .venv-train: ms-swift 4.2.1, transformers 5.8, torch 2.11, vLLM
```

## 6. Perception Servers

The task configs start the SAM 3 and Contact-GraspNet servers themselves (`api_servers` in
`env_configs/r1pro/*.yaml`); their weights come from the respective projects.
