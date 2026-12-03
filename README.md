<div align="center">

<h1>
  <a href="https://activemoma.github.io/"><img src="https://activemoma.github.io/static/images/logo.webp" alt="ActiveMoMa project website" width="96" height="96"></a><br>
  ActiveMoMa: Distilling Verified Active Recovery for Efficient Agentic Mobile Manipulation
</h1>

<img src="assets/teaser.png" alt="ActiveMoMa teaser" width="92%">

<p>
  <a href="https://activemoma.github.io"><img src="assets/badges/project.svg" alt="ActiveMoMa project page" width="140"></a>
  <a href="https://arxiv.org/pdf/2612.03729"><img src="assets/badges/paper.svg" alt="Read the ActiveMoMa paper (PDF)" width="140"></a>
  <a href="https://huggingface.co/GammaRobotics/ActiveMoMa"><img src="assets/badges/model.svg" alt="ActiveMoMa-8B model" width="140"></a>
  <a href="https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data"><img src="assets/badges/dataset.svg" alt="ActiveMoMa-Data dataset" width="140"></a>
</p>

</div>

## 🏠 Overview

Vision-language agents for mobile manipulation are increasingly distilled from frontier models into compact students
that run locally. After a skill fails, such a student must decide whether to retry the failed target with other
parameters or to replan, that
is, to leave the target and complete the task another way, and distillation gives it the teacher's answer, which
nobody has tried. ActiveMoMa takes this recovery decision from execution instead.

<p align="center">
  <img src="assets/overview.png" alt="Verified distillation and deployment" width="96%">
</p>

### Highlights

- **Verified recovery decision.** At the student's own failure states, candidate retries proposed by the teacher, by
  the student and by a grid over the skill's parameters are executed from saved simulator snapshots; the label is the
  best passing retry, or a replan where no retry passes.
- **Verified skill parameterization and replan target.** Where executions refute the teacher's parameters, the teacher
  answers again with the outcomes in view; candidate replans are executed as well, and the best becomes the label.
- **Results.** ActiveMoMa, an 8B model, calls eight skills that perceive from the camera, plan the arm's motion and
  grasp with the fingers. In the paper it replans at 54% of the unrecoverable and 13% of the recoverable states of the
  decision test (its teacher, GPT-6 Astra, at 38% and 24%), scores 72.4% on unseen instances of six BEHAVIOR-1K tasks
  (the teacher 73.4%), decides in 1.65 s per call on one RTX 5090, and carries active recovery over to a real robot.

## 📖 News

This repository contains the agent, task configurations, and scripts for distillation, training, evaluation, and
Astribot S1 deployment. The ActiveMoMa model and dataset are available separately on Hugging Face.
[ActiveMoMa-8B](https://huggingface.co/GammaRobotics/ActiveMoMa) · [ActiveMoMa-Data](https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data)

### Release TODO

- [ ] Enable the code, model, and dataset buttons on the project website.
- [ ] Document how to populate the H100 installer's cache from upstream packages and verify the Quick Start
  on a fresh GPU machine.

---

## 📋 Table of Contents

- [🏠 Overview](#-overview)
- [📖 News](#-news)
- [Release TODO](#release-todo)
- [📚 Installation](#-installation)
- [🤗 Downloads](#-downloads)
- [📁 Layout](#-layout)
- [🚀 Quick Start](#-quick-start)
- [🚆 Training](#-training)
- [📊 Evaluation](#-evaluation)
- [🤖 Real Robot](#-real-robot)
- [🔗 Citation](#-citation)
- [👏 Acknowledgements](#-acknowledgements)
- [📄 License](#-license)
- [📬 Contact](#-contact)

## 📚 Installation

Follow the [installation guide](docs/INSTALLATION.md) to set up the agent, the BEHAVIOR-1K simulator, and the training
and serving environment.

## 🤗 Downloads

The [downloads guide](docs/DOWNLOADS.md) lists the released student, the decision test, the base model and the
simulator assets.

## 📁 Layout

```text
activemoma/              # the agent: skills, tasks, harness, simulator interface, perception servers
env_configs/r1pro/       # the six BEHAVIOR-1K tasks
scripts/
├── setup/               # the BEHAVIOR-1K environment
├── distillation/        # verified distillation: failure states, executed candidates, labels
├── training/            # LoRA training of the student
├── evaluation/          # runs on the unseen instances and their scores
└── serving/             # the student's servers
real_robot/s1/           # the deployment on an Astribot S1
```

The scripts expect the repository at `/workspace/ActiveMoMa` and their data under `/data/activemoma`. `vlna_edge` is
the code name of the harness and of the student in file, config and server names.

## 🚀 Quick Start

After [installation](docs/INSTALLATION.md) and the [downloads](docs/DOWNLOADS.md), run from the repository root:

```bash
# Terminal 1: serve ActiveMoMa with vLLM
scripts/serving/vlna_edge_serve.sh

# Terminal 2: run ActiveMoMa on one Easter-egg episode (instance 26)
scripts/setup/b1k_h100_run.sh activemoma/envs/launch.py \
    --config-path env_configs/r1pro/vlna_edge_eggs_tool.yaml --total-trials 26
```

The configs of the other five tasks are in `env_configs/r1pro/`. The scripts assume the paths of the guides
(`/data/activemoma`); their headers name the variables that change them.

## 🚆 Training

Verified distillation collects the student's failure states, executes candidate replies from saved simulator
snapshots and labels each state with what the outcomes support; the student is then trained with LoRA. The
[training guide](docs/TRAINING.md) gives the commands.

## 📊 Evaluation

The [evaluation guide](docs/EVALUATION.md) runs a policy on the 120 unseen instances and scores the runs. The decision
test (154 failure states with the outcomes of the executed candidates, the stored replies of the paper's models and a
scorer) is part of the dataset [ActiveMoMa-Data](https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data),
which also holds the 1,421 failure states collected for verified distillation.

## 🤖 Real Robot

[`real_robot/s1/`](real_robot/s1) is the deployment on an Astribot S1: the same eight skills on the real robot, the
environment that drives it, the robot-side client and the configs of the paper's real-robot tasks
([its README](real_robot/s1/README.md)).

## 🔗 Citation

If you use ActiveMoMa in your work, please cite the paper. [arXiv record](https://arxiv.org/abs/2612.03729) · [Citation metadata](CITATION.cff)

```bibtex
@article{qian2026activemoma,
  title   = {{ActiveMoMa}: Distilling Verified Active Recovery for Efficient Agentic Mobile Manipulation},
  author  = {Qian, Lin and Huang, Yuehao and Li, Xinhai and Zhang, Xiaotao and Cui, Xuanrui and Yin, Hujun and Bai, Chenjia and Li, Xuelong},
  journal = {arXiv preprint arXiv:2612.03729},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.03729}
}
```

## 👏 Acknowledgements

The agent framework in this repository and its R1 Pro interface build on [CaP-X](https://github.com/Max-Fu/cap-x), and
the simulated experiments use the OmniGibson simulator and the household tasks of
[BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K). We would like to thank the authors of CaP-X and BEHAVIOR-1K
for their contributions to the community.

We also thank the authors of [SAM 3](https://github.com/facebookresearch/sam3),
[Contact-GraspNet](https://github.com/NVlabs/contact_graspnet) and [cuRobo](https://github.com/NVlabs/curobo), which
the skills use for perception, grasping and motion planning, and of [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
the base model of our student.

## 📄 License

The code is released under the [MIT License](LICENSE); its copyright notices are in [COPYRIGHT](COPYRIGHT), and
[Third-Party Notices](docs/THIRD_PARTY_NOTICES.md) lists what comes from where. The model ActiveMoMa-8B and the data
ActiveMoMa-Data are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial
use. The third-party sources the code expects and the base model are subject to the terms of their providers.

This repository contains no BEHAVIOR-1K data. Running episodes needs your own BEHAVIOR-1K installation, whose
assets are under the [BEHAVIOR Data Bundle License Agreement](https://github.com/StanfordVL/BEHAVIOR-1K) (non-commercial
academic research only). The simulation renderer caches processed copies of the scene textures in
`.b1k_h100/texcache`; keep that cache local and do not redistribute it.

## 📬 Contact

Questions, suggestions, and bug reports are welcome through [GitHub issues](https://github.com/Gamma-Robot/ActiveMoMa/issues) and [discussions](https://github.com/Gamma-Robot/ActiveMoMa/discussions).

For research collaborations or other inquiries, contact Lin Qian at [lin.qian@manchester.ac.uk](mailto:lin.qian@manchester.ac.uk).
