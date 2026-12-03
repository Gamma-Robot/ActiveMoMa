# Third-party sources

`activemoma` expects these sources here; they are not part of this repository.

| Directory | Source | Used for |
|---|---|---|
| `b1k` | BEHAVIOR-1K, https://github.com/StanfordVL/BEHAVIOR-1K; the experiments used the fork https://github.com/qingh097/b1k, with OmniGibson 3.7.2 on Isaac Sim 4.5.0 | the simulator and the six tasks |
| `sam3` | https://github.com/Max-Fu/sam3 (SAM 3) | object detection and segmentation |
| `contact_graspnet_pytorch` | https://github.com/uynitsuj/contact_graspnet_pytorch (Contact-GraspNet in PyTorch) | grasp proposals |
| `curobo` | https://github.com/NVlabs/curobo; the BEHAVIOR-1K environment builds the StanfordVL fork at `cbaf7d3` with the patches in `scripts/setup/b1k_env/` | motion planning |

`scripts/setup/b1k_h100_install_env.sh` builds the BEHAVIOR-1K environment at `b1k/.venv` from these sources;
`scripts/setup/b1k_env/b1k_freeze.txt` lists the package versions of that environment.
