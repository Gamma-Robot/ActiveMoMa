# Third-Party Notices

ActiveMoMa's own code is released under the [MIT License](../LICENSE). This page lists what comes from elsewhere and
the terms that govern it.

## CaP-X

Parts of the framework in `activemoma/`, and of its copy in `real_robot/s1/activemoma/`, are derived from
[CaP-X](https://github.com/Max-Fu/cap-x), which is released under the MIT License, the license of this repository.
Its copyright notice is in [COPYRIGHT](../COPYRIGHT) and applies to those parts.

## Sources Not Included

The sources the code expects under `activemoma/third_party/` (BEHAVIOR-1K, SAM 3, Contact-GraspNet in PyTorch and
cuRobo; see [INSTALLATION.md](INSTALLATION.md#2-place-the-third-party-sources)) are not part of this repository and are
governed by their own licenses. So are the packages `pyproject.toml` and the environment scripts install.

## Models, Weights and Data

The base model Qwen3-VL-8B-Instruct and the weights of the perception models are subject to the terms published by
their providers. The BEHAVIOR-1K assets are under the [BEHAVIOR Data Bundle License
Agreement](https://github.com/StanfordVL/BEHAVIOR-1K): they may be used only for non-commercial academic research and
only within OmniGibson, and may not be redistributed; this repository contains none of them. The released
ActiveMoMa-8B adapter and ActiveMoMa-Data are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
as stated on their Hugging Face pages. The Astribot S1's URDF models and SDK belong to the vendor and are not
included.
