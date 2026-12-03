"""Run BEHAVIOR-1K (OmniGibson) on GPUs without RT cores, such as A100/H100.

Isaac Sim's RTX renderer needs RT cores. In this mode Isaac only steps PhysX, from a Kit experience
without render extensions, and every VisionSensor frame is rasterised by nvdiffrast from the live USD
stage. Robot, task and controller code is unchanged.

Usage: set ``ACTIVEMOMA_B1K_PHYSICS_ONLY=1`` before importing ``activemoma.envs.simulators.r1pro_b1k``, or call
``enable()`` yourself after ``import omnigibson`` and before the first ``og.Environment``.
``scripts/setup/b1k_h100_setup.sh`` builds nvdiffrast into ``.b1k_h100/pylibs``; ``scripts/setup/b1k_h100_run.sh``
sets up the environment and runs an entry point.
"""

from __future__ import annotations

import os

ENV_FLAG = "ACTIVEMOMA_B1K_PHYSICS_ONLY"


def requested() -> bool:
    return os.environ.get(ENV_FLAG, "").lower() in ("1", "true", "yes")


def enable() -> None:
    from activemoma.envs.simulators.b1k_h100.patches import apply

    apply()
