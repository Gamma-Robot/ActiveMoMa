"""ActiveMoMa: an agent whose vision-language model acts through skills or code, in simulators and on a real robot.

This package provides:
- Gymnasium environments that take the model's reply (tool calls or code) as the action
- The skill APIs, among them the R1 Pro skills in BEHAVIOR-1K, and servers for perception, grasping and motion
  planning
- The runner that plays trials, the export of training data, and the RL stage
- Tyro command-line interfaces
"""

from __future__ import annotations

__path__ = __import__("pkgutil").extend_path(__path__, __name__)  # the rest: activemoma/ of the repository


__all__ = [
    "envs",
    "serving",
    "integrations",
    "utils",
]

__version__ = "0.1.0"
