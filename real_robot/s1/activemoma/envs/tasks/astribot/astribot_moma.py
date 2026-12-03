"""Table-top tasks for ActiveMoMa's student on the Astribot S1, with the tool-call prompt the policy was
trained and evaluated with (activemoma/envs/tasks/r1pro/r1pro_vlna_edge.py, the *ToolEnv classes) and the S1's skills
(activemoma/integrations/astribot/skills.py, the same eight tools). _TOOL is copied verbatim, so that the prompt differs
from the simulator's only in the task line. The task lines follow the simulator's wording: the radio task's form for one object on a support, the
three-cans task's form for several objects into a container;
a config can also replace the task through cfg.prompt.

Success on the real robot is judged by the operator; the low level reports no reward.

The first message also carries the agent skills (astribot/agent_skills): lessons from earlier runs
on this robot, between the task line and the tools' documentation. ASTRIBOT_AGENT_SKILLS=off leaves them out.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

from activemoma.envs.tasks.base import CodeExecutionEnvBase

AGENT_SKILLS_DIR = Path(__file__).resolve().parents[4] / "astribot" / "agent_skills"
AGENT_SKILL_SCOPES = ("general", "astribot_s1")  # general methods first, then this robot


def agent_skills_text(root: Path = AGENT_SKILLS_DIR) -> str:
    """The Guidance part of every agent skill (each file's "## Guidance" section, made one line), general/ first, as
    the section the policy's first message carries; "" when there are none or ASTRIBOT_AGENT_SKILLS is off."""
    if os.environ.get("ASTRIBOT_AGENT_SKILLS", "on").strip().lower() in ("off", "0", "false", "no"):
        return ""
    lessons = []
    for scope in AGENT_SKILL_SCOPES:
        for path in sorted((root / scope).glob("*.md")):
            found = re.search(r"^## Guidance[ \t]*\n(.*?)(?=^## |\Z)", path.read_text(), re.S | re.M)
            if found and found.group(1).strip():
                lessons.append("- " + " ".join(found.group(1).split()))
    return "\nLessons from earlier runs on this robot:\n" + "\n".join(lessons) + "\n" if lessons else ""

# Verbatim from activemoma/envs/tasks/r1pro/r1pro_vlna_edge.py (_TOOL), including the robot's name.
_TOOL = """You control a Galaxea R1 Pro wheeled robot in a house through the tools listed below: the Python functions
documented after this text, called by name with keyword arguments. Act one step at a time. Each reply has three
parts, in this order:
Progress: one line on what earlier tool outputs have confirmed so far (for example "1 of 3 cans in the trash can").
Thought: one or two sentences on what to do next and why.
<tool_call>{"name": "<function name>", "arguments": {"<argument name>": <value>, ...}}</tool_call>
Exactly one tool call per reply. After it runs you will see its output, any failure it raised and the current
camera image. Once the tools have confirmed that the task is complete, call done.
Choose the approach() arguments from the image: too close and the object leaves the camera view, too far and the
arm cannot reach it.
"""

_CAN_TASK = 'Task: pick up the can of soda on the table (object name "can of soda", support "table").'
_CANS_TASK = (
    'Task: put the three cans of soda on the table inside the bin on the table (object names "can of soda" and '
    '"bin").'
)
# The first task: the robot starts about 1.5-2 m from the table, upright.
_CUBE_TASK = (
    'Task: put the red cube on the green plate; both are on the table (object names "red cube" and "green plate", '
    'support "table").'
)


# The two-cube task in the three-cans task's form. The first wording, 'put the cube next to the blue plate on the blue plate, and the cube
# on the corner of the table on the green plate' with both named "cube", read as "put the cube next to the blue plate":
# the policy let go beside the plate on purpose. Naming the cubes by colour does not help: SAM3 scores "orange cube",
# "pink cube" and twelve other names within 0.04 for both cubes (the camera sees them as RGB 211,110,108 and
# 193,96,118). So both stay "cube", and where each lies is said apart from where it goes.
_TWO_CUBES_TASK = (
    'Task: two cubes are on the table, one next to the blue plate and one on the corner of the table. Put the cube '
    'that is next to the blue plate onto the blue plate, and put the cube that is on the corner of the table onto the '
    'green plate (object names "cube", "blue plate" and "green plate", support "table").'
)

# The first wording, 'put the banana on the table and the cube to the left of the plate onto the plate', read as
# putting the banana on the table.
_BANANA_CUBE_TASK = (
    'Task: put the banana and the cube that is to the left of the plate onto the plate; all three are on the table '
    '(object names "banana", "cube" and "plate", support "table").'
)


class _AstribotToolEnv(CodeExecutionEnvBase):
    """The S1's tasks: the agent skills after the task line; at the end of a trial the robot settles back into the
    posture it started in."""

    def _get_complete_prompt(self) -> str:
        prompt = super()._get_complete_prompt()
        lessons = agent_skills_text()
        if not lessons:
            return prompt
        # into the run's log (not into what the policy reads): which lessons this run had
        if sys.__stdout__ is not None:
            sys.__stdout__.write(f"[agent skills] {lessons.count(chr(10) + '- ')} lessons from {AGENT_SKILLS_DIR} "
                                 f"(sha256 {hashlib.sha256(lessons.encode()).hexdigest()[:12]})\n")
        task, apis, docs = prompt.partition("\nAPIs:\n")
        return task + lessons + apis + docs

    def end_of_trial(self) -> None:
        api = self._apis.get("AstribotSkillApi")
        if api is not None:
            api.back_to_start_posture()


class AstribotCanToolEnv(_AstribotToolEnv):
    """One object picked up from the table (the simulator's soda and radio tasks)."""

    prompt = _TOOL + _CAN_TASK


class AstribotCansToolEnv(_AstribotToolEnv):
    """Three objects into a container on the table (the simulator's three-cans task, within the arm's reach)."""

    prompt = _TOOL + _CANS_TASK


class AstribotCubeToolEnv(_AstribotToolEnv):
    """The props on the S1's table (red and pink cubes, green and blue plates), reached by driving up to it."""

    prompt = _TOOL + _CUBE_TASK


class AstribotTwoCubesToolEnv(_AstribotToolEnv):
    """Two cubes, each onto its own plate."""

    prompt = _TOOL + _TWO_CUBES_TASK


class AstribotBananaCubeToolEnv(_AstribotToolEnv):
    """A banana and the cube to the left of the plate, both onto the plate."""

    prompt = _TOOL + _BANANA_CUBE_TASK


TASK_ENV = "ASTRIBOT_TASK"


def task_line(text: str) -> str:
    """The prompt's task line from a task description: on one line, with "Task: " in front unless it starts so."""
    text = " ".join(text.split())
    if not text:
        raise ValueError(f"{TASK_ENV} is empty: set it to the task description")
    return text if text.lower().startswith("task:") else f"Task: {text}"


class AstribotTaskToolEnv(_AstribotToolEnv):
    """Any task: the task line from the environment variable ASTRIBOT_TASK."""

    @property
    def prompt(self) -> str:
        return _TOOL + task_line(os.environ.get(TASK_ENV, ""))


__all__ = ["AstribotCanToolEnv", "AstribotCansToolEnv", "AstribotCubeToolEnv", "AstribotTwoCubesToolEnv",
           "AstribotBananaCubeToolEnv", "AstribotTaskToolEnv", "task_line"]
