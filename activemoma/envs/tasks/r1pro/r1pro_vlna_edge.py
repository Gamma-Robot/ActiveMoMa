"""Soda-can and radio pickup, and the long-horizon BEHAVIOR tasks, with the VLNA-Edge
skill harness.

Same scenes, instances, low-level primitives and success checks as the R1Pro pickup tasks (R1ProTrashCodeEnv and
R1ProRadioCodeEnv); only the API (R1ProSkillApi), the prompt and the replanning rule differ. The multi-turn prompt
and replan_on_failure_only live in the YAML configs (env_configs/r1pro/vlna_edge_*.yaml).

The calling strategies compared in (C3) all use these skills:
    vlna_edge_*_oneshot.yaml  one program, never replanned
    vlna_edge_*.yaml          one program, a new call only when a skill fails (ours)
    vlna_edge_*_verify.yaml   one program, and the model checks the result after every program
    vlna_edge_*_react.yaml    one skill call per model call (the *ReActEnv prompts below)
"""

from __future__ import annotations

from activemoma.envs.tasks.base import CodeExecutionEnvBase
from activemoma.envs.tasks.r1pro.r1pro_pickup_radio import R1ProRadioCodeEnv
from activemoma.envs.tasks.r1pro.r1pro_pickup_trash import R1ProTrashCodeEnv

_PROGRAM = """You control a Galaxea R1 Pro wheeled robot in a house through the Python skills listed below.
Write one Python program in a ```python block that completes the task, and end it with done() once the
skills have confirmed success. Every skill checks its own result and raises SkillFailure when it fails. Do
not catch SkillFailure: the program stops there, and you will be shown the error and the current camera
image and asked for a program that continues from the current state.
Choose the approach() arguments from the image: too close and the object leaves the camera view, too far
and the arm cannot reach it.
"""

# Tool-call replies (REAL, arXiv 2607.13653; Guava): one call per reply in Qwen's native tool-call form, with a progress
# note and a thought first; the harness runs it as the Python call of the same skill (activemoma/utils/tool_calls.py).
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

_TRASH_TASK = 'Task: pick up the blue can of soda on the floor (object name "blue can of soda").'
_RADIO_TASK = 'Task: pick up the red radio on the table (object name "red radio", support "table").'


class R1ProTrashEdgeEnv(R1ProTrashCodeEnv):
    """Soda-can pickup driven through R1ProSkillApi."""

    prompt = _PROGRAM + _TRASH_TASK
    # R1ProTrashCodeEnv's oracle plan in skills, with its stance rule (0.7 m, straight on).
    oracle_code = """find("blue can of soda")
approach("blue can of soda", distance=0.7, angle=0.0)
pick("blue can of soda")
done("holding the blue can of soda")
"""


class R1ProRadioEdgeEnv(R1ProRadioCodeEnv):
    """Radio pickup driven through R1ProSkillApi."""

    prompt = _PROGRAM + _RADIO_TASK
    # R1ProRadioCodeEnv's oracle plan in skills, with its stance rule (0.3 m off the nearest table edge).
    oracle_code = """find("red radio")
approach("red radio", support="table", standoff=0.3, shift=0.0)
pick("red radio")
done("holding the red radio")
"""


# ---------------------------------------------------------------- long-horizon tasks (group B)
# The 2025 BEHAVIOR challenge activities, scored by their BDDL goal (1 when it holds, otherwise the challenge
# Q-score): the configs build the low-level env with bddl_goal=True. Instances: the challenge's 20 public test
# instances per task for evaluation (metadata/test_instances.csv), others for training and development.

_ROOMS_LOWER = "The house has these rooms: bathroom, corridor, garage, garden, kitchen, living room."

# The challenge's own instruction (behavior.stanford.edu/challenge task 1), which says where the cans and the trash
# can are; MobiAgent and the challenge baselines use it too.
_TRASH_ALL_TASK = (
    'Task: put the three cans of soda from the living room inside the trash can in the kitchen (object names '
    '"can of soda" and "trash can"). ' + _ROOMS_LOWER
)
_EGGS_TASK = (
    'Task: take the three Easter eggs out of the wicker basket on the lawn and hide them on the lawn next to one '
    'tree, out of the basket (object names "easter egg", "wicker basket" and "tree"). ' + _ROOMS_LOWER
)
# The corridor has a second white cubby unit, a 5.4 m wall unit along it, which SAM3 also takes for a "white cubby
# shelf": from a start in the corridor's north half it scored 0.81 and the hall tree 0.72 (instance 28), and 17 of the
# 20 public test instances start in that half. Placing on it does not count. The prompt says which one is meant, and
# find/search(..., other_than=[x, y]) pass over the other.
_SHOES_TASK = (
    'Task: put the two sandals and the two sneakers lying on the corridor floor onto the hall tree, off the floor, '
    'each pair side by side. The hall tree is the white cubby shelf standing at the end of the corridor, with a low '
    'cabinet at its foot; the long white wall unit along the corridor is not it (object names "sandal", "sneaker", '
    '"white cubby shelf" and "white low cabinet"). ' + _ROOMS_LOWER
)


# setting_mousetraps (house_double_floor_upper), a candidate to replace bringing_in_wood: the four mousetraps (11 x 5 x
# 2 cm) from the top of a bathroom cabinet onto the floor, at least two under or next to the sink. SAM3 finds "mouse
# trap" (as one word, nothing) and also takes the toilet for a "sink" (name probe).
_ROOMS_UPPER = "The house has these rooms: bathroom (two), bedroom (three), living room."
_MOUSETRAPS_TASK = (
    'Task: take the four mousetraps off the cabinet in the bathroom and set them on the bathroom floor, at least two '
    'of them under or next to the sink (object names "mouse trap", "cabinet" and "sink"). ' + _ROOMS_UPPER
)

class R1ProTrashAllEdgeEnv(CodeExecutionEnvBase):
    """picking_up_trash as the challenge scores it: all three cans of soda inside the trash can."""

    prompt = _PROGRAM + _TRASH_ALL_TASK
    # The trash can is in view at the start; approach() goes back to where it was seen.
    oracle_code = """find("trash can")
for _ in range(3):
    search("can of soda", "living room")
    approach("can of soda", distance=0.7, angle=0.0)
    pick("can of soda")
    approach("trash can", distance=0.6, angle=0.0)
    place("trash can", height=0.05)
done("put the three cans of soda in the trash can")
"""


class R1ProShoesEdgeEnv(CodeExecutionEnvBase):
    """putting_shoes_on_rack: the four shoes on the hall tree, none touching the floor."""

    prompt = _PROGRAM + _SHOES_TASK
    # SAM3 does not know "hall tree". "white cubby shelf" picks it out (0.64-0.72; the white cabinet by the front
    # door 0.09) and is remembered; in front of it, "white low cabinet" is its bench (0.55; wall shelves 0.25).
    # The goal also wants each pair side by side (BDDL nextto: bounding boxes within about 5.5 cm for shoes), so
    # the shoes go in a row along the cabinet, the sneakers to its left and the sandals to its right. Up close the
    # cabinet itself is detected unreliably, so the release is placed relative to the shelf above it: the cabinet
    # top is 0.55 m high and reaches about 0.15 m further out than the middle of the shelf.
    oracle_code = """find("white cubby shelf")
for shoe, sideways in [("sneaker", -0.26), ("sneaker", -0.13), ("sandal", 0.13), ("sandal", 0.26)]:
    find(shoe)
    approach(shoe, distance=0.65, angle=0.0)
    pick(shoe)
    approach("white cubby shelf", distance=0.9, angle=0.0)
    place("white cubby shelf", height=0.05, top=0.55, beyond=-0.15, sideways=sideways)
done("put the two sneakers and the two sandals side by side on the hall tree")
"""


class R1ProEggsEdgeEnv(CodeExecutionEnvBase):
    """hiding_Easter_eggs: the three eggs out of the basket and on the lawn next to one tree (BDDL nextto is
    generous for a tree: within a sixth of the two objects' mean size)."""

    prompt = _PROGRAM + _EGGS_TASK
    oracle_code = """search("wicker basket", "garden")
find("tree")
for _ in range(3):
    approach("wicker basket", distance=0.6, angle=0.0)
    pick("easter egg")
    approach("tree", distance=1.0, angle=0.0)
    place("tree", height=0.05, top=0.0, beyond=-0.5)
done("took the three Easter eggs out of the basket and put them on the lawn next to a tree")
"""


class R1ProMousetrapsEdgeEnv(CodeExecutionEnvBase):
    """setting_mousetraps: the four mousetraps on the bathroom floor, two of them under or next to the sink."""

    prompt = _PROGRAM + _MOUSETRAPS_TASK
    oracle_code = """for _ in range(4):
    find("mouse trap")
    approach("mouse trap", support="cabinet", standoff=0.3)
    pick("mouse trap")
    find("sink")
    approach("sink", distance=0.8, angle=0.0)
    place("sink", height=0.05, top=0.0, beyond=-0.3)
done("set the four mousetraps on the floor next to the sink")
"""


# ---------------------------------------------------------------- tool-call variants (reply_format: tool_call)
class R1ProTrashEdgeToolEnv(R1ProTrashEdgeEnv):
    """Soda-can pickup with tool-call replies."""

    prompt = _TOOL + _TRASH_TASK


class R1ProRadioEdgeToolEnv(R1ProRadioEdgeEnv):
    """Radio pickup with tool-call replies."""

    prompt = _TOOL + _RADIO_TASK


class R1ProTrashAllEdgeToolEnv(R1ProTrashAllEdgeEnv):
    """picking_up_trash (all three cans) with tool-call replies."""

    prompt = _TOOL + _TRASH_ALL_TASK


class R1ProShoesEdgeToolEnv(R1ProShoesEdgeEnv):
    """putting_shoes_on_rack with tool-call replies."""

    prompt = _TOOL + _SHOES_TASK


class R1ProEggsEdgeToolEnv(R1ProEggsEdgeEnv):
    """hiding_Easter_eggs with tool-call replies."""

    prompt = _TOOL + _EGGS_TASK


class R1ProMousetrapsEdgeToolEnv(R1ProMousetrapsEdgeEnv):
    """setting_mousetraps with tool-call replies."""

    prompt = _TOOL + _MOUSETRAPS_TASK
