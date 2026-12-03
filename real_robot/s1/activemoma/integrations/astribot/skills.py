"""ActiveMoMa's tools on the Astribot S1.

The student was trained with the eight tools of activemoma/integrations/r1pro/skills.py on the R1 Pro in
BEHAVIOR-1K. AstribotSkillApi offers the same tools with the same names, signatures and documentation, so the prompt
the policy reads is the one it was trained on: the documentation is loaded verbatim from astribot/r1pro_skill_docs.txt,
the "APIs:" section of a recorded evaluation prompt (the teacher's runs, identical across tasks). The reports and errors keep the simulator's
wording. Underneath, the tools run on the S1's head camera, chassis and left arm through AstribotControlApi: SAM3 and
Contact-GraspNet (served on the Orin, astribot/orin_perception/run.sh), and end-effector pose, gripper, base and
posture commands that the robot side (activemoma_robot/astribot_client.py --live, sdk_arm.py) plans, checks and executes.

Navigation: approach drives the base to a stance facing the edge of
the object's support square on (as the simulator's table_edge_stance), out from it, standing a little
to the object's right so the left arm reaches it. On the way the robot stays as it started, the head looking where it goes; near the stance
approach takes the working posture for the platform (WORK_POSTURE_WITHIN_M), and it never drives with the arm out from
that pose or from where it started. The camera poses the robot reports are in its chassis frame, which moves with the base, so these
tools keep the base pose of the episode (dead reckoning from the confirmed moves) and report positions in the frame the
episode started in, as the simulator's world frame stays put. go_to only accepts the one room, and search looks from
where the robot stands (one spot).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from activemoma.integrations.astribot import hand_look
from activemoma.integrations.astribot import navigation as nav
from activemoma.integrations.astribot import reach as reach_map
from activemoma.integrations.astribot.control import AstribotControlApi
from activemoma.integrations.astribot.measured import SCATTER, Measured
from activemoma.integrations.astribot.name_check import UNTOLD
from activemoma.integrations.astribot.scene import SceneMap
from activemoma.integrations.base_api import TASK_DONE_SENTINEL

DOCS_PATH = Path(__file__).resolve().parents[3] / "astribot" / "r1pro_skill_docs.txt"
ROOM = "lab"  # the one room; tasks on the S1 name no rooms
SAM3_MIN_SCORE = 0.3  # as in the simulator's skills: false detections there scored 0.13-0.17
# From far SAM3 gives what a name means only a low score: 5 m off, the two yellow blocks of one run were
# its two best results for "yellow block", at 0.10 and 0.09. Such a result counts once SAM3 itself confirms it on a closer
# look (_closer_look): the image around it magnified, as though seen from nearer, judged by SAM3_MIN_SCORE like any other.
# On recorded frames, magnified so: the blocks 0.30-0.41, a tree's trunk 0.00-0.01, the base of an emergency stop 0.32.
# Going by the colour the name says instead, with thresholds set after single runs, took yellow things on the
# floor and on a wall for blocks. The look: the best CLOSER_LOOKS low results (a time budget, about
# 1 s each), CLOSER_MARGIN times their size around them, no less than CLOSER_MIN_HALF_PX each way, magnified to
# CLOSER_SIZE_PX across (as tested on those frames).
CLOSER_LOOKS, CLOSER_MARGIN, CLOSER_MIN_HALF_PX, CLOSER_SIZE_PX = 3, 2.0, 80, 1000
# What a closer look is for: a thing SAM3 saw too small to judge. It reads an image scaled to SAM3_INPUT_PX in patches of
# SAM3_PATCH_PX (the model on the Orin: sam3/model_builder.py, img_size 1008, patch_size 14), so in a 1280-pixel view a
# patch covers 18 pixels, and what is under SEEN_SMALL_PATCHES of them across (36 pixels: a 5 cm cube from 0.8 m on) is
# a blob to it, as to the VLM under two of its tokens (name_check.MIN_TOKENS). A low result already larger than that
# was judged at full resolution, and magnifying it tells nothing new. Measured on real frames (72 requests):
# closer looks lifted the far cubes (9 to 25 pixels: 0.03-0.19 to 0.61-0.80,
# what finds them at all from 4 m); of 14 on larger low results in far frames none lifted, and at the table 16 of 18
# went to such, the five that "lifted" being other things nearby or second masks of the same one.
SAM3_INPUT_PX, SAM3_PATCH_PX, SEEN_SMALL_PATCHES = 1008, 14, 2
# What a thing is comes from the image; where it is, from depth only where the depth camera measures it: on most of it (more
# than half of its pixels not on the robot) and at least MEDIAN_MIN_POINTS (their median outlasts one stray point). The depth
# camera gives nothing where it does not reach, and its view is narrower than the colour camera's: one run
# measured a yellow folder at the image's edge, depth on a corner of it mixed with the wall behind, as 0.98 m across and 1.13
# m up, and the plate 5.4 m off at 0.51 m up from a few points. Otherwise only its direction is known (rough), and no distance
# is guessed (from the depth around it, often the wall behind, or from the table or floor
# the camera's line through it would meet). The direction is kept as a point FAR_POINT_M out along the camera's line through
# it, a direction only: reports give the bearing, approach goes that way until the object is measured, and a later sighting in
# that direction (within ROUGH_SIDE_SHARE of how far along it lies) is that object. No depth has two causes, and the frame
# tells them apart. Within the depth camera's view but beyond its reach, the thing is far: its direction only, no head turn.
# Outside its view, at the image's edges, the depth camera never looked at it. A thing rests on something at or above the
# floor, so along the camera's line it lies no farther than where that line meets the floor (Detection.floor_m); that within
# the depth camera's reach, and still no depth on it, it lies outside the view (or is dark or shiny): find, search and
# approach point the camera at it and look again, once (_look_again); still no depth, it stays its direction only. That beyond
# the reach, a look need not measure it: as far, wherever in the image. The floor only bounds it: no position comes from it.
# The reach is measured, not set (_note_reach): the farthest the camera has given depth in this run, on at least MIN_POINTS
# pixels of a frame, as a detection needs to count as seen; a run starts with the head raised over the room, where that shows
# how far the depth goes. Before any frame has given depth, none: nothing is looked at again (a camera that has given none
# would give none on a second look).
MEDIAN_MIN_POINTS, FAR_POINT_M, ROUGH_SIDE_SHARE = 3, 10.0, 0.1
MIN_POINTS = 30  # depth points a detection needs before it counts as seen
SMALL_PASS_M, LARGE_PASS_M = 0.15, 1.0  # other_than radius for small objects and for furniture (as in the simulator)
LARGE_OBJECT_M = 0.5
HAND_RADIUS_M = 0.12  # detections this close to the gripper while it holds something are the held object
HELD_HALF_DEFAULT_M = 0.03  # _room_note: half a held object's size when its shape is unknown
# Where place lets go (_release_spots) comes from the target's own points and this run's measurements, whatever the target.
# Its surface is the median height of its points and its own height noise their robust spread about that, no finer than
# DEPTH_STEP_M (the depth image's unit). Within NOISE_SIGMAS of that noise a point is on its surface (its flat part); higher,
# it is its rim or walls, or, where the target itself is lower, something lying on it. The held object's middle stays on the
# flat part by as much as this run's landings miss by (measured.landing_m), all of it within the target's extent, and that
# far from what lies there besides their sizes; the grid is a third of that. The point asked for when the held object fits
# there; else the best of the grid's, where it leaves room for as many more of its size as anywhere does.
DEPTH_STEP_M, NOISE_SIGMAS = 0.001, 3.0
# place plans the arm for up to RELEASE_TRIES release points, best first, as far apart as landings miss by (_release_spots)
RELEASE_TRIES = 4
SHOULDER_Y_M = 0.18  # the arm's shoulder this far to its side of the base's centre (arm model)
# place goes down so that the held object, as the head camera sees it from above the release point, comes over where it is
# to land (_aimed): HELD_SEEN_M at most from the hand, from HELD_SEEN_POINTS depth points. In one run the hand let
# go 2 cm from the plate's middle, the block landed 8 cm from it, one end over the rim. The fingers close it onto their
# middle, so what the camera and the arm's model disagree on along that way stays, unlike along the fingers, where it
# cancels between grasp and release; only the camera sees both at once. So each such look and each landing the head camera
# sees measures that disagreement along the fingers' opening (_offset_sample, Measured "camera_hand_m"): pick aims its
# grasps by the run's estimate of it, and place by it when the held object is hidden. A look's shift is not
# believed past what the camera–arm offset, the arm's end error
# and the held object's own size account for; and a hidden one goes by the robust estimate from all of them
# (Measured.centre), not by the last landing's miss alone.
HELD_SEEN_M, HELD_SEEN_POINTS, HELD_SEEN_SHARE = 0.2, 30, 0.5
# After letting go, the empty hand up and to its own side, out of the camera's line of sight to the target, before looking
# where the object landed the hand comes in this far along the grasp's approach axis (goto_pose z_approach), over 0.10:
# a joint path sags up to 5 cm below its lower end on the way there, which has to stay ARM_CLEAR_M above what
# stands there. Farther, by PRE_RISE_MAX_M at most, to end PRE_SAG_M more than that above what stands around the target
# (_ways_in).
PREGRASP_M, PRE_SAG_M, PRE_RISE_MAX_M, PRE_RISE_MIN_DOWN_M = 0.13, 0.03, 0.15, 0.05
LIFT_M = 0.10  # straight up after a grasp and after a release
# The held object as the arm planner keeps it clear of the table: at most this many of its points, from within this far
# of its middle (one point under the hand let a 17 cm banana swing its end into the table)
HELD_SHAPE_POINTS, HELD_SHAPE_MAX_M = 32, 0.2
# a lift the robot side stopped this close to its target has lifted the object (1.0 cm in one run; in another 2.2 cm
# short of 10 cm, the banana held, and the failure it reported had the policy pick it again)
LIFT_SHORT_OK_CM = 5.0
# place holds the object as it was grasped, turned about the vertical by these (degrees, the fewest first) when the arm
# cannot otherwise get over the target: the object comes down upright whichever
PLACE_YAWS_DEG = ((0,), (15, -15), (30, -30))
# The posture follows the platform and the target:
# - on the way the robot stays as it started, the head looking where it goes;
# - within WORK_POSTURE_WITHIN_M of the stance it takes the working posture: the torso as the robot stands, the head down,
#   the arms in their working pose, raised if need be so that the grippers are HAND_OVER_PLATFORM_M above the platform;
# - a reach bends the torso as far as the target asks, in the order of reach.CONFIGS (the waist first, the legs only where
#   that does not do), TORSO_OPTIONS of them at most around what the reach map says, and straightens on the way back;
# - on its way the hand stays ARM_CLEAR_M above what the camera saw standing there, and back from the platform first goes out
# to the arm's own side
#   (ArmPlanner.route_home) after letting go, unless it is within HOME_NEAR_M of its working pose or not inside of it by more
#   than OWN_SIDE_M. Less than WORK_POSTURE_LEG_M more than WORK_POSTURE_WITHIN_M to go is no drive of its own.
WORK_POSTURE_WITHIN_M, WORK_POSTURE_LEG_M, HAND_OVER_PLATFORM_M, ARM_CLEAR_M = 0.8, 0.6, 0.12, 0.06
TORSO_OPTIONS, HOME_NEAR_M, OWN_SIDE_M = 6, 0.12, 0.02
LOOK_BEFORE_M = 1.0  # less than this of the way seen: a look along it first, not a short leg (else 0.64 m legs)
# What the run remembers having seen, for find's recall and its count (_note_last_seen): seen from within SIGHT_NEAR_M, where
# it is; from farther, somewhere within SIGHT_ROUGH_SHARE of the distance (the student in the simulated room: a cube seen
# from 4 m, 0.13 m from where it really lay, counted as a third one, and it searched on after placing both).
SIGHT_NEAR_M, SIGHT_ROUGH_SHARE = 1.5, 0.12
POSTURE_CLEAR_M = 0.1  # a posture move taking the arms farther forward than they are needs this much more room ahead
TORSO_HOME_TOL_RAD = 0.05  # the torso counts as back where it was at the working pose within this
MAX_GRASPS = 5  # grasp candidates pick tries, best Contact-GraspNet score first
GRASP_CALLS = 3  # Contact-GraspNet calls at most, until MAX_GRASPS usable candidates
# A grasp whose gripper would come within GRIPPER_MARGIN_M of the allowed lowest height (gripper_min_z) is moved back
# along its approach, as long as GRASP_MIN_DEPTH_M of the object stays between the fingers (three of five grasps
# on the 5 cm cube reached 1-20 mm below that height with the table at about 0.75 m; the limit was set for 0.72 m).
GRIPPER_MARGIN_M, GRASP_MIN_DEPTH_M = 0.003, 0.015
# A pick's own floor: the gripper may go down to this far above the surface its object stands on (the object's bottom),
# never below gripper_min_z_floor (_pick_floor)
GRIPPER_ABOVE_SURFACE_M = 0.01
# Grasps from above across a box's sides, tried before Contact-GraspNet's (whose grasps on a cube leaned the
# wrong way and put the low finger into the table): for objects whose top is at most BOX_MAX_SIDE_M across one way,
# BOX_GRASP_DEPTH_M below the top, leaning BOX_LEANS_DEG away from the robot about the fingers' axis, so the fingertips
# stay level. At one stance, straight down was out of the left arm's reach every way round, and leaning 10-30
# deg with the fingers across the left and right sides was within it (arm_planner, live arm and torso state).
BOX_MAX_SIDE_M, BOX_GRASP_DEPTH_M, BOX_LEANS_DEG = 0.08, 0.02, (20, 30, 10, 0)
GRASP_DEPTH_M = 0.12  # Contact-GraspNet origin to the grasp point, as in FrankaControlApi.sample_grasp_pose
# After a grasp, the object seen on the table this close to where it was grasped (and less than STAYED_Z_M above its
# height there) stayed behind; a held object is up at the hand.
STAYED_M, STAYED_Z_M = 0.10, 0.04
HOME_TOL_M = 0.05  # the hand counts as at the arm's pretask pose within this
ARM_PRETASK_TOL_RAD = 0.15  # with no home pose recorded yet, the hand counts as at its pretask pose within this turn
LANDED_SEARCH_M = 0.4  # where to look for a released object around the release point
# place lets go of the object's bottom at most this far above the target's top under it (the policy asks for 0.05-0.1:
# the cubes tumbled in), and lets go where the way down settles this near the release point: the
# object's bottom is then no more than the two together above the target's top. Settled farther off it keeps hold, and
# says how far: why the arm settled there is not measured
RELEASE_HEIGHT_M, RELEASE_CONTACT_CM = 0.02, 2.0
# The wrist camera, when activemoma_astribot.json wrist_camera enables it (off: the MoMa policy was trained without one): place
# looks with it, from where the lift after the release left the hand, at where it let go, which the hand hides from the
# head camera. Its pose (the arm's endpoint and the camera's mounting) put the table 3-5 cm off where the head camera has
# it; the target seen by both cameras gives that shift (_wrist_shift).
WRIST_WAIT_S = 1.5  # how long place waits for a wrist camera frame taken after the lift
WRIST_SHIFT_MAX_M = 0.10  # a shift between the cameras larger than this is a mismatch, not the pose's error
WRIST_SAME_M = 0.03  # points the two cameras both saw: within this of each other once shifted, and of the wrist's depth
WRIST_BORDER_PX = 4  # head points the wrist camera saw: inside its image by this margin
WRIST_PAIRS_LOG = Path(__file__).resolve().parents[3] / "outputs" / "astribot_wrist_pairs.jsonl"  # for a later fit
REPEATED_ANSWERS = 3  # ... and one giving the same answer to the same arguments this often in a row
ALSO_SEEN_SHARE = 0.75  # find lists other detections by the same name scoring at least this share of the best one
ODD_SIZE_RATIO = 2.5  # find and search say when an object is this many times the size of those seen by its name before
SAME_OBJECT_M = 0.3  # a fresh detection this close to a remembered position is that object again
OUTLINE_SHARE = 0.7  # a target in view covering less than this share of its fullest view is laid out on that
SIDE_MIN_M = 0.05  # find's report says left/right (nearer/farther) of another object only past this offset
# spatial memory (_keep_view): every view of the run is kept, one per viewpoint (camera within VIEW_SAME_M and
# VIEW_SAME_RAD of another); objects by a name seen in them within SAME_INSTANCE_M of each other are one;
# IN_VIEW_MARGIN_PX inside the image is "in view now". When the view now does not show a thing, find and search look
# for it in the newest RECENT_VIEWS of them (and in older ones already looked through for it) before the head turns,
# and in all the rest once a look around has not shown it either (_seen_elsewhere). With only KEPT_VIEWS = 4
# kept, fewer than one look around takes, in one run the purple cube stood in the view of call 1
# (SAM3 0.91 on 733 pixels, asked of the saved picture afterwards), ten calls later the search for it found none of
# those views left, and the base set off for other table tops.
RECENT_VIEWS, VIEW_SAME_M, VIEW_SAME_RAD, SAME_INSTANCE_M, IN_VIEW_MARGIN_PX = 4, 0.15, 0.2, 0.1, 20
# The gripper's reading after it has closed (the robot's gripper joint state, last entry of robot_joint_pos; the SDK's 0
# open .. 100 closed) measures how wide what stands between the fingers is. Every closing of the collected runs
# (81 in 33 runs, the robot side's log): on nothing 97.709 to 97.751 (11 closings, GRIPPER_ON_NOTHING); on the
# 5.0 cm foam cubes 51.3 to 58.2, 53.5 on average (39); on the 3.2 cm wide LEGO bricks 67.4 to 70.7, 68.8 on average
# (17): 885 and 906 of the reading a metre of width (GRIPPER_PER_M).
# One line drawn at 80, above which the closed gripper "holds nothing", fails: one run closed on a wad
# of tissue four times, pressed flat between the fingers (94.1, 91.9, 80.1, 77.2: 0.4 to 2.3 cm), took three of them for
# nothing and let it go again; another closed three times on the rim of the plate the cube lay on (90.2, 84.9,
# 83.9), "nothing" each time. Now: closed on nothing is the reading closings on nothing give; anything else is something
# between the fingers, that wide, and whether it is the object asked for the camera says when the width does not
# (_holding). None: no reading is used (holding is then judged by the view).
GRIPPER_ON_NOTHING: tuple[float, float] | None = (97.709, 97.751)
GRIPPER_PER_M = 890.0
# Looking around: once the second cube lay at the edge of the view, outside the depth camera's coverage, and eight
# finds and searches in a row missed it; the simulator's find turns on the spot. find and search turn the head
# LOOK_PANS_RAD from the front when the object is not in view, left first, the tilt as it is: the depth camera sees 65 deg
# across (the colour camera 81), so the three views cover about 130 deg, each overlapping the next by about 30. The head
# faces the front again afterwards. approach turns it towards a remembered object out of view (at most LOOK_MAX_PAN_RAD) to
# see the support there, and back to the front before the base moves.
LOOK_PANS_RAD, LOOK_MAX_PAN_RAD = (0.6, -0.6), 0.9
# The head counts as facing the front (or where it was sent) within this: it stops about 0.04 rad short of what it is
# told (in each of eight measured pretask moves), which a 6 deg turn of the view leaves of no account. Head commands
# send only the pan; the robot side keeps the tilt.
HEAD_FRONT_TOL_RAD = 0.1
HEAD_SHORT_RAD = 0.08  # the head stops about 0.03 rad short of a tilt it is sent to; within this it is that tilt
# The pan axis stands on the torso's end this far up its z axis (URDF astribot_head_fixed_joint), and the camera about
# 0.19 m ahead of it: the bearing to turn by is the object's from the axis, not from the camera (6-16 deg
# too far otherwise).
HEAD_AXIS_ABOVE_TORSO_END_M = 0.1229
# After a pick the arm stays where it lifted the object. While something is held, approach leaves the base and the arm as
# they are when place can let go over the target from here (a release PLACE_CHECK_HEIGHT_M above its middle, the policy's
# usual height); otherwise the arm goes back first, as the base never drives with the arm out. Out of its working pose the
# arm is in the head camera's view: the forearm, the wrist, the gripper and what it holds count as balls of ARM_RADIUS_M
# along them (ARM_OUTLINE_FRAMES: elbow, wrist and end effector of the arm chain), and an object seen within
# HIDE_MARGIN_PX of their outline may be partly behind them.
PLACE_CHECK_HEIGHT_M = 0.05
ARM_RADIUS_M, HIDE_MARGIN_PX, ARM_OUTLINE_FRAMES = 0.07, 6, (3, 4, 6, 9)  # shoulder, elbow, wrist, end effector
OWN_BODY_M = 0.45  # from 0.05: seen from about 2 m the floor read 0.07-0.12 m off
# ...nor closer than this to the hand: the hand, what it holds and depth noise along its outline move with the base
# (holding the cube at the pretask pose, points 0.13 m from the hand and 0.45 m from the base read as something
# 0.33 m from the plate's stance, in one view of two)
OWN_HAND_M = 0.2
GRIPPER_DISC_M = 0.045  # a gripper's corner points cover it with discs this large (_outline_in_image)
OWN_ARM_M = 0.12  # depth points this close to the arms' outline (ARM_RADIUS_M and some) are the arms (_own_arm_points)
FLOOR_OBJECT_MAX_Z = 0.25  # an object whose bottom is higher than this stands on something, not on the floor
VIEW_EDGE_PX = 6  # points this close to where the image or its depth coverage ends lie on the view's edge
POSTURE_SAFE_M = 0.9  # where the arms' way into the working posture cannot be told: only this far from what is ahead
BASE_LIMIT_MARGIN = 0.98  # legs stay under the robot side's base step and turn limits, which it checks strictly
# Holding something with the arm out, approach moves the base without taking the arm back for legs within these (the
# robot side's carry limits, arm_kinematics CARRY_*, less a margin), with the held object's lowest point first raised to
# CARRY_CLEAR_M above the surface it was picked from and the gripper's to CARRY_GRIPPER_M above gripper_min_z
CARRY_STEP_M, CARRY_TURN_RAD, CARRY_CLEAR_M, CARRY_GRIPPER_M = 0.48, 0.33, 0.08, 0.065
# Camera axis 57 deg below horizontal in the pretask posture (z -0.84), about 25 deg with the head raised to look ahead
# (activemoma_astribot.json live.head_look, z about -0.42), 17 deg upright (-0.29).
LOOKING_DOWN_AXIS_Z = -0.7
STANCE_TOL_M, STANCE_TOL_RAD = 0.05, 0.05
# approach: base moves at most, looks at a stretch not seen yet before giving up on it, the
# shortest stretch worth driving, moves this short go sideways (no turn to face the way), floor round where the base
# stood counts as seen (the camera never sees right under the robot), the standoff the policy is trained to give
MAX_SEGMENTS, MAX_LOOKS, MIN_DRIVE_M, CRAB_MAX_M, STOOD_ON_M, STANDOFF_DEFAULT_M = 8, 2, 0.3, 0.5, 0.6, 0.3
REDETECT_SHARE = 0.2  # a fresh sighting within this share of the distance it was last seen from is that object again
SCENE_COLUMNS = 320  # the scene map takes depth points from this many columns of a view (1280 on the robot: every 4th)


class SkillFailure(RuntimeError):  # noqa: N818 - the name the model reads in prompts and errors
    """A skill's postcondition did not hold; the message names the skill and the reason."""


def _out_of_time(exc: BaseException) -> bool:
    """The trial's time limit, raised inside a move: it subclasses TimeoutError, but must end the trial rather than
    become a skill failure."""
    from activemoma.envs.tasks.base import TrialTimeoutError

    return isinstance(exc, TrialTimeoutError)


def _load_docs(path: Path = DOCS_PATH) -> dict[str, str]:
    """name -> docstring, parsed from the recorded "APIs:" section (combined_doc's format)."""
    docs: dict[str, str] = {}
    name, lines = None, []
    for line in path.read_text().splitlines():
        header = re.match(r"^(\w+)\(.*\) -> ", line)
        if header:
            if name is not None:
                docs[name] = "\n".join(lines).strip()
            name, lines = header.group(1), []
        elif name is not None and line != "  Doc:":
            lines.append(line[4:] if line.startswith("    ") else line)
    if name is not None:
        docs[name] = "\n".join(lines).strip()
    return docs


def _skill(method):
    """Run a skill with its primitives' prints sent to the process log, not the program output: the model reads only
    the skills' one-line reports (self._say) and the error that stops the call, as with the simulator's skills. A
    failure that has come before, of the same tool for the same object for the same reason (numbers aside) with the base
    where it was then (within this run's measured stop error), says how often, whatever the other arguments (on
    the robot: the same find failed seven times, the policy unaware that it was repeating itself; elsewhere approach to one
    target failed 14 times, its shift and standoff changed each time)."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self._out, log = sys.stdout, io.StringIO()
        self._said = []
        self._spent, self._spending_now = {}, set()  # where this call's time goes (_time_services, _spends)
        self._time_services()
        t0 = time.perf_counter()
        key = (method.__name__, repr(args), repr(sorted(kwargs.items())))
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = method(self, *args, **kwargs)
            self._placed_so_far()
            self._hand_now()
            self._same_answer(key)
            return result
        except SkillFailure as exc:
            self._last_answer = None
            self._placed_so_far()
            self._hand_now()
            times = self._failed_again(method.__name__, args, kwargs, str(exc))
            if times > 1:
                raise SkillFailure(f"{exc} (failed so {times} times now, for this object from where the base stands, "
                                   "whatever the other arguments)") from None
            raise
        finally:
            self._let_go = None  # what place let go of: for its own look at the landing only
            if sys.__stdout__ is not None:
                measured = getattr(self, "_measured", None)
                took = time.perf_counter() - t0
                sys.__stdout__.write(f"{log.getvalue()}[{method.__name__}] took {took:.1f} s\n"
                                     + _where_it_went(method.__name__, took, log.getvalue(), self._spent)
                                     + (f"[measured] {measured.summary()}\n" if measured is not None else ""))
                sys.__stdout__.flush()
    return wrapper


ROBOT_MOVED = re.compile(r"^\[robot\] #\d+ \w+: confirmed after ([0-9.]+) s(?:, a fresh frame ([0-9.]+) s later)?", re.M)


def _where_it_went(tool: str, took: float, log: str, spent: dict) -> str:
    """One log line after a tool's "took": how much of its time the robot was moving (the robot side's "confirmed after"
    lines), waiting for a frame from after the move, in the object detector, the VLM's checks, the grasp proposals and
    the planners (the call's own account: _time_services, _spends), and the rest (the tools' own computing and the
    frames they fetch). For the log only: over nineteen runs 44% of the tools' time was none of the robot's
    motion, in search and find 54 to 81%, and the log did not say on what."""
    if took < 0.05:
        return ""
    moves = ROBOT_MOVED.findall(log)
    robot, frames = sum(float(m[0]) for m in moves), sum(float(m[1]) for m in moves if m[1])
    parts = [f"robot {robot:.1f} s ({len(moves)} move{'' if len(moves) == 1 else 's'})"] if moves else []
    if frames >= 0.05:
        parts.append(f"frames after them {frames:.1f} s")
    known = robot + frames
    for kind in ("SAM3", "VLM", "grasps", "planning"):
        n, seconds = spent.get(kind, (0, 0.0))
        if n:
            parts.append(f"{kind} {seconds:.1f} s ({n})")
            known += seconds
    parts.append(f"the rest {max(took - known, 0.0):.1f} s")
    return f"[{tool}] of that: {'; '.join(parts)}\n"


def _spends(kind: str):
    """A method whose time counts as `kind` in the tool call's account (the outermost such call alone)."""
    def deco(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            now = getattr(self, "_spending_now", None)
            if now is None or kind in now:
                return method(self, *args, **kwargs)
            now.add(kind)
            t0 = time.perf_counter()
            try:
                return method(self, *args, **kwargs)
            finally:
                now.discard(kind)
                entry = self._spent.setdefault(kind, [0, 0.0])
                entry[0] += 1
                entry[1] += time.perf_counter() - t0
        return wrapper
    return deco


@dataclass
class Sighting:
    """An object the run saw by some name (AstribotSkillApi._note_sightings), in the episode's frame."""

    pos: np.ndarray
    pts: np.ndarray
    across: float | None  # how large it looked
    near: bool  # seen near, so this is where it is; else roughly where, within `radius`
    radius: float
    rough: bool = False  # seen from afar with no depth on it: only its direction (Detection.rough)
    seen_from: np.ndarray | None = None  # seen from afar: where from (episode xy); with no depth on it, the camera's place
    # where the run had it before (episode xy): each place it was measured at earlier, so each position a report gave
    # for it. The policy names an object by a position it read (other_than); measured again from elsewhere the object
    # comes out somewhere else, and is still that object (_passed_things)
    was_at: list[np.ndarray] = field(default_factory=list)


class Magnified(np.ndarray):
    """A part of a head image magnified for a closer look (AstribotSkillApi._closer_look), with `source`: the image, the
    part (y0, y1, x0, x1) and the scale, for a detector that can use it (the simulator's knows its own images' things)."""

    source: tuple | None = None


@dataclass
class TargetShape:
    """A target's top as place lays out on it (_release_spots), from its own points (chassis frame) on a grid of `cell`:
    its surface (the median height of its points), its own height noise about that (their robust spread, no finer than
    DEPTH_STEP_M), the cells its points cover at its surface or above (rims and walls too), those on its surface within
    NOISE_SIGMAS of the noise (its flat part), the highest of its own points in each cell, and how far each cell's middle
    is from where it ends and from where its flat part ends. Any shape, hollows included: no outline is assumed."""

    surface: float
    noise: float
    lo: np.ndarray
    cell: float
    inside: np.ndarray
    flat: np.ndarray
    top: np.ndarray
    to_edge: np.ndarray
    to_flat_edge: np.ndarray

    @classmethod
    def of(cls, points: np.ndarray, cell: float) -> "TargetShape | None":
        from scipy import ndimage

        pts = np.asarray(points, dtype=float)
        if len(pts) < MIN_POINTS:
            return None
        surface = float(np.median(pts[:, 2]))
        noise = max(1.4826 * float(np.median(np.abs(pts[:, 2] - surface))), DEPTH_STEP_M)
        band = NOISE_SIGMAS * noise
        own = pts[pts[:, 2] >= surface - band]  # lower by more than its noise: not its top (the smear at its edge)
        if len(own) < MIN_POINTS:
            return None
        lo = own[:, :2].min(axis=0) - cell  # a cell of margin round it, so that where it ends lies inside the grid
        size = np.floor((own[:, :2].max(axis=0) + cell - lo) / cell).astype(int) + 1
        ij = np.floor((own[:, :2] - lo) / cell).astype(int)
        inside = np.zeros(size, bool)
        inside[ij[:, 0], ij[:, 1]] = True
        on = np.abs(own[:, 2] - surface) <= band
        flat = np.zeros(size, bool)
        flat[ij[on, 0], ij[on, 1]] = True
        top = np.full(size, -np.inf)
        np.maximum.at(top, (ij[:, 0], ij[:, 1]), own[:, 2])
        ring = np.ones((3, 3), bool)  # a cell its points miss between covered ones (the depth is sparse) is covered too
        inside |= ndimage.binary_closing(inside, structure=ring)
        flat = (flat | ndimage.binary_closing(flat, structure=ring)) & inside
        return cls(surface, noise, lo, cell, inside, flat, top,
                   ndimage.distance_transform_edt(inside) * cell - cell / 2,
                   ndimage.distance_transform_edt(flat) * cell - cell / 2)

    def at(self, grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """The value of one of its grids at chassis xy (rows of them): False, or how far outside, beyond the grid."""
        ij = np.floor((np.atleast_2d(np.asarray(xy, dtype=float))[:, :2] - self.lo) / self.cell).astype(int)
        ok = (ij >= 0).all(axis=1) & (ij[:, 0] < grid.shape[0]) & (ij[:, 1] < grid.shape[1])
        out = np.zeros(len(ij), bool) if grid.dtype == bool else np.full(len(ij), -np.inf)
        out[ok] = grid[ij[ok, 0], ij[ok, 1]]
        return out

    def middles(self) -> np.ndarray:
        """The middle of every cell it covers (chassis xy)."""
        i, j = np.nonzero(self.inside)
        return self.lo + (np.stack([i, j], axis=1) + 0.5) * self.cell

    def across(self) -> float:
        """How large it is: the 5th-95th percentile spread of what it covers along its longer axis."""
        return float(_extent(np.column_stack([self.middles(), np.zeros(int(self.inside.sum()))]))[0])


@dataclass
class Detection:
    position: np.ndarray  # (3,) median of the object's points, chassis frame (x forward, y left, z up)
    points: np.ndarray  # (N, 3) its depth points, chassis frame
    mask: np.ndarray  # (H, W) bool, in the head image
    score: float
    at_view_edge: np.ndarray | None = None  # (N,) bool: points where the view (image or depth coverage) ends
    pixels: np.ndarray | None = None  # (N, 2) row, column of each point in the head image
    height: np.ndarray | None = None  # (H, W) height of every pixel of the frame it was seen in
    placed_in: str | None = None  # the target it lies in, where something was placed earlier
    rough: bool = False  # not measured by the depth camera: only its direction (position: a point FAR_POINT_M out that way)
    cut: np.ndarray | None = None  # (N,) bool: points where something nearer and higher stands right next to it (_cut_off)
    floor_m: float | None = None  # rough: it lies no farther from the camera than this (_floor_along), a bound, not a position
    # rough: where the camera saw it from (episode xy): the line it lies on runs from there through `position`, not from the
    # base (with the waist bent the camera stood about 0.5 m ahead of the base, looking steeply down)
    seen_from: np.ndarray | None = None
    eye_z: float | None = None  # rough: how high the camera stood then (chassis z), with seen_from where that line starts
    behind_arm: bool = False  # the robot's own arm, or what it holds, stands in front of a part of it (_detections)
    # where the run has the object of its name that this shows (episode frame): one place put down, in the target it lies
    # in, or what place has just let go of. Known by what the robot did, not by how it looks (_known_by_doing).
    put: np.ndarray | None = None
    # what the VLM calls it, when that is not the name SAM3 gave it for and the depth camera measures it (_detections):
    # the two readers of the view do not agree, and which is right the tools do not know. It is found, as the training
    # simulator's find found what the detector matched, and find and search say what the VLM calls it: taking it or
    # passing it over (other_than) is the policy's choice.
    doubt: str | None = None


# A verdict of the VLM stands only until the thing is seen much better. In one run the blue plate 4.6 m off,
# some tens of pixels, "circular electronic device", left out, for what lay within about 0.4 m of it (at that range the
# depth made a plate 0.80 m across); 0.69 m from it later, SAM3 0.97 on 41,000 pixels, 0.33 m from there, it was left out
# again unasked and unsaid, and the robot looked elsewhere; asked of a nearer view it said "light blue ceramic plate".
# Twice the pixels: not a measure of anything, what bounds the questions (each about 0.5 s) as the base comes nearer.
VERDICT_VIEW_GAIN = 2.0
# search's spots. The policy reads of search what it was trained with: "drive to a few spread-out spots in
# it, looking around at each, until the object is in view". The simulator's search takes the spots from the house's room
# map; this robot has none, and search that looks from where the robot stands only falls short (in one run the
# cubes 5 m off, two searches and a go_to as trained, the base never moved, and the policy went looking for a "small
# table" of its own naming). So a further spot is nearer to what the look could not tell (name_check.UNTOLD: seen by
# that name with no depth on it, and the VLM's answers on what it is do not agree), a stretch that way as approach
# goes towards a thing known only by its direction, and a look from there. How many spots in all: a bound on one call's
# driving, as the simulator's search has its few spots (at most 10 there, 4 m apart), not a measure of anything. Such a
# stretch went 0.97 m and then 2.89 m in one run (as far as the floor ahead was seen free), and from about
# 3 m another took the cubes for cubes.
SEARCH_SPOTS = 4


def _plural(name: str) -> str:
    return name + ("es" if name.endswith(("s", "x", "ch", "sh")) else "s")


def _pair(now: list, before: list, half: float) -> dict[int, int]:
    """Which of `now` (positions) is which of `before`, one to one, the nearest pair first, of objects `half` their size
    across: two masks in one view are two objects, so one seen before is at most one of them now; and it is that one
    only within its own half size, how far the middle of what a camera sees of an object that has not moved can shift
    with the part it sees. Across; and not one seen higher by more than that over where the other lay: what lies on
    a surface shows more or less of its sides from one view to the next, which moves the middle's height by up to half
    its own, so one seen higher than that is not that one moved, it rests on it (place lets go onto what lies on a
    target that has no room left beside it; measured across only, a cube let go onto another by its name was
    taken for the one under it: "placement unconfirmed"). Lower it may be seen by any amount: with its top covered,
    what shows of it is its sides. In place of a fixed radius round each one seen before (ALREADY_M, 5 cm):
    in one run the second brick landed against the first, 4-5 cm from where that one had been seen, was
    taken for it, and place said "placement unconfirmed"; the policy then searched on to the end."""

    def apart(a, b) -> float | None:  # how far across, when the one seen now, `a`, can be the one seen before, `b`
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if len(a) > 2 and len(b) > 2 and float(a[2] - b[2]) > half:
            return None
        d = float(np.linalg.norm(a[:2] - b[:2]))
        return d if d <= half else None

    pairs = sorted((d, i, j) for i, a in enumerate(now) for j, b in enumerate(before) if (d := apart(a, b)) is not None)
    out: dict[int, int] = {}
    for _, i, j in pairs:
        if i not in out and j not in out.values():
            out[i] = j
    return out


SHIFT_CELLS = 24  # _least_shift: the grid it compares two sightings of a thing on, cells across the thing's lesser extent


def _least_shift(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """How far (xy) a thing seen whole earlier, `old`, its points then, lies from there as it is seen now, `new`, its
    points now, all of it or a part: the shift of `old` under which it covers the most of `new`, the least such shift
    when several do (a part of it in view fits its whole shape over a range: no more is taken from it than it shows).
    Both in one frame. On a grid SHIFT_CELLS across its lesser extent, hollows in `old` filled (what stands on it hides
    it there) and the outermost cells of `new` left out (depth noise at its outline); no farther than half its lesser
    extent, and zero when less than half of what is seen fits anywhere that near: not the thing as it was seen then."""
    from scipy import ndimage

    old, new = np.asarray(old, dtype=float)[:, :2], np.asarray(new, dtype=float)[:, :2]
    none = np.zeros(2)
    if len(old) < 3 or len(new) < 3:
        return none
    span = float(np.min(np.ptp(old, axis=0)))
    if span <= 0.0:
        return none
    cell, reach = span / SHIFT_CELLS, SHIFT_CELLS // 2
    lo = np.minimum(old.min(axis=0), new.min(axis=0)) - (reach + 2) * cell
    size = np.ceil((np.maximum(old.max(axis=0), new.max(axis=0)) + (reach + 2) * cell - lo) / cell).astype(int) + 1

    def grid(points: np.ndarray) -> np.ndarray:
        g = np.zeros(size, bool)
        ij = np.floor((points - lo) / cell).astype(int)
        g[ij[:, 0], ij[:, 1]] = True
        return ndimage.binary_closing(g, structure=np.ones((3, 3), bool))  # the depth is sparse: a cell missed between

    was, now = ndimage.binary_fill_holes(grid(old)), grid(new)
    inner = ndimage.binary_erosion(now)
    seen = np.argwhere(inner if inner.any() else now)
    best, shift = (-1, 0), none
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            at = seen - (di, dj)  # `old` moved by (di, dj) covers a cell of `new` where it lay that far back
            key = (int(was[at[:, 0], at[:, 1]].sum()), -(di * di + dj * dj))
            if key > best:
                best, shift = key, np.array([di, dj], dtype=float) * cell
    return shift if 2 * best[0] >= len(seen) else none


def _extent(points: np.ndarray) -> np.ndarray:
    """(across, tall): the 5th-95th percentile spread along the longer horizontal axis and in height."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    flat = xy @ axes
    across = float(np.max(np.percentile(flat, 95, axis=0) - np.percentile(flat, 5, axis=0)))
    return np.array([across, float(np.percentile(points[:, 2], 95) - np.percentile(points[:, 2], 5))])


def _rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _lifted(u: np.ndarray, v: np.ndarray, z: np.ndarray, k: np.ndarray, world_t_camera: np.ndarray) -> np.ndarray:
    """Pixels (columns u, rows v) with their depth z as points (N x 3) in the camera pose's frame."""
    cam = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=1)
    return cam @ world_t_camera[:3, :3].T + world_t_camera[:3, 3]


def height_image(depth: np.ndarray, k: np.ndarray, world_t_camera: np.ndarray) -> np.ndarray:
    """Chassis-frame height of every pixel's depth point (NaN where there is no depth)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    r = np.asarray(world_t_camera)[2]
    return ((u - k[0, 2]) / k[0, 0] * r[0] + (v - k[1, 2]) / k[1, 1] * r[1] + r[2]) * depth + r[3]


def view_edge_distance(valid: np.ndarray) -> np.ndarray:
    """Distance in pixels from each pixel to where the view ends: the image border, or the edge of the depth
    coverage, the filled convex hull of the pixels with depth (the depth camera covers a hexagon of the colour image,
    holes inside it, such as dark objects, are not where the view ends)."""
    import cv2

    h, w = valid.shape
    cover = np.zeros((h + 2, w + 2), np.uint8)  # the zero border makes the image's edge count as an end
    ys, xs = np.nonzero(valid)
    if len(xs) >= 3:
        cv2.fillConvexPoly(cover, cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32)) + 1, 1)
    return cv2.distanceTransform(cover, cv2.DIST_L2, 3)[1:-1, 1:-1]


class AstribotSkillApi(AstribotControlApi):
    """Find / approach / pick / place / release / done on the S1's chassis and left arm, each checking its result."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._out = sys.stdout
        self._pose = np.zeros(3)  # base (x, y, yaw) in the episode's starting frame
        self._pos: dict[str, np.ndarray] = {}  # last estimate per object, episode frame
        self._points: dict[str, np.ndarray] = {}  # its depth points, episode frame
        # name, height of the grasp point above the object's bottom, the grasp orientation (wxyz) the way round the hand
        # took it, to release it in
        self._held: tuple[str, float, np.ndarray] | None = None
        self._placed: list[tuple[str, TargetShape]] = []  # targets objects went into, with their shapes, episode frame
        self._other_than: list[np.ndarray] = []  # episode frame
        self._home: tuple[np.ndarray, np.ndarray] | None = None  # the arm's pretask pose: clear of the camera's view
        self._home_joints: np.ndarray | None = None  # its joints, to get back there in joint space
        self._home_torso: np.ndarray | None = None  # the torso joints then, to straighten a leaning torso again
        self._work_arms: dict | None = None  # both arms' working joints when raised for a platform, else the config's
        self._took_posture = False  # the working posture was taken in this trial
        self._landing_errors: list[float] = []  # how far from where they were aimed this run's objects landed (place)
        # this run's own errors, for its margins, and its estimate of the camera–arm offset (measured.py, _offset_sample)
        self._measured = Measured()
        # The hand-eye calibration of the head camera against the arm's model, where the backend has one (the real robot:
        # astribot/calib/head_camera_to_arm.json): what the run's camera–arm offset starts from, so that its
        # first grasp is aimed as well as its later ones; the run's own looks and landings then say what is left over it
        calibrated = getattr(self._env, "camera_to_arm", None)
        if isinstance(calibrated, dict):
            self._measured.start_from("camera_hand_m", calibrated["offset_chassis_xy_m"], calibrated["left_over_p90_m"])
        self._rough: dict[str, np.ndarray] = {}  # remembered with no depth on it: where the camera saw it from (episode xy)
        self._reach_m: float | None = None  # how far from the camera the depth camera gives depth, this run (_note_reach)
        self._planner = None  # ArmPlanner, made on first use
        self._outlines: dict[str, tuple[float, np.ndarray]] = {}  # name -> (how far, points) of its nearest whole view
        # what the VLM took detections for (_may_be): (name, where, within, its answer, on how many pixels, its words)
        # ..., and the frame it was asked in (the image's id): two masks in one image are two things
        self._named: list[tuple[str, np.ndarray, float, bool | str, float, str, int]] = []
        self._doubt: str | None = None  # _may_be's last answer was the VLM's no of a measured thing: what it called it
        # name -> what the views just taken show by that name with no depth on it that the VLM could not tell (_may_be),
        # for search to go nearer to: (its marker FAR_POINT_M out, SAM3's score, pixels, where the camera stood: episode xyz)
        self._untold: dict[str, list[tuple[np.ndarray, float, int, np.ndarray | None]]] = {}
        # name -> (where the base and the arm stood and what was held and placed, how the head looked): the last look
        # around that showed none by that name (_look_or_recall)
        self._looked_round: dict[str, tuple[tuple, str]] = {}
        # name -> (the robot's command count then, the view, SAM3's answer for the name in it): not asked again while
        # the robot has been sent nothing since (_detections)
        self._asked: dict[str, tuple[int, dict, list]] = {}
        self._rough_z: dict[str, float] = {}  # name known only by its direction: how high the camera stood (Detection.eye_z)
        # search's looks for a name from next to table tops, each as (camera xy and height, the way the base faced, half
        # the angle the look around turned over, how steeply below level the lowered head's view begins), and the
        # points of table tops it could get no nearer to (episode xyz): what of the scene map's table tops search has
        # looked at for that name and does not go up to again (_looked_over, _table_to_look_at)
        self._looked_from: dict[str, list[tuple[np.ndarray, float, float, float]]] = {}
        self._gone_up_to: dict[str, list[np.ndarray]] = {}
        self._part_seen: set[str] = set()  # names last seen with a part behind the robot's own arm, and never yet whole
        # what the robot has seen of the room, episode frame (scene.py), and the last view put in
        self._scene = SceneMap()
        self._scene_view: dict | None = None
        self._failures: list[tuple[str, str, str, np.ndarray]] = []  # (tool, object, reason, base xy), for _skill
        self._said: list[str] = []  # what the current tool call has reported so far (_say)
        self._tilt_back: float | None = None  # the head's tilt before _look_at moved it, for _face_front
        self._tilt_cmd: float | None = None  # the tilt the head was last sent to (_set_head, the working posture)
        self._looked_up = ""  # how else the last look around held the head, for the reports: "raised", "lowered" or ""
        self._sightings: dict[str, list[Sighting]] = {}  # what find, search and pick saw by each name (_note_sightings)
        self._last_answer: tuple | None = None  # (tool and arguments, report) of the last call that did not fail
        self._answer_repeats = 0  # how many calls in a row gave it
        self._placements: list[tuple[str, str, np.ndarray]] = []  # (object, target, where it landed, episode frame)
        # for placements seen where they landed: (that entry's own position array, the thing's points as seen then,
        # episode frame): how high it stands and what it covers, for when the arm hides it (_lying_there)
        self._landed_shapes: list[tuple[np.ndarray, np.ndarray]] = []
        self._onto_what_lies = False  # the last spots place chose were on top of what lies on the target (_release_spots)
        self._clear_asked: dict = {}  # of one plan's arm poses, what the robot's self-collision check said
        # (object, episode xy): what place has just let go of and where, till the call ends (_known_by_doing)
        self._let_go: tuple[str, np.ndarray] | None = None
        # (target, release point, plan, (arm joints, torso joints), base pose): the release approach found within reach,
        # for a place asking for the same one with nothing moved since
        self._release_plan: tuple | None = None
        self._no_release_here: tuple | None = None  # (target, base pose) where place found no way for the arm
        # support -> its top points (episode frame), at-view-edge and drop-off flags from the last view in which approach
        # found its edge (_support_as_seen)
        self._support_seen: dict[str, tuple] = {}
        # spatial memory (_keep_view): {"view", "cam" (camera to episode frame), "seq", "dets" {name: [(pos, points,
        # score)]}}; the views' count so far; (object, where it was picked up, episode frame, the view count then)
        self._kept_views: list[dict] = []
        self._view_seq = 0
        self._moved_from: list[tuple[str, np.ndarray, int]] = []
        self._drove = False  # approach: the base has moved since it started
        self._task_done_seen = False  # the last place saw the task done, and nothing was picked since (_task_as_seen)
        self._held_shape: np.ndarray | None = None  # the held object's points in the end-effector frame (_shape_in_hand)
        self._held_half_m: float | None = None  # about half its size (_held_half)
        self._held_surface: float | None = None  # the height of the surface it was picked from
        cfg = getattr(self._env, "cfg", None)
        if isinstance(cfg, dict) and "ee_frame" in cfg:  # the planning workers start now, while the robot connects
            with contextlib.suppress(Exception):
                from activemoma.integrations.astribot import arm_planner

                pool = arm_planner.planner_pool(self._env.arm, cfg)
                if pool is not None:
                    pool.warm()

    def functions(self) -> dict[str, Any]:
        return {
            "go_to": self.go_to,
            "search": self.search,
            "find": self.find,
            "approach": self.approach,
            "pick": self.pick,
            "place": self.place,
            "release": self.release,
            "done": self.done,
        }

    # ------------------------------------------------------------------ frames
    def _to_world(self, p: np.ndarray) -> np.ndarray:
        """Chassis-frame positions (..., 2 or 3) to the episode's starting frame."""
        p = np.array(p, dtype=float)
        p[..., :2] = p[..., :2] @ _rot(self._pose[2]).T + self._pose[:2]
        return p

    def _to_base(self, p: np.ndarray) -> np.ndarray:
        p = np.array(p, dtype=float)
        p[..., :2] = (p[..., :2] - self._pose[:2]) @ _rot(self._pose[2])
        return p

    def _chassis_now(self) -> np.ndarray | None:
        chassis = self._env.get_observation().get("chassis_joint_pos")
        return None if chassis is None else np.asarray(chassis, dtype=float)

    def _chassis_since(self, before: np.ndarray | None) -> tuple[float, float, float] | None:
        """How far the chassis says the base went since `before`, as a move (dx, dy, dyaw) in its frame then: its position
        counts in the frame after the turn (sdk_arm.move_base). None when it does not say."""
        now = self._chassis_now()
        if before is None or now is None:
            return None
        x, y, turn = now - before
        turn = float(np.arctan2(np.sin(turn), np.cos(turn)))
        c, s = np.cos(turn), np.sin(turn)
        return float(c * x - s * y), float(s * x + c * y), turn

    def _drive(self, dx: float, dy: float, dyaw: float, carry: bool = False) -> None:
        """One base move, with the pose following what the chassis measured of it (the move asked when the chassis does
        not say: the simulated world). Counting the move asked, unless the base was stopped along
        the way, does worse. Judged on 146 base moves
        of one day: the chassis goes short of what is asked (2 cm on moves under 0.15 m, 2.7 cm on 0.15 to 0.5 m; nine
        final turns 0.02 to 0.04 rad short), over a run the two poses ended 2 to 14 cm and up to 0.06 rad apart, and a
        thing that stood still, measured before and after a move, shifted less under the chassis' pose in 23 of 32 moves.
        How far the base stops from where it was sent still counts as its stop error (base_pos_m, base_yaw_rad)."""
        before = self._chassis_now()
        try:
            if carry:
                self._env.move_base_blocking(dx, dy, dyaw, carry=True)
            else:
                self._env.move_base_blocking(dx, dy, dyaw)
        except ValueError:  # refused before moving
            raise
        except (RuntimeError, TimeoutError) as exc:
            went = None if _out_of_time(exc) else self._chassis_since(before)
            if went is not None:
                self._moved(*went)
            exc.went = went  # for approach: whether the pose has followed the base to where it stopped
            raise
        went = self._chassis_since(before)
        if went is not None:
            self._log_only(f"[base] asked {np.round([dx, dy, dyaw], 3).tolist()}, chassis {np.round(went, 3).tolist()}")
            self._measured.add("base_pos_m", float(np.hypot(dx - went[0], dy - went[1])))
            self._measured.add("base_yaw_rad", float(np.arctan2(np.sin(dyaw - went[2]), np.cos(dyaw - went[2]))))
        self._moved(*((dx, dy, dyaw) if went is None else went))

    def _moved(self, dx: float, dy: float, dyaw: float) -> None:
        """The base turned by dyaw and moved by (dx, dy) as seen before the turn (sdk_arm.move_base)."""
        self._pose[:2] = self._pose[:2] + _rot(self._pose[2]) @ np.array([dx, dy])
        self._pose[2] = float(np.arctan2(np.sin(self._pose[2] + dyaw), np.cos(self._pose[2] + dyaw)))

    # ------------------------------------------------------------------ helpers
    def _say(self, message: str) -> None:
        self._said.append(message)
        print(message, file=self._out)

    def _failed_again(self, tool: str, args: tuple, kwargs: dict, message: str) -> int:
        """How many times this tool has now failed for this object for this reason (its message, numbers aside) with the
        base where it stands now, within this run's measured stop error (_skill)."""
        target = str(args[0]) if args else str(kwargs.get("object_name") or kwargs.get("target_name") or "")
        reason = re.sub(r"-?\d+(\.\d+)?", "#", message)
        here = np.asarray(self._pose[:2], dtype=float).copy()
        near = self._measured.bound("base_pos_m")
        times = 1 + sum(1 for t, o, r, at in self._failures
                        if (t, o, r) == (tool, target, reason) and float(np.linalg.norm(at - here)) <= near)
        self._failures.append((tool, target, reason, here))
        return times

    def _same_answer(self, key: tuple) -> None:
        """A call that has given the same answer to the same arguments REPEATED_ANSWERS times in a row says so (a trial:
        holding the second cube, sure that it lay on the plate, the policy called find("cube", other_than=...)
        24 times, each answered "cube is in the gripper")."""
        answer = (key, tuple(self._said))
        self._answer_repeats = self._answer_repeats + 1 if answer == self._last_answer else 1
        self._last_answer = answer
        if self._answer_repeats >= REPEATED_ANSWERS:
            self._say(f"(this same call has now given this same answer {self._answer_repeats} times in a row; "
                      "repeating it unchanged will not tell anything new)")

    @staticmethod
    def _log_only(message: str) -> None:
        """A line for the run's log only: the policy reads what the tools print, not this."""
        if sys.__stdout__ is not None:
            sys.__stdout__.write(message + "\n")
            sys.__stdout__.flush()

    def _seen_report(self, name: str, det: Detection, seen: list[Detection], other_than: list | None) -> str:
        """The rest of find's and search's report: how far the object is from the others found so far, whether it lies
        in a target, the others by that name (so that other_than can pick among them; on the robot, with two cubes,
        the policy could not tell which one find and approach had taken; only those scored like the one found: the
        green plate scored 0.45 as "blue plate", the plate 0.90), and what other_than did."""
        where = f", in {det.placed_in}, where an object was placed earlier" if det.placed_in else ""
        best = max(d.score for d in seen)
        # not the one found (nor the sighting with no depth on it that confirmed it: the same mask, _confirmed), and
        # of those the VLM takes for the name
        others = [d for d in seen if d.mask is not det.mask and d.score >= ALSO_SEEN_SHARE * best and d.doubt is None]
        also = "".join(f"; also seen: {name} {self._located(d, name)}" + (f", in {d.placed_in}" if d.placed_in else "")
                       for d in others)
        near = "" if det.rough else self._near_note(name, det.position)
        called = "; the camera's description of it: \"" + det.doubt.rstrip(".") + "\"" if det.doubt else ""
        report = f"{near}{where}{called}{also}{self._other_than_note(name, other_than)}"
        self._note_sightings(name, [det] + others)
        if det.put is not None and not others:
            # what the kept views hold by that name out of view now (the look over the work area: _look_over_work)
            elsewhere = [d for d in self._seen_elsewhere(name, seen) if not self._gone_from(name, self._to_world(d.position)[:2])]
            if elsewhere:
                self._note_sightings(name, elsewhere)
            # the one found lies where an object was placed: how many by that name this run has seen and placed (the student
            # in the simulated room, shown only the cube on the plate, it took the other, out of view, for
            # placed too and called done). How many, not where: asked about the one it had placed, the policy was
            # given the places of three more yellow things and went after them, both cubes of its task on the plate
            # and the task seen done (in one run; replayed with their number alone, it goes on to check the
            # other cube and ends). Where they are, find and search say when asked for another (other_than).
            report += self._seen_so_far_note(name, where=False)
        return report

    def _note_sightings(self, name: str, dets: list[Detection]) -> None:
        """What the run remembers having seen by `name`, one entry per object, for find's recall, its count, and
        _other_than_note and _odd_size_note: seen near, where it is; seen from afar, roughly where, until seen near, which
        takes the place of the nearest such entry (which entries a detection is: _same_as). An entry keeps the places the
        object was measured at before (Sighting.was_at)."""
        mine = self._sightings.setdefault(name, [])
        for d in dets:
            if d.rough and d.placed_in:  # what place put down, seen again with no depth on it: not another one from afar
                continue
            distance = self._base_distance(d.position)
            near = distance <= SIGHT_NEAR_M and not d.rough
            radius = max(SAME_INSTANCE_M, SIGHT_ROUGH_SHARE * distance)
            pos, pts = self._to_world(d.position), self._to_world(d.points)
            same, known = self._same_as(mine, pos, pts, distance, bool(d.rough))
            if known:  # known better: where it was measured now is one more place a report had it at
                best = min(same, key=lambda i: float(np.linalg.norm(mine[i].pos[:2] - pos[:2])))
                self._add_places(mine[best].was_at, [pos[:2]])
                continue
            was_at: list[np.ndarray] = []
            for i in same:
                self._add_places(was_at, [*mine[i].was_at, mine[i].pos[:2]])
            mine[:] = [e for i, e in enumerate(mine) if i not in same]
            across = float(_extent(d.points)[0]) if len(d.points) >= 10 and not d.rough else None
            mine.append(Sighting(pos, pts, across, near, radius, bool(d.rough), None if near else
                                 np.asarray(self._pose[:2] if d.seen_from is None else d.seen_from, dtype=float).copy(),
                                 was_at))

    @staticmethod
    def _add_places(was_at: list[np.ndarray], places: list[np.ndarray]) -> None:
        """`places` (episode xy) added to `was_at`, each once (to the centimetre the reports round to)."""
        for place in places:
            place = np.asarray(place, dtype=float)[:2].copy()
            if not any(np.all(np.abs(place - q) < 0.005) for q in was_at):
                was_at.append(place)

    def _same_as(self, mine: list[Sighting], pos: np.ndarray, pts: np.ndarray, distance: float,
                 rough: bool) -> tuple[list[int], bool]:
        """Which of the remembered objects `mine` a thing measured at `pos` (episode frame, its points `pts`) from
        `distance` away is (their indices), and whether the run knows it better already (then it stays as it is). One
        test of "one object" for what the run remembers (_note_sightings) and for what other_than passes over
        (_passed_among): a measurement is the less exact the farther it was taken from (SIGHT_ROUGH_SHARE of the
        distance), so one from afar and one from near agree within the far one's error.
        Measured near: the nearest of those seen from afar that it lies within the error of, or in the direction of
        (_explains_rough), and those seen near whose middles lie SAME_INSTANCE_M apart at most, or either's middle on
        the other as seen from above (a plate 25 cm across first seen past the arm, 8 cm of it, its middle 11 cm from the
        plate's: the simulated room, where it stayed on as a second, smaller plate). Measured from afar:
        one seen near within its own error (known better); else the nearest seen in its direction with no depth on
        it (one only: two side by side seen from afar lie in about one direction) and those from afar at the same place."""
        near = distance <= SIGHT_NEAR_M and not rough
        radius = max(SAME_INSTANCE_M, SIGHT_ROUGH_SHARE * distance)
        off = [float(np.linalg.norm(e.pos[:2] - pos[:2])) for e in mine]
        if near:
            far = [i for i, e in enumerate(mine) if not e.near and (off[i] <= e.radius or self._explains_rough(e, pos))]
            nearest = min(far, key=lambda i: off[i]) if far else None
            return [i for i, e in enumerate(mine) if i == nearest or (
                e.near and (off[i] < SAME_INSTANCE_M or self._lies_on(pos, e.pts) or self._lies_on(e.pos, pts)))], False
        known = [i for i, e in enumerate(mine) if e.near and off[i] <= radius]
        if known:
            return known, True
        far = [] if rough else [i for i, e in enumerate(mine) if not e.near and self._explains_rough(e, pos)]
        nearest = min(far, key=lambda i: off[i]) if far else None
        return [i for i, e in enumerate(mine) if i == nearest or (not e.near and off[i] < SAME_INSTANCE_M)], False

    @staticmethod
    def _lies_on(middle: np.ndarray, points: np.ndarray) -> bool:
        """Whether `middle` lies on what gave these depth points, as seen from above: one of them within twice their own
        spacing of it (their spread over their number)."""
        points = np.asarray(points, dtype=float)
        if len(points) < 10:
            return False
        spacing = float(np.sqrt(np.prod(np.maximum(np.ptp(points[:, :2], axis=0), 1e-3)) / len(points)))
        return float(np.min(np.linalg.norm(points[:, :2] - np.asarray(middle, dtype=float)[:2], axis=1))) <= 2 * spacing

    @staticmethod
    def _explains_rough(e: Sighting, pos: np.ndarray) -> bool:
        """Whether an object measured at `pos` (episode frame) is the one a sighting with no depth on it saw: ahead in the
        direction it was seen in (ROUGH_SIDE_SHARE across), however far along (in one run the plate seen 5.7 m
        off stayed on as a second plate once measured, and find later sent the policy there)."""
        if not e.rough or e.seen_from is None:
            return False
        way, at = e.pos[:2] - e.seen_from, np.asarray(pos, dtype=float)[:2] - e.seen_from
        far = float(np.linalg.norm(way))
        if far < 1e-6:
            return False
        along = float(np.dot(way, at)) / far
        across = abs(float(way[0] * at[1] - way[1] * at[0])) / far
        return along > 0.0 and across <= max(SAME_OBJECT_M, ROUGH_SIDE_SHARE * along)

    def _gone_from(self, name: str, xy: np.ndarray) -> bool:
        """Whether an object by that name was picked up from here (episode xy), or is one place put here."""
        return any(n == name and np.linalg.norm(xy - q) < SAME_INSTANCE_M for n, q, _ in self._moved_from) or \
            any(o == name and np.linalg.norm(xy - np.asarray(q)[:2]) < SAME_INSTANCE_M for o, _, q in self._placements)

    def _seen_so_far_note(self, name: str, where: bool = True) -> str:
        """For find and search when they do not see `name`: how many objects by that name the tools have reported in
        this run (where one was picked up from no longer counts; where place put one does) and how many of them lie
        where place put them. Facts only, the task's end is the policy's to judge (the 8B in the simulated
        room: with both cubes on the plate it searched for a third until its calls ran out)."""
        placed = [q for o, _, q in self._placements if o == name]
        # each placed one counts, however near another on the plate (two cubes 0.08 m apart were counted as one)
        rest = [e for e in self._sightings.get(name) or [] if not self._gone_from(name, e.pos[:2])]
        total, done = len(rest) + len(placed), len(placed)
        if not total:
            return ""
        if done == total:
            return (f"; this run has seen {total} object{'s' if total > 1 else ''} named {name}, and "
                    f"{'all' if total > 1 else 'it'} lie{'' if total > 1 else 's'} where place put "
                    f"{'them' if total > 1 else 'it'}")
        # where the rest were last seen (the student in the simulated room, told only how many, with one left out by its
        # own other_than, it took the one out of view for the one on the plate and called done)
        if not where:  # said of one that lies where place put it (_seen_report): the others' number alone
            return (f"; this run has seen {len(rest)} more object{'s' if len(rest) > 1 else ''} named {name} elsewhere, "
                    f"{'none of them' if len(rest) > 1 else 'not'} placed")
        seen_at = ", ".join("from afar, its distance not measured" if e.rough else str(np.round(e.pos[:2], 2).tolist())
                            for e in rest[:3])
        return (f"; this run has seen {total} objects named {name}; {done} of them lie where place put them, "
                f"{'the other' if len(rest) == 1 else 'the others'} last seen at {seen_at}")

    def _odd_size_note(self, name: str, det: Detection) -> str:
        """", much larger than the <name> seen before (about X m across)" when this one is over ODD_SIZE_RATIO times the
        size of those seen by that name elsewhere before (in a simulated trial a "cube" 0.40 m across, the two seen before
        about 0.06 m, taken for the second cube); smaller is left out, as a part at the edge of the view looks small."""
        if det.rough or len(det.points) < 10:
            return ""
        xy = self._to_world(det.position)[:2]
        sizes = [e.across for e in self._sightings.get(name, [])
                 if e.across is not None and np.linalg.norm(e.pos[:2] - xy) > SAME_INSTANCE_M]
        if not sizes:
            return ""
        before = float(np.median(sizes))
        return f", much larger than the {name} seen before (about {before:.2f} m across)" \
            if float(_extent(det.points)[0]) > ODD_SIZE_RATIO * before else ""

    def _located(self, det: Detection, name: str | None = None) -> str:
        """Where a detection is, for a report: measured, its position, the size of the part in view and how far from the
        base (with `name`, also how far from the objects found so far); seen with no depth on it, only which way: no
        distance is guessed (MEDIAN_MIN_POINTS)."""
        if det.rough:
            return f"{self._bearing(det.position)}, no depth on it from here: its distance not measured yet"
        return (f"at {self._where(self._to_world(det.position), False)}{self._points_size(det.points)}, "
                f"{self._base_distance(det.position):.2f} m from the base{self._near_note(name, det.position) if name else ''}")

    @staticmethod
    def _bearing(position: np.ndarray) -> str:
        """Which way a chassis-frame point lies as the robot faces now."""
        b = float(np.degrees(np.arctan2(position[1], position[0])))
        return "straight ahead" if abs(b) < 5 else f"{abs(b):.0f} deg to the {'left' if b > 0 else 'right'}"

    @staticmethod
    def _where(position: np.ndarray, rough: bool) -> list[float]:
        """An object's position for a report: x, y and z, or x and y when there is no depth on it (no height to tell)."""
        return np.round(np.asarray(position, dtype=float)[:2 if rough else 3], 2).tolist()

    def _instance_note(self, name: str, det: Detection) -> str:
        """One of several objects seen by one name, as approach lists them for the policy to tell apart: where it is,
        how far and which way from the base as the robot faces now, how far from the objects found so far, and whether
        it lies in a target."""
        if det.rough:
            return f"{name} {self._located(det)}"
        return (f"{name} at {self._where(self._to_world(det.position), False)}, "
                f"{self._base_distance(det.position):.2f} m from the base, {self._bearing(det.position)}"
                f"{self._near_note(name, det.position)}" + (f", in {det.placed_in}" if det.placed_in else ""))

    def _near_note(self, name: str, position: np.ndarray) -> str:
        """How far an object seen by find is from each other object found so far, and on which side of it as the robot
        faces now, so that "the cube next to the blue plate" or "the cube to the left of the plate" needs no arithmetic
        (on the robot the policy took find's first cube for the one next to the blue plate; it was 0.54 m from
        it, the other 0.31 m; in another run it took the cube to the right of the plate for the one to its left)."""
        mine = np.asarray(position, dtype=float)[:2]  # chassis frame
        notes = []
        for n, p in self._pos.items():
            if n == name or n in self._rough:  # seen from afar: no distance to tell
                continue
            rel = mine - self._to_base(np.asarray(p, dtype=float))[:2]
            sides = [side for side, off in (("left of it" if rel[1] > 0 else "right of it", abs(rel[1])),
                                             ("farther away" if rel[0] > 0 else "nearer", abs(rel[0])))
                     if off >= SIDE_MIN_M]
            notes.append(f", {np.linalg.norm(rel):.2f} m from {n}"
                         + (f" ({' and '.join(sides)}, as the robot faces now)" if sides else ""))
        return "".join(notes)

    def _room_note(self, name: str) -> str:
        """While holding something, for the target: how many objects of its size fit on it now, side by side and clear
        of what lies there; place chooses where on it (_release_spots), so the policy need not work out offsets
        (it let the second cube go 0.11-0.18 m from the plate's middle five times, beside it each time). ""
        when that cannot be told."""
        kept = self._outlines.get(name)
        # (known only by its direction: its points are its direction, FAR_POINT_M out, and no shape to lay out on)
        pts = kept[1] if kept is not None else None if name in self._rough else self._points.get(name)
        if self._held is None or pts is None or len(pts) < MIN_POINTS:
            return ""
        flat = self._to_base(pts)
        target = Detection(np.median(flat, axis=0), flat, np.zeros((1, 1), bool), 1.0)
        n = self._release_spots(target, target.position[:2], self._footprints(self._held[2]), name, count_only=True)
        if n is None or (not n and not self._at_home()):  # with the arm out, what looks full may be behind the arm
            return ""
        held = self._held[0]
        # not "cube lands on plate ...": a simulated trial read such a note as done, holding the cube, and never
        # placed it
        if n:
            return f"; room on {name} for {n} like {held}, side by side"
        # None clear of what lies there: what place does with it then, by place's own choice of spots, and place named.
        # Saying "no room left ... beside what lies on it: let go above it, {held} rests on top" either way misled one
        # run, three cubes for the plate 17 cm across: holding the second, the policy read it as the plate
        # being full and went for the third (place then set it against the first, where there was room); holding the
        # third, with place about to set it on the two, it read "let go" as release() and opened the hand in front of
        # the robot. The run's two requests sent again with these words: place on the plate, both times, each.
        self._release_spots(target, target.position[:2], self._footprints(self._held[2]), name)
        if self._onto_what_lies:
            return f"; no room left on {name} for {held} beside what lies on it: place sets it on top of what lies there"
        return f"; room on {name} for {held} only close against what lies on it: place sets it there"

    def _footprints(self, grasp_quat: np.ndarray | None) -> dict[float, np.ndarray]:
        """The held object's footprint as place lets it come down, for each turn of the hand place may plan
        (PLACE_YAWS_DEG): its points' xy (chassis frame) relative to the grasp point, from its shape in the hand as pick saw
        it (_shape_in_hand). Without that shape, a ring of about half its size round the grasp point, the same for every
        turn (so a block 0.10 by 0.045 m takes a disc 0.10 m across, and a plate 0.25 m across has room
        for one)."""
        yaws = [float(a) for group in PLACE_YAWS_DEG for a in group]
        if self._held_shape is None or grasp_quat is None:
            a = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            ring = self._held_half() * np.column_stack([np.cos(a), np.sin(a)])
            return {yaw: ring for yaw in yaws}
        q = np.asarray(grasp_quat, dtype=float)
        ee = Rotation.from_quat([q[1], q[2], q[3], q[0]]) * self._grasp_to_ee
        local = np.asarray(self._held_shape, dtype=float) - self._grasp_point
        return {yaw: (Rotation.from_euler("z", np.radians(yaw)) * ee).apply(local)[:, :2] for yaw in yaws}

    @staticmethod
    def _cells_of(footprint: np.ndarray, cell: float) -> np.ndarray:
        """The grid cells (row, column offsets from the grasp point's cell) a footprint covers: the cells whose middles
        lie in the convex hull of its points, and the cells of its points themselves."""
        from scipy.spatial import Delaunay

        pts = np.asarray(footprint, dtype=float)
        own = np.unique(np.floor(pts / cell + 0.5).astype(int), axis=0)
        lo, hi = np.floor(pts.min(axis=0) / cell).astype(int) - 1, np.ceil(pts.max(axis=0) / cell).astype(int) + 1
        grid = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij"), -1).reshape(-1, 2)
        try:
            inside = grid[Delaunay(pts).find_simplex(grid * cell) >= 0]
        except Exception:  # its points all on a line, or too few
            inside = np.zeros((0, 2), int)
        return np.unique(np.vstack([own, inside]), axis=0)

    def _release_spots(self, target: Detection, xy: np.ndarray, held: dict | float, name: str, z: float | None = None,
                       count_only: bool = False, reached_only: bool = False) -> list[tuple[np.ndarray, str, tuple]] | int | None:
        """Where place may let go (chassis xy of the grasp point), best first, at most RELEASE_TRIES as far apart as this
        run's landings miss by, each with why it is not `xy` ("" when it is) and the turns of the hand (PLACE_YAWS_DEG)
        with which the held object would not fit there. `held`: its footprint for each turn (_footprints; a number: a
        ring that large). It fits where all of its footprint lies within the target's extent with its middle on the
        target's flat part by as much as this run's landings miss by, clear of what lies there by as much (the constants'
        comment, TargetShape). `xy` itself when it fits and leaves room for as many more like it as anywhere
        does; else the points that leave room for the most, then those farthest from the edge for this one and the best
        place left for the next, then the nearest to the arm's shoulder and to `xy`. place plans
        the arm for them in turn: the farther side can be out of reach. `xy` alone, with a note, when nothing on the
        target fits; without one when the target's shape cannot be told. `z`: the grasp point's height when letting go;
        spots the reach map says the arm does not get to from here go, by the map with its margin, else by its cells alone
        (all of them stay when none is left, unless reached_only: then none). count_only: how many like it fit on the
        target side by side, clear of what lies there (None when its shape cannot be told)."""
        from scipy import ndimage

        xy = np.asarray(xy, dtype=float)
        if not isinstance(held, dict):  # a size alone: a ring that large, every turn alike
            a = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            ring = float(held) * np.column_stack([np.cos(a), np.sin(a)])
            held = {float(y): ring for group in PLACE_YAWS_DEG for y in group}
        margin = self._measured.bound("landing_m")  # how far this run's landings miss by
        shape = TargetShape.of(target.points, margin / 3)
        if shape is None or not shape.flat.any():
            return None if count_only else [(xy, "", ())]
        cell, rows, cols = shape.cell, shape.inside.shape[0], shape.inside.shape[1]
        reach = np.ceil(margin / cell).astype(int)  # the landing error, in cells, round all of it and what lies there
        disc = np.hypot(*np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1), indexing="ij")) <= reach
        disc_twice = np.hypot(*np.meshgrid(np.arange(-2 * reach, 2 * reach + 1), np.arange(-2 * reach, 2 * reach + 1),
                                           indexing="ij")) <= 2 * reach

        def shifted(grid: np.ndarray, di: int, dj: int) -> np.ndarray:  # out[i, j] = grid[i + di, j + dj], False beyond
            out = np.zeros_like(grid, dtype=bool)
            i0, i1, j0, j1 = max(0, -di), min(rows, rows - di), max(0, -dj), min(cols, cols - dj)
            if i0 < i1 and j0 < j1:
                out[i0:i1, j0:j1] = grid[i0 + di:i1 + di, j0 + dj:j1 + dj]
            return out

        roomy = shape.inside  # all of it within the target's extent ...
        settled = shape.to_flat_edge >= margin  # ... and its middle on the flat part, landing as this run's do

        def cells(yaw: float) -> tuple[np.ndarray, tuple[int, int]]:
            fp = held[yaw]
            return self._cells_of(fp, cell), tuple(np.floor(fp.mean(axis=0) / cell + 0.5).astype(int))

        def fitting(yaw: float, blocked: np.ndarray) -> np.ndarray:  # grasp-point cells where it fits, clear of `blocked`
            offsets, middle = cells(yaw)
            ok = shifted(settled, *middle)
            for di, dj in offsets:
                ok &= shifted(roomy, di, dj) & ~shifted(blocked, di, dj)
            return ok

        def covered(at: tuple[int, int], yaw: float) -> np.ndarray:  # the cells it covers, its grasp point at `at`
            offsets, _ = cells(yaw)
            mark = np.zeros_like(shape.inside)
            for di, dj in offsets:
                i, j = at[0] + di, at[1] + dj
                if 0 <= i < rows and 0 <= j < cols:
                    mark[i, j] = True
            return mark

        def stamp(blocked: np.ndarray, at: tuple[int, int], yaw: float, landed: bool = False) -> np.ndarray:
            """It there, kept clear of by the landing error: of what has `landed` (seen where it lies), once, the error
            of the next one that comes down beside it; of one still to come down, twice, its own as well. Once for both,
            the first cube would go where room for the second is left only if it landed just as
            aimed (2 cm off the middle of a plate 18 cm across); it landed 1 cm nearer the middle, and the second found
            "nothing on it is free for it" and came down on it (in the simulated room)."""
            return blocked | ndimage.binary_dilation(covered(at, yaw), structure=disc if landed else disc_twice)

        def index(p: np.ndarray) -> tuple[int, int]:
            ij = np.floor((np.asarray(p, dtype=float)[:2] - shape.lo) / cell).astype(int)
            return int(ij[0]), int(ij[1])

        # what lies on it: what the view shows higher than the target is there, and what place put on it (as like the held)
        blocked = np.zeros_like(shape.inside)
        high = np.full(shape.inside.shape, -np.inf)  # the highest point of what lies on it, cell by cell
        lying = np.asarray(self._lying_on(shape), dtype=float).reshape(-1, 3)
        for p in lying:
            i, j = index(p)
            if 0 <= i < rows and 0 <= j < cols:
                blocked[i, j] = True
        # how high what lies there stands: as the view shows it (over the places the target's extent encloses too),
        # and what the run put there as it saw it land
        for p in np.vstack([lying, self._lying_in(shape), self._lying_there(shape, name)]):
            i, j = index(p)
            if 0 <= i < rows and 0 <= j < cols:
                high[i, j] = max(high[i, j], float(p[2]))
        there = blocked.copy()  # the cells what lies on it covers, as seen and as placed: the landing error not added
        there |= np.isfinite(high)  # ... and as each was seen when it landed (for where nothing on it has room)
        blocked = ndimage.binary_dilation(blocked, structure=disc) if blocked.any() else blocked
        for _, t, q in self._placements:
            if t == name:
                middle0 = held[0.0].mean(axis=0)
                at0 = index(self._to_base(np.asarray(q, dtype=float))[:2] - middle0)
                blocked = stamp(blocked, at0, 0.0, landed=True)
                there |= covered(at0, 0.0)
        free = fitting(0.0, blocked)
        on_xy = fitting(0.0, np.zeros_like(blocked))
        i_xy, j_xy = index(xy)
        inside_xy = 0 <= i_xy < rows and 0 <= j_xy < cols
        on = bool(inside_xy and on_xy[i_xy, j_xy])
        clear = bool(inside_xy and free[i_xy, j_xy])
        ring_grid = shape.to_edge

        def packed(start: np.ndarray) -> int:  # how many like it fit, packed from the edge in, with `start` blocked
            taken, n = start.copy(), 0
            while True:
                room = fitting(0.0, taken)
                if not room.any():
                    return n
                k = np.argwhere(room)[int(np.argmin(ring_grid[room]))]
                taken = stamp(taken, (int(k[0]), int(k[1])), 0.0)
                n += 1

        if count_only:
            return packed(blocked)
        self._onto_what_lies = False  # whether these spots are on top of what lies there (_room_note says which)

        def within_reach(ij: np.ndarray) -> np.ndarray:
            """Those of the cells the reach map has the arm getting to from here (the grasp point at `z`): all of them
            when it has none, unless reached_only (then none)."""
            if z is None or not len(ij):
                return ij
            side = getattr(self._env, "arm", "left")
            at = shape.lo + (ij + 0.5) * cell

            def reached_by(with_margin: bool) -> np.ndarray:  # at where the arm's model has each (_for_the_arm)
                return np.array([bool(reach_map.configs_reaching(self._for_the_arm(np.array([f[0], f[1], z])), side,
                                                                legs=not reached_only, margin=with_margin)) for f in at])

            reached = reached_by(True)
            if not reached.any():  # none with the map's margin: those its cells have the arm reaching, which the arm's
                reached = reached_by(False)  # plan then decides (the plate 0.72 m off, reached by the IK)
            # where the arm gets to from here (the reach map), else all as before
            return ij[reached] if reached.any() or reached_only else ij

        fits = np.argwhere(free)
        if z is not None and len(fits):
            fits = within_reach(fits)
            if not len(fits):
                return []
        yaws = [float(a) for group in PLACE_YAWS_DEG for a in group]
        fit_by_yaw = {yaw: fitting(yaw, blocked) for yaw in yaws}

        def not_fitting(ij: tuple[int, int]) -> tuple:  # the turns of the hand with which it would not fit there
            return tuple(yaw for yaw in yaws if not fit_by_yaw[yaw][ij[0], ij[1]])

        # why the spot is not the point asked, said of that point (the 8B in the simulated room: told "moved 0.15 m
        # from where asked (past its edge)", it took its cube for lying past the plate's edge and checked it till its calls ran out)
        why = "the point asked is past its edge" if not on else "something lies at the point asked"
        if not len(fits):
            # Nothing on it has the room this run's landings ask for: on it all the same, where it has the most room
            # all round, the lesser of how far its middle is from where the target's flat part ends and from what lies
            # there; then nearest the point asked; the best few, for the arm to plan in turn. Anywhere on it counts, all
            # of the held object within its extent and its middle on its flat part, and not over what lies there while
            # somewhere on it is not. The point asked itself when nowhere on it has more room.
            # (Taking the nearest to the point asked: on the robot that was once 1 cm from the
            # plate's middle with the first cube 4 cm from it, and the second came down on the first three times.
            # Taking only where its middle lay as far from the edge as landings miss by, and of those what the
            # reach map kept: in one run, one landing 5 cm off, left the 3 cm round the middle of a plate 17 cm
            # across, the map the half of that the first cube lay in, and the second came down on the first with the
            # plate's other half empty. Which of the spots the arm gets to, its plan says, in turn.)
            stack = "nothing on it is free for it: it may come to rest on what is there"
            offsets, middle = cells(0.0)
            within = shifted(shape.flat, *middle)
            for di, dj in offsets:
                within &= shifted(roomy, di, dj)
            beside = within.copy()
            for di, dj in offsets:
                beside &= ~shifted(there, di, dj)
            if not beside.any() and np.isfinite(high).any():
                # Nowhere beside what lies there: onto it, the held object's middle on a level top of what lies there,
                # as far from where that top ends as it can be: the same room all round its middle that is asked of the
                # target's own flat part, on the surface it will rest on. The tops, the highest first: the cells within
                # the target's own height noise of the highest left. Until then the spot was the one whose middle lay
                # farthest from what lies there, between two cubes: in the simulated room the third cube was let go
                # across the edges of the other two (on the robot, the second on an edge of the first).
                # What lies there: as the view shows it, and what the run put there as it saw it land (_lying_there).
                level_room, left, band = np.zeros(shape.inside.shape), np.isfinite(high), NOISE_SIGMAS * shape.noise
                while left.any():
                    level = left & (high >= high[left].max() - band)
                    level_room[level] = (ndimage.distance_transform_edt(level) * cell - cell / 2)[level]
                    left &= ~level
                # its middle as far from where the top ends as this run's landings miss by: nearer the edge than that it
                # does not come to rest there. (A whole cell, a third of that, falls short: on the robot
                # the third cube was let go at the right height over a cube 5 cm across, 2.0 cm of top round its
                # middle, this run's landings missing by 3.0 cm, and slid off it to the table beside the plate; picked
                # up again, it went close against the two and stayed.)
                on_top = np.argwhere(shifted(level_room >= max(margin, cell), *middle))
                if reached_only and len(on_top):
                    on_top = within_reach(on_top)
                    if not len(on_top):
                        return []
                if len(on_top):
                    m = np.clip(on_top + np.asarray(middle), 0, [rows - 1, cols - 1])
                    far = np.floor(level_room[m[:, 0], m[:, 1]] / cell)
                    at_it = shape.lo + (on_top + 0.5) * cell
                    order = np.lexsort((np.linalg.norm(at_it - xy, axis=1), -far))
                    spots = []
                    for i in order:
                        if all(np.linalg.norm(at_it[i] - q) >= margin for q, _, _ in spots):
                            spots.append((at_it[i], f"{why}; {stack}", ()))
                        if len(spots) == RELEASE_TRIES:
                            break
                    self._log_only(f"[place] no room on {name} beside what lies on it: onto what lies there, {len(spots)} "
                                   f"spot(s), the first with {far[order[0]] * cell * 100:.1f} cm of level top round its middle")
                    self._onto_what_lies = True
                    return spots
            self._log_only(f"[place] nothing on {name} has the room this run's landings ask for: "
                           + (f"{int(beside.sum())} cell(s) beside what lies on it" if beside.any() else
                              "none beside what lies on it, and no level top of it known"))
            on_it = np.argwhere(beside if beside.any() else within)
            if not len(on_it):
                return [(xy, "", ())]
            if reached_only:
                on_it = within_reach(on_it)
                if not len(on_it):
                    return []
            gap = ndimage.distance_transform_edt(~there) * cell if there.any() else np.full(there.shape, np.inf)

            def clear_by(ij: np.ndarray) -> np.ndarray:  # the room all round its middle, in whole cells
                m = np.clip(np.atleast_2d(ij) + middle, 0, [rows - 1, cols - 1])
                return np.floor(np.minimum(gap[m[:, 0], m[:, 1]], shape.to_flat_edge[m[:, 0], m[:, 1]]) / cell)

            at_it, far = shape.lo + (on_it + 0.5) * cell, clear_by(on_it)
            order = np.lexsort((np.linalg.norm(at_it - xy, axis=1), -far))
            spots = []
            if on and clear_by(np.array([i_xy, j_xy]))[0] >= far[order[0]]:
                spots.append((xy, f"; {stack}", ()))
            for i in order:
                if all(np.linalg.norm(at_it[i] - q) >= margin for q, _, _ in spots):
                    spots.append((at_it[i], f"{why}; {stack}", ()))
                if len(spots) == RELEASE_TRIES:
                    break
            return spots
        if on and clear and packed(stamp(blocked, (i_xy, j_xy), 0.0)) >= packed(blocked) - 1:
            return [(xy, "", not_fitting((i_xy, j_xy)))]  # it takes up no more room there than itself: where asked
        at = shape.lo + (fits + 0.5) * cell
        side = -1.0 if getattr(self._env, "arm", "left") == "right" else 1.0
        shoulder = np.array([0.0, SHOULDER_Y_M * side])  # chassis frame: the arm's shoulder, above the base's centre
        cost = np.linalg.norm(at - shoulder, axis=1) + np.linalg.norm(at - xy, axis=1)
        room = np.array([packed(stamp(blocked, (int(k[0]), int(k[1])), 0.0)) for k in fits])
        ring = ring_grid[fits[:, 0], fits[:, 1]]
        # the room to the edge of this one and of the best place left for the next, whichever is less, to a grid step
        apart_from = np.linalg.norm(at[:, None] - at[None], axis=2) >= 2 * np.max(np.linalg.norm(held[0.0], axis=1)) + 2 * margin
        next_best = np.where(apart_from, ring[None], -np.inf).max(axis=1)
        spare = np.round(np.where(np.isfinite(next_best), np.minimum(ring, next_best), ring) / cell)
        order = np.lexsort((cost, -spare, -room))
        spots: list[tuple[np.ndarray, str, tuple]] = []
        if on and clear:
            if packed(stamp(blocked, (i_xy, j_xy), 0.0)) >= room[order[0]]:  # where asked leaves as much room: there first
                spots.append((xy, "", not_fitting((i_xy, j_xy))))
            why = "to keep room on it for more"
        for i in order:
            if all(np.linalg.norm(at[i] - q) >= margin for q, _, _ in spots):
                spots.append((at[i], why, not_fitting((int(fits[i][0]), int(fits[i][1])))))
                if len(spots) == RELEASE_TRIES:
                    break
        return spots

    def _lying_on(self, shape: TargetShape) -> np.ndarray:
        """The depth points in view (chassis frame) over a target (TargetShape) and higher than the target itself is
        there by more than NOISE_SIGMAS of its noise, the robot and what it holds left out: what lies on it. Empty when
        the view cannot tell."""
        return self._in_view_over(shape, shape.inside)

    def _lying_in(self, shape: TargetShape) -> np.ndarray:
        """As _lying_on, over the places the target's extent encloses and none of its own points were seen in: where
        something lay on it when its outline was taken, the target shows through nowhere, and all but the rim of
        that thing's top is over no cell of the target's (in the simulated room, of two cubes on a plate 17 cm
        across only a ring of cells round each was "on it", and no top to tell a height from)."""
        from scipy import ndimage

        return self._in_view_over(shape, ndimage.binary_fill_holes(shape.inside) & ~shape.inside)

    def _in_view_over(self, shape: TargetShape, cells: np.ndarray) -> np.ndarray:
        """The depth points in view over these cells of a target's grid and higher than the target is there
        (_lying_on)."""
        if not cells.any():
            return np.zeros((0, 3))
        try:
            view = self._view()
        except SkillFailure:
            return np.zeros((0, 3))
        depth = view["images"]["depth"][::2, ::2, 0]
        k, cam = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"])
        keep = np.isfinite(depth) & (depth > 0)
        own = self._self_mask(view)
        if own is not None and own[::2, ::2].shape == keep.shape:
            keep &= ~own[::2, ::2]
        v, u = np.nonzero(keep)
        pts = _lifted(2 * u, 2 * v, depth[v, u], k, cam)
        hand = self._hand()
        if hand is not None and len(pts):
            pts = pts[np.linalg.norm(pts - hand, axis=1) > OWN_HAND_M]
        if not len(pts):
            return np.zeros((0, 3))
        itself = np.maximum(shape.at(shape.top, pts), shape.surface)
        over = shape.at(cells, pts) & (pts[:, 2] > itself + NOISE_SIGMAS * shape.noise)
        return pts[over]

    def _lying_over(self, target: Detection, name: str | None = None) -> np.ndarray:
        """What lies on `target` (its points), on the grid place lays it out on: what the view shows (_lying_on), and,
        for the target `name`, what the run put on it, as each was seen when it landed (_lying_there)."""
        shape = TargetShape.of(target.points, self._measured.bound("landing_m") / 3)
        if shape is None:
            return np.zeros((0, 3))
        seen = np.vstack([np.asarray(self._lying_on(shape), dtype=float).reshape(-1, 3), self._lying_in(shape)])
        return seen if name is None else np.vstack([seen, self._lying_there(shape, name)])

    def _lying_there(self, shape: TargetShape, name: str) -> np.ndarray:
        """What the run put on the target `name`, as each was seen when it landed (_landed_shapes; its points, in the
        chassis frame now, those on the grid of `shape`); of one that another was put on since, only what that one
        does not cover. The view leaves out the robot's own arm and all within OWN_HAND_M of the hand: with the hand
        held out over a target, as approach leaves it with something held, that is all that lies on a small one, and
        place knew of what it had put there only that it was there, not how high it stands (in the simulated room,
        the third cube for a plate 17 cm across: nothing lying on it in view, the two cubes on it under the
        hand). Beside what the view shows, not in its place: of a cube with another's side in front of it the view
        shows the lower part."""
        mine = [pts for at, pts in self._landed_shapes
                if any(q is at and t == name for _, t, q in self._placements)]
        if not mine:
            return np.zeros((0, 3))
        size = shape.inside.shape
        under = np.zeros(size, bool)  # where a thing put there later lies
        out = []
        for pts in reversed(mine):  # the last put there first: what it came to lie on is under it, not what lies there
            pts = self._to_base(pts)
            ij = np.floor((pts[:, :2] - shape.lo) / shape.cell).astype(int)
            ok = (ij >= 0).all(axis=1) & (ij[:, 0] < size[0]) & (ij[:, 1] < size[1])
            keep = ok.copy()
            keep[ok] = ~under[ij[ok, 0], ij[ok, 1]]
            out.append(pts[keep])
            under[ij[keep, 0], ij[keep, 1]] = True
        return np.vstack(out)

    def _held_half(self) -> float:
        """About half the held object's size (the 90th percentile radius of all pick saw of it), HELD_HALF_DEFAULT_M if
        unknown. Of the few points kept for the planner, most at its corners, a block 0.10 m long read 0.06 m, and no
        plate 0.25 m across had room for two."""
        return HELD_HALF_DEFAULT_M if self._held_half_m is None else self._held_half_m

    def _lies_in_note(self, name: str, position: np.ndarray) -> str:
        """", in <target>, where an object was placed earlier" when an object at this position (episode frame) lies in a
        target something was placed in, else "" (for approach's report; find, search and pick say it too)."""
        target = self._placed_in(name, np.asarray(position, dtype=float)[:2])
        return f", in {target}, where an object was placed earlier" if target else ""

    def _placed_in(self, name: str, xy: np.ndarray) -> str | None:
        """The target other than `name` something was placed in that this episode-frame point lies in: within its extent
        (TargetShape), by as much as this run's landings miss by; None otherwise."""
        margin = self._measured.bound("landing_m")
        return next((t for t, zone in self._placed if t != name and zone.at(zone.to_edge, xy)[0] >= -margin), None)

    def _placement_on_line(self, name: str, mask: np.ndarray, k: np.ndarray,
                           world_t_camera: np.ndarray) -> tuple[str, np.ndarray] | None:
        """The target a detection with no depth on it shows an object by `name` in, place having put it there, and
        where place has it (episode frame): one of the
        run's placements by that name lying, as the run has it, on the camera's line through the detection's pixels, or
        off it by no more than the base's moves since may have shifted it (Measured base_pos_m). Its own position, out
        along that line, says nothing of where it lies, and taken for another object of that name it was offered again
        and again (in one run, with both cubes on the plate and the head turned, the green one lay at the view's
        edge, where the depth camera does not reach, and three finds in a row reported it "39 deg to the left, no depth
        on it", 80 s in all)."""
        cam = np.asarray(world_t_camera, dtype=float)
        for placed, target, q in self._placements:
            if placed != name:
                continue
            c = (self._to_base(np.asarray(q, dtype=float)) - cam[:3, 3]) @ cam[:3, :3]
            if c[2] <= 0.05:
                continue
            u, v = k[0, 0] * c[0] / c[2] + k[0, 2], k[1, 1] * c[1] / c[2] + k[1, 2]
            r = k[0, 0] * self._measured.bound("base_pos_m") / c[2]
            window = mask[max(int(v - r), 0):max(int(v + r) + 1, 0), max(int(u - r), 0):max(int(u + r) + 1, 0)]
            if window.size and window.any():
                return target, np.asarray(q, dtype=float)
        return None

    def _other_than_note(self, name: str, other_than: list | None) -> str:
        """What other_than did when a position given there is where something else lies (on the robot: the blue
        plate's position, to find the cube next to it; other_than skips objects by the name searched for there)."""
        notes = []
        for point in [] if other_than is None else np.atleast_2d(np.asarray(other_than, dtype=float)):
            other = next((n for n, p in self._pos.items() if n != name
                          and np.linalg.norm(np.asarray(p)[:2] - point[:2]) < SMALL_PASS_M), None)
            # a placed object by that name there is what other_than is for (as the cube on the blue plate in one run)
            mine = any(o == name and np.linalg.norm(q[:2] - point[:2]) < SMALL_PASS_M for o, _, q in self._placements)
            if other is not None and not mine:
                notes.append(f"; other_than {np.round(point[:2], 2).tolist()} is where {other} is: it leaves out {name} "
                             "found there, it does not look for one near it")
            # one by that name seen there before, neither picked from there nor placed there: likely the one looked for
            # (in a simulated trial: "I'll locate the remaining cube", with the remaining cube's position in other_than)
            seen = any(np.linalg.norm(e.pos[:2] - point[:2]) < SMALL_PASS_M for e in self._sightings.get(name, []))
            picked = any(n == name and np.linalg.norm(q - point[:2]) < 2 * SAME_INSTANCE_M for n, q, _ in self._moved_from)
            if not seen:  # one the run had there before and has measured elsewhere since (Sighting.was_at): where it is now
                moved = [e for e in self._sightings.get(name, [])
                         if any(np.linalg.norm(at - point[:2]) < SMALL_PASS_M for at in e.was_at)]
                seen = any(not self._gone_from(name, e.pos[:2]) for e in moved)
            if seen and other is None and not mine and not picked:
                notes.append(f"; other_than {np.round(point[:2], 2).tolist()} left out the {name} seen there before, "
                             "which has not been picked up or placed")
        return "".join(notes)

    def back_to_start_posture(self) -> None:
        """At the end of a trial, whether done() was called or the calls ran out: the arm back to its working pose, then
        the posture the robot had when the robot client started. Not when the arm cannot get back to its working pose (the posture
        move does not check its path against the table), nor when the robot side refuses (locked, control lost)."""
        from activemoma.envs.tasks.base import RobotHalted

        try:
            # (with no working posture taken, the arms never moved)
            if not (self._go_home() if self._home is not None else not self._took_posture or self._arm_at_work()):
                self._say("[end] the arm is not at its working pose; the posture stays as it is")
                return
            self._env.set_posture_blocking("start")
            self._tilt_cmd = self._tilt_back = None
            self._say("[end] back in the posture the robot started in")
        except (Exception, RobotHalted) as exc:  # locked, control lost, the client gone: the robot stays as it is
            self._say(f"[end] posture not restored: {type(exc).__name__}: {exc}")

    def _carry_height(self) -> bool:
        """The hand straight up, if need be, until what it holds is CARRY_CLEAR_M above the surface it was picked from
        and the gripper CARRY_GRIPPER_M above gripper_min_z (the robot side's carry check); whether it is there."""
        obs = self._env.get_observation()
        ee, min_z = obs.get("ee_pose_xyzw"), getattr(self._env, "gripper_min_z", None)
        points = getattr(self._env, "gripper_points", None)
        if ee is None or min_z is None or points is None or self._held is None:
            return False
        rot = Rotation.from_quat(np.asarray(ee[3:7], dtype=float))
        pos = np.asarray(ee[:3], dtype=float)
        need = float(min_z) + CARRY_GRIPPER_M - float((pos + rot.apply(np.asarray(points)))[:, 2].min())
        if self._held_surface is not None:
            held = self._held_points(self._grasp_point + rot.inv().apply([0.0, 0.0, -self._held[1]]))
            low = float((pos + rot.apply(held))[:, 2].min())
            need = max(need, self._held_surface + CARRY_CLEAR_M - low)
        if need <= 0.002:
            return True
        try:
            self._lift(need + 0.005)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            if _out_of_time(exc):
                raise
            return False
        return True

    def _in_hand(self, skill: str, name: str) -> np.ndarray:
        """find's and search's answer for the object in the gripper: where the hand is (once, told the pick had
        failed, the policy looked all round the room for the banana in its hand)."""
        hand = self._hand()
        where = "" if hand is None else f" at {np.round(hand, 2).tolist()}"
        self._say(f"[{skill}] {name} is in the gripper{where}, held since pick and not let go yet")
        return np.asarray(hand if hand is not None else [np.nan] * 3, dtype=float)

    def _hand_now(self) -> None:
        """After every tool: what the gripper holds as the tools know it, and whether its reading still agrees."""
        if self._held is None:
            self._say("[gripper: empty]")
            return
        width = None
        with contextlib.suppress(Exception):
            width = self._gripper_width()
        if width == 0.0:
            # Closed on nothing: what it held is not in it any more, and every tool goes by that (in one run
            # the brick slipped out after the lift; this line said "it may have dropped it" while find still answered
            # "in the gripper, held since pick", and the policy carried the empty gripper to the plate before it let go)
            name = self._held[0]
            self._held = self._held_shape = None
            self._release_plan = None
            self._say(f"[gripper: empty; its reading says it closed on nothing: {name} dropped since pick]")
            return
        self._say(f"[gripper: holding {self._held[0]}]")

    def _placed_so_far(self) -> None:
        """After every tool: the placements place has confirmed so far, so the policy need not keep count (on
        the robot: it lost track of which cube had gone where)."""
        # By name and target, with how many (in one run, both bricks on the plate, listed one by one 5 cm
        # apart, "[4.79, -0.59]" and "[4.78, -0.64]"; the policy took them for one and searched on. Asked again at that
        # point, it called done with them said as "2 yellow LEGO bricks on blue plate, at ... and ...")
        if self._placements:
            groups: dict[tuple[str, str], list] = {}
            for o, t, p in self._placements:
                groups.setdefault((o, t), []).append(np.round(p[:2], 2).tolist())
            self._say("[placed so far: " + "; ".join(
                f"{o} on {t} at {at[0]}" if len(at) == 1 else
                f"{len(at)} {_plural(o)} on {t}, at {', '.join(str(a) for a in at[:-1])} and {at[-1]}"
                for (o, t), at in groups.items()) + "]")
        if self._task_done_seen:
            # What the last place saw holds until something is taken up again, and is said with every report till
            # then. In one run (four things on two plates on two table tops): all placed as the task says and
            # "it sees the task done" at the end of that place's report; two calls on, the blue plate with its banana
            # and cube in the picture, the policy wrote "the task is not complete", and set out to move the banana to
            # the other plate. That request sent again with this line: "the tool reports that all four items are on
            # the correct plates".
            self._say("[task: seen done by the tools after the last place; nothing moved since]")

    def _view(self) -> dict[str, Any]:
        view = self._env.get_observation().get("robot0_robotview")
        if view is None:
            raise SkillFailure("no camera image from the robot")
        if view.get("done_seq", 0) < getattr(self._env, "command_seq", 0):
            # after a camera stall, approach planned the same leg again from the view before its move
            raise SkillFailure("no camera image from the robot since its last move")
        if self._scene_view is not view and "depth" in (view.get("images") or {}):  # read already: into the scene
            self._integrate(view)
        return view

    def _eye_z(self) -> float | None:
        """How high the head camera stood in the view last read into the scene map (the floor at 0): where a stance's
        line of sight to its target starts from (SceneMap.open_between). None before any view."""
        view = self._scene_view
        try:
            return None if view is None else float(np.asarray(view["pose_mat"], dtype=float)[2, 3])
        except (KeyError, TypeError, ValueError, IndexError):
            return None

    def _integrate(self, view: dict | None = None) -> None:
        """A view's depth into the scene map (episode frame), without the robot itself: its base and torso (within
        OWN_BODY_M of the base's centre), both arms and grippers (_own_arm_points), the hand and what it holds. Once
        per view; light: SCENE_COLUMNS columns of it."""
        if view is None:
            view = self._view()
        if self._scene_view is view or "pose_mat" not in view or "intrinsics" not in view:
            return
        self._scene_view = view
        try:
            full = view["images"]["depth"]
            step = max(1, int(full.shape[1]) // SCENE_COLUMNS)
            depth = full[::step, ::step, 0]
        except (KeyError, TypeError, IndexError, AttributeError):
            return
        self._note_reach(view)
        k, cam = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"], dtype=float)
        keep = np.isfinite(depth) & (depth > 0)
        own = self._own_arm_points()
        if own is not None:
            # where the arms and grippers are in the image, and a margin round them, whatever depth reads there: the
            # depth at an object's outline smears along the line of sight, so points in 3D near the arm are not all
            # of it (on the robot, with the hands raised in front of the camera, approach found the floor
            # just ahead never clear and stopped 0.2-0.46 m short, call after call)
            keep &= ~self._outline_in_image(own, cam, k, step, depth.shape)
        v, u = np.nonzero(keep)
        pts = _lifted(step * u, step * v, depth[v, u], k, cam)
        pts = pts[np.linalg.norm(pts[:, :2], axis=1) > OWN_BODY_M]
        hand = self._hand()
        if hand is not None and len(pts):
            pts = pts[np.linalg.norm(pts - hand, axis=1) > OWN_HAND_M]
        pts = pts[self._off_arms(pts, own)]
        if len(pts):
            # with where the camera stood: the cells its lines of sight passed over are seen through (scene.open_between)
            self._scene.integrate(self._to_world(pts), may_lower=self._at_home(), origin=self._to_world(cam[:3, 3]))

    def _note_reach(self, view: dict) -> None:
        """How far the depth camera gives depth (MEDIAN_MIN_POINTS comment), from this frame, once per frame: the distance
        from the camera of its MIN_POINTS-th farthest pixel with depth, so that a few stray points do not count, kept as
        the run's running maximum (a frame looking down at a table shows how far the table goes, not the camera). A
        distance along the pixel's line, not its depth: how far the light goes is what limits the camera."""
        if "reach_m" in view:
            return
        view["reach_m"] = None
        depth, k = view["images"]["depth"][:, :, 0], np.asarray(view["intrinsics"], dtype=float)
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        if len(v) < MIN_POINTS:
            return
        far = depth[v, u] * np.sqrt(1.0 + ((u - k[0, 2]) / k[0, 0]) ** 2 + ((v - k[1, 2]) / k[1, 1]) ** 2)
        view["reach_m"] = float(np.partition(far, len(far) - MIN_POINTS)[len(far) - MIN_POINTS])
        self._reach_m = max(self._reach_m or 0.0, view["reach_m"])

    @staticmethod
    def _off_arms(pts: np.ndarray, own: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
        """Which of these chassis-frame depth points lie off the robot's own arms and grippers in 3D: beyond OWN_ARM_M of
        the arms' outline and OWN_HAND_M of the grippers' corners (_own_arm_points); all of them when that is not known."""
        off = np.ones(len(pts), dtype=bool)
        if own is None or not len(pts):
            return off
        from scipy.spatial import cKDTree

        for outline, reach in zip(own, (OWN_ARM_M, OWN_HAND_M), strict=True):
            near, _ = cKDTree(outline).query(pts, distance_upper_bound=reach)
            off &= ~np.isfinite(near)
        return off

    def _self_mask(self, view: dict) -> np.ndarray | None:
        """The view's pixels on the robot's own arms and grippers (at the joints the robot reports now), once per view;
        None when it cannot tell. Detections and what lies on a target leave them out (in one run, with the
        arm held out over the table after a pick, the plate's points took in the hand and the cube, it read 0.38 m
        across instead of 0.2, and place said there was no room left on it while it was empty)."""
        if "self_mask" not in view:
            own = view["own_points"] = self._own_arm_points()  # also for _detections' look in 3D
            try:
                shape = view["images"]["rgb"].shape[:2]
            except (KeyError, TypeError, AttributeError):
                return None
            view["self_mask"] = None if own is None else self._outline_in_image(
                own, np.asarray(view["pose_mat"], dtype=float), np.asarray(view["intrinsics"]), 1, shape)
        return view["self_mask"]

    @staticmethod
    def _outline_in_image(own: tuple[np.ndarray, np.ndarray], cam: np.ndarray, k: np.ndarray, step: int,
                          shape: tuple[int, int]) -> np.ndarray:
        """Pixels (of an image every `step`th pixel of the view's, `shape`) on the arms and grippers seen from the
        camera at `cam`: discs of ARM_RADIUS_M (GRIPPER_DISC_M round the grippers' corners) round their outline points,
        and HIDE_MARGIN_PX more. Their real size: 0.2 m round the grippers (as OWN_HAND_M in 3D) hid the floor from 0.6
        to 1.5 m ahead in the working posture, and approach drove 0.65 m at a time."""
        import cv2

        mask = np.zeros(shape, np.uint8)
        for outline, radius in zip(own, (ARM_RADIUS_M, GRIPPER_DISC_M), strict=True):
            c = (np.asarray(outline, dtype=float) - cam[:3, 3]) @ cam[:3, :3]
            c = c[c[:, 2] > 0.05]
            if not len(c):
                continue
            u = (k[0, 0] * c[:, 0] / c[:, 2] + k[0, 2]) / step
            v = (k[1, 1] * c[:, 1] / c[:, 2] + k[1, 2]) / step
            r = (k[0, 0] * radius / c[:, 2] + HIDE_MARGIN_PX) / step
            for x, y, rr in zip(u, v, r, strict=True):
                if -rr <= x < shape[1] + rr and -rr <= y < shape[0] + rr:
                    cv2.circle(mask, (int(round(x)), int(round(y))), max(1, int(round(rr))), 1, -1)
        return mask.astype(bool)

    @_spends("planning")
    def _stance_plan(self, *args, **kwargs):
        """nav.plan_stance, its time on the tool call's account."""
        return nav.plan_stance(*args, **kwargs)

    def _time_services(self) -> None:
        """The detector, the VLM's checks and the grasp proposals, each wrapped once so that a tool call's account
        (_where_it_went) has how often and how long they were asked; what the wrapped callable carries (a check's
        tells_far) stays readable on the wrapper."""
        for attr, kind in (("sam3_seg_fn", "SAM3"), ("name_check_fn", "VLM"), ("on_check_fn", "VLM"),
                           ("count_check_fn", "VLM"), ("done_check_fn", "VLM"), ("record_check_fn", "VLM"),
                           ("grasp_net_plan_fn", "grasps")):
            fn = getattr(self, attr, None)
            if fn is None or getattr(fn, "timed_as", None) is not None:
                continue

            def timed(*args, _fn=fn, _kind=kind, **kwargs):
                t0 = time.perf_counter()
                try:
                    return _fn(*args, **kwargs)
                finally:
                    entry = self._spent.setdefault(_kind, [0, 0.0])
                    entry[0] += 1
                    entry[1] += time.perf_counter() - t0

            for name, value in getattr(fn, "__dict__", {}).items():
                setattr(timed, name, value)
            timed.timed_as = kind
            setattr(self, attr, timed)

    def _cfg(self) -> dict:
        return getattr(self._env, "cfg", None) or {}

    def _pretask(self) -> dict:
        """The working posture as configured (activemoma_astribot.json live.pretask), {} without one."""
        return (self._cfg().get("live") or {}).get("pretask") or {}

    def _arm_planner(self):
        """The arm model and planner, made on first use; None without the robot's arm frames in the config."""
        if self._planner is None and "ee_frame" in self._cfg():
            from activemoma.integrations.astribot.arm_planner import ArmPlanner

            self._planner = ArmPlanner(self._env.arm, self._cfg())
        return self._planner

    def _arm_moved(self, joints: np.ndarray | None = None, torso: np.ndarray | None = None,
                   position: np.ndarray | None = None) -> None:
        """This run's arm end error (Measured "arm_end_m"), after a move the robot side took as done: the arm model's
        hand at the joints and torso the robot now reports, against its hand at the joints (and torso) the move was sent
        to, or against the end-effector position a straight line was sent to. Both by the same model, so that what the
        model gets wrong is not counted here ("model_hand_m" is)."""
        planner = self._arm_planner()
        obs = self._env.get_observation()
        q, t = obs.get("robot_joint_pos"), obs.get("torso_joint_pos")
        if planner is None or q is None:
            return
        here = planner.kin.fk(np.asarray(q[:7], dtype=float), planner.world_t_torso(t))[:3, 3]
        if position is not None:
            aim = np.asarray(position, dtype=float)[:3]
        elif joints is not None:
            aim = planner.kin.fk(np.asarray(joints, dtype=float)[:7], planner.world_t_torso(t if torso is None else torso))[:3, 3]
        else:
            return
        self._measured.add("arm_end_m", float(np.linalg.norm(here - aim)))

    def _in_work_posture(self) -> bool:
        """The working posture taken: since it was (a reach may have bent the torso and left the arm out from it), or
        the torso as the working posture has it, at most bent further at the waist, and the arm at its working pose."""
        if self._home is not None:
            return True
        torso, pretask = self._torso_now(), self._pretask()
        if torso is not None and pretask.get("torso") is not None:
            off = torso - np.asarray(pretask["torso"], dtype=float)
            tol = float(pretask["tol"])
            if max(abs(off[0]), abs(off[1]), abs(off[3])) > tol or off[2] < -tol:
                return False
        return self._arm_at_work()

    def _remember_home(self) -> None:
        if self._home is None and self._in_work_posture():
            with contextlib.suppress(Exception):
                self._home = self.get_end_effector_pose()
                joints = self._env.get_observation().get("robot_joint_pos")
                self._home_joints = None if joints is None else np.asarray(joints[:7], dtype=float)
                # the configured pretask torso when the torso is at it: a measured one took each settling error along
                # (a pick straightened to 0.017 rad off, the next place's working pose was that, and so on
                # towards the robot side's 0.08 rad drive limit)
                torso, pretask = self._torso_now(), self._pretask().get("torso")
                self._home_torso = np.asarray(pretask, dtype=float) if torso is not None and pretask is not None and \
                    float(np.abs(torso - np.asarray(pretask, dtype=float)).max()) <= float(self._pretask()["tol"]) else torso

    def _arm_at_work(self) -> bool:
        """The hand where the pretask posture puts it (activemoma_astribot.json live.pretask, through the arm model): within
        HOME_TOL_M and ARM_PRETASK_TOL_RAD; True when that cannot be told. Before a home pose is recorded, the head and
        torso alone do not show where the arm is. Not the joints themselves: seven of them give the hand
        its six degrees of freedom, and once the hand was back there after a straight-line return with the joints
        0.21 rad off, so no home was recorded and pick did not take the cube back out of the way."""
        cfg = self._cfg()
        key = f"arm_{getattr(self._env, 'arm', 'left')}"
        target = (self._work_arms or self._pretask()).get(key)
        obs = self._env.get_observation()
        ee = obs.get("ee_pose_xyzw")
        if target is None or ee is None or "ee_frame" not in cfg:
            return True
        self._arm_planner()
        pose = self._planner.kin.fk(np.asarray(target, dtype=float), self._planner.world_t_torso(obs.get("torso_joint_pos")))
        turn = (Rotation.from_matrix(pose[:3, :3]).inv() * Rotation.from_quat(np.asarray(ee[3:7]))).magnitude()
        return float(np.linalg.norm(pose[:3, 3] - np.asarray(ee[:3]))) <= HOME_TOL_M and turn <= ARM_PRETASK_TOL_RAD

    def _go_home(self) -> bool:
        """Back to the arm's working pose, with the torso as it was then, out of the head camera's view of the table;
        whether the arm and the torso are there."""
        if self._home is None:
            return True
        if not self._at_home():
            if self._held is not None:  # up clear of what stands on the table first (on its way back
                self._carry_height()  # the banana swept the red cube)
            straighten = self._straighten()
            try:
                # in joint space when it can (from a grasp straight down the arm has to reconfigure, which
                # no straight line does), else the straight line; a leaning torso straightens only in joint space
                if self._home_joints is not None and hasattr(self._env, "move_joints_blocking"):
                    try:
                        route = self._route_home(straighten)
                    except Exception as exc:  # the planner's own fault: go home as before
                        if _out_of_time(exc):
                            raise
                        route = [self._home_joints]
                    if route is None:
                        return False
                    for via in route[:-1]:
                        try:
                            self._env.move_joints_blocking(via)
                            self._arm_moved(joints=via)
                        except (RuntimeError, ValueError, TimeoutError) as exc:
                            if _out_of_time(exc):
                                raise
                    try:
                        if straighten is None:
                            self._env.move_joints_blocking(self._home_joints)
                            self._arm_moved(joints=self._home_joints)
                        else:
                            try:
                                self._env.move_joints_blocking(self._home_joints, torso=straighten)
                                self._arm_moved(joints=self._home_joints, torso=straighten)
                            except ValueError as exc:
                                # The robot side refused the arm and the torso going back in one move (its SDK's
                                # self-collision check of that move): in two, the torso first with the arm as it is,
                                # which the robot side checks the same way, then the arm, as it goes back whenever
                                # the torso is upright. In one run, after a pick 0.44 m from the base, the
                                # upper arm in against the body and the torso leaning 0.59 rad, the one move was
                                # refused four times; approach said "the arm could not get back to its working pose"
                                # three times and the policy let the cube go on the table.
                                if "self-collision" not in str(exc):
                                    raise
                                here = np.asarray(self._env.get_observation()["robot_joint_pos"][:7], dtype=float)
                                self._log_only(f"[home] {exc}; the torso first, then the arm")
                                self._env.move_joints_blocking(here, torso=straighten)
                                self._arm_moved(joints=here, torso=straighten)
                                self._env.move_joints_blocking(self._home_joints)
                                self._arm_moved(joints=self._home_joints)
                    except ValueError:
                        if straighten is not None:
                            raise
                        self.goto_pose(*self._home)
                else:
                    self.goto_pose(*self._home)
            except Exception as exc:
                if _out_of_time(exc):
                    raise
        return self._at_home()

    def _straighten(self) -> np.ndarray | None:
        """The torso to go back to on the way home when it is away from where it was at the working pose, else None."""
        torso = self._torso_now()
        return None if torso is None or self._home_torso is None or \
            float(np.abs(torso - self._home_torso).max()) <= TORSO_HOME_TOL_RAD / 2 else self._home_torso

    def _held_in_ee(self, q_now: np.ndarray, world_t_torso: np.ndarray) -> np.ndarray | None:
        """A held object's points in the end-effector frame (it hangs below the grasp point), None with an empty hand."""
        if self._held is None:
            return None
        ee_rot = Rotation.from_matrix(self._planner.kin.fk(q_now, world_t_torso)[:3, :3])
        return self._held_points(self._grasp_point + ee_rot.inv().apply([0.0, 0.0, -self._held[1]]))

    def _route_home(self, straighten: np.ndarray | None, only_out: bool = False) -> list[np.ndarray] | None:
        """Joint targets from where the arm is back to its working pose (ArmPlanner.route_home). After letting go, from
        inside of the working pose and not near it, out to the arm's own side first. Straight back when the arm cannot be told, or no way is clear with an empty hand: the robot side then
        decides. None with something held and no way clear for it: the robot side checks only the gripper and would let
        the held object through the table; only_out: when no way out is clear."""
        planner = self._arm_planner()
        obs = self._env.get_observation()
        joints, torso = obs.get("robot_joint_pos"), obs.get("torso_joint_pos")
        if joints is None or planner is None or self._home_joints is None:
            return None if only_out else [self._home_joints]
        q_now = np.asarray(joints[:7], dtype=float)
        world_t_torso = planner.world_t_torso(torso)
        out = False
        if self._held is None and not only_out:
            side = -1.0 if planner.side == "right" else 1.0  # chassis y: the left arm's side is +y
            hand = planner.kin.fk(q_now, world_t_torso)[:3, 3]
            home = planner.kin.fk(self._home_joints, world_t_torso)[:3, 3]
            out = float(np.linalg.norm((hand - home)[:2])) > HOME_NEAR_M and side * (hand[1] - home[1]) < -OWN_SIDE_M
        route = planner.route_home(q_now, self._home_joints, world_t_torso, torso_now=None if straighten is None else torso,
                                   torso_home=straighten, held=self._held_in_ee(q_now, world_t_torso),
                                   heights=self._seen_heights(), out=out, only_out=only_out, say=self._log_only)
        return [self._home_joints] if route is None and self._held is None and not only_out else route

    def _at_home(self) -> bool:
        hand = self._hand()
        if hand is None or self._home is None:
            return True
        return float(np.linalg.norm(hand - self._home[0])) <= HOME_TOL_M and self._torso_upright()

    def _torso_upright(self) -> bool:
        """Whether the torso is back where it was at the working pose (as the robot side wants it for driving)."""
        torso = self._torso_now()
        return torso is None or self._home_torso is None or \
            float(np.abs(torso - self._home_torso).max()) <= TORSO_HOME_TOL_RAD

    def _torso_now(self) -> np.ndarray | None:
        with contextlib.suppress(Exception):
            torso = self._env.get_observation().get("torso_joint_pos")
            return None if torso is None else np.asarray(torso, dtype=float)
        return None

    def _hand(self) -> np.ndarray | None:
        with contextlib.suppress(Exception):
            return np.asarray(self.get_end_effector_pose()[0], dtype=float)
        return None

    def _arm_state(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        obs = self._env.get_observation()
        joints, torso = obs.get("robot_joint_pos"), obs.get("torso_joint_pos")
        return (None if joints is None else np.asarray(joints[:7], dtype=float),
                None if torso is None else np.asarray(torso, dtype=float))

    def _gripper_reading(self) -> float | None:
        """The gripper's joint reading (the last entry of robot_joint_pos; see GRIPPER_ON_NOTHING), None without one."""
        if GRIPPER_ON_NOTHING is None:
            return None
        joints = self._env.get_observation().get("robot_joint_pos")
        # 7 arm joints and then the gripper: without the gripper's state the last entry is a wrist joint
        return None if joints is None or len(joints) < 8 else float(joints[7])

    def _gripper_width(self) -> float | None:
        """How wide what the closed gripper holds is (m), by its reading: 0.0 when it closed on nothing (a reading
        closings on nothing give, GRIPPER_ON_NOTHING, or within their own spread below them); None without a reading."""
        reading = self._gripper_reading()
        if reading is None:
            return None
        low, high = GRIPPER_ON_NOTHING
        if reading > low - (high - low):
            return 0.0
        return max((low + high) / 2 - reading, 0.0) / GRIPPER_PER_M

    # ------------------------------------------------------------------ the head
    def _head_now(self) -> np.ndarray | None:
        with contextlib.suppress(Exception):
            head = self._env.get_observation().get("head_joint_pos")
            if head is not None and len(head) == 2:
                return np.asarray(head, dtype=float)
        return None

    def _front_pan(self) -> float:
        """The head's pan in the working posture (activemoma_astribot.json live.pretask), which faces the front."""
        live = (getattr(self._env, "cfg", None) or {}).get("live") or {}
        head = (live.get("pretask") or {}).get("head")
        return 0.0 if head is None else float(head[0])

    def _working_tilt(self) -> float | None:
        """The head's tilt in the working posture (activemoma_astribot.json live.pretask), looking down at the table."""
        live = (getattr(self._env, "cfg", None) or {}).get("live") or {}
        head = (live.get("pretask") or {}).get("head")
        return None if head is None else float(head[1])

    def _set_head(self, pan: float, tilt: float | None = None) -> None:
        """The head to `pan` and, given, to `tilt` (else the robot side keeps the tilt it was sent to last)."""
        if tilt is None:
            self._env.set_head_blocking(pan)
        else:
            self._env.set_head_blocking(pan, tilt)
            self._tilt_cmd = float(tilt)
        head = self._head_now()
        if head is not None:
            self._measured.add("head_rad", max(abs(float(head[0]) - float(pan)),
                                               0.0 if tilt is None else abs(float(head[1]) - float(tilt))))

    def _tilt_to_return(self, head: np.ndarray) -> float:
        """The tilt for _face_front to return the head to: the one it was last sent to, while it is near that, else
        where it is. The head stops about 0.03 rad short of a tilt it is sent to, and with where it stopped as the tilt
        to return to, each look along the way and back raised it by that much (in one run from 0.83 to 0.55
        rad over six approaches; at under 44 deg down approach no longer took the robot for in its working posture and
        refused, call after call, to raise the arms next to the table)."""
        now = float(head[1])
        return self._tilt_cmd if self._tilt_cmd is not None and abs(self._tilt_cmd - now) <= HEAD_SHORT_RAD else now

    def _head_down(self) -> None:
        """In the working posture with the camera not looking down at the table (the head left raised), the head back to
        the working posture's tilt, facing the front. Only logged when it cannot."""
        tilt = self._working_tilt()
        if tilt is None or not self._can_turn_head():
            return
        try:
            if self._in_work_posture() and float(np.asarray(self._view()["pose_mat"])[2, 2]) >= LOOKING_DOWN_AXIS_Z:
                self._set_head(self._front_pan(), tilt)
                self._tilt_back = None
        except Exception as exc:
            if _out_of_time(exc):
                raise
            self._log_only(f"[head] could not tilt back down to the table: {type(exc).__name__}: {exc}")

    def _other_tilt(self) -> float | None:
        """The tilt for _look_around's second sweep: up to live.head_look's (about 25 deg below horizontal: the table top
        from about 0.5 m out to beyond 2 m, and the room farther off) while the head looks down at the table as in the
        working posture. With the head raised already: down to the working posture's, when a table top the scene map
        holds lies nearer than the raised head shows it (_table_under_the_view); otherwise None, as at the start of a
        run, where down would show the floor round the robot,
        or when it cannot tell. In one run, the base 0.8 m from the cubes with the head raised, find and
        search looked ahead, left and right over the table and saw none of them; the one that came into the image's
        bottom edge, half of it, was taken for an eraser."""
        head = self._head_now()
        live = (getattr(self._env, "cfg", None) or {}).get("live") or {}
        up, down = live.get("head_look"), (live.get("pretask") or {}).get("head")
        if head is None or up is None or down is None:
            return None
        up, down = float(up[1]), float(down[1])
        if abs(float(head[1]) - down) < abs(float(head[1]) - up):
            return up
        return down if self._table_under_the_view() else None

    def _table_under_the_view(self) -> bool:
        """Whether a table top the scene map holds comes up to where the image's bottom edge ends the view of it, the
        head as it is, within what the look around turns over: by the camera's pose and intrinsics, to within the
        map's cells. The map holds only what was seen, so a top that reaches that edge goes on under the view (or
        ends just there). False when that cannot be told."""
        try:
            view = self._view()
            k, cam = np.asarray(view["intrinsics"], dtype=float), np.asarray(view["pose_mat"], dtype=float)
            rows, cols = (int(n) for n in np.asarray(view["images"]["rgb"]).shape[:2])
        except (SkillFailure, KeyError, TypeError, ValueError):
            return False
        self._integrate(view)  # what this view shows of it, too: find and search do not otherwise add to the scene map
        axis, eye = cam[:3, 2], cam[:3, 3]
        lowest = float(np.arctan2(-axis[2], np.hypot(axis[0], axis[1]))) + float(np.arctan(rows / 2 / k[1, 1]))
        if not 0.0 < lowest < np.pi / 2:
            return False
        widest = max(abs(a) for a in LOOK_PANS_RAD) + float(np.arctan(cols / 2 / k[0, 0]))
        for surface in self._scene.surfaces():
            drop = float(eye[2]) - float(surface["z"])
            if drop <= 0.0:
                continue
            xy = np.asarray(surface["xy"], dtype=float)
            local = self._to_base(np.column_stack([xy, np.full(len(xy), float(surface["z"]))]))[:, :2] - eye[:2]
            under = (np.hypot(local[:, 0], local[:, 1]) <= drop / np.tan(lowest) + 2 * self._scene.cell) & \
                (np.abs(np.arctan2(local[:, 1], local[:, 0])) <= widest)
            if under.any():
                return True
        return False

    def _can_turn_head(self) -> bool:
        """Whether the robot client reports the head and the backend can turn it (older clients do not)."""
        return hasattr(self._env, "set_head_blocking") and self._head_now() is not None

    def _turn_head(self, pan: float) -> None:
        """The head to this pan (left positive, within LOOK_MAX_PAN_RAD); the robot side keeps the tilt."""
        self._set_head(float(np.clip(pan, -LOOK_MAX_PAN_RAD, LOOK_MAX_PAN_RAD)))

    def _face_front(self) -> None:
        """The head back to the front if it is turned, and to the tilt it had before _look_at moved it (else the tilt as
        the robot side keeps it)."""
        head = self._head_now()
        if head is None or not hasattr(self._env, "set_head_blocking"):
            return
        tilt, self._tilt_back = self._tilt_back, None
        if tilt is not None and abs(float(head[1]) - tilt) > HEAD_FRONT_TOL_RAD:
            self._set_head(self._front_pan(), tilt)
        elif abs(float(head[0]) - self._front_pan()) > HEAD_FRONT_TOL_RAD:
            self._set_head(self._front_pan())

    def _look_at(self, position: np.ndarray, move: tuple[float, float, float] | None = None) -> bool:
        """The camera on a remembered position (episode frame): the pan as _turn_head_towards turns it, and the tilt
        that puts the position on the camera's axis, within the live head_range; _face_front tilts it back. The angles are those the head turns by, about the torso's
        end (_head_frame): the chassis's were right only with the torso upright (in one run, with the waist still
        bent 0.6 rad after a pick, this look at the plate ended at pan -0.9 and tilt 0.57, and it stayed out of the depth
        camera's view; the same in the small world: 17-70 deg off). Whether the head moved."""
        if not self._can_turn_head():
            return False
        pose = np.asarray(self._view()["pose_mat"], dtype=float)
        p = self._to_base(np.asarray(position, dtype=float))
        if move is not None:  # where it will be once the base has made this move (turn first, then (dx, dy) as before)
            p[:2] = _rot(-move[2]) @ (p[:2] - np.asarray(move[:2], dtype=float))
        axis, frame = pose[:3, 3], self._head_frame()
        if frame is not None:
            to_frame = np.linalg.inv(frame)
            pose, p = to_frame @ pose, to_frame[:3, :3] @ p[:3] + to_frame[:3, 3]
            axis = np.array([0.0, 0.0, HEAD_AXIS_ABOVE_TORSO_END_M])
        off = float(np.arctan2(p[1] - axis[1], p[0] - axis[0]) - np.arctan2(pose[1, 2], pose[0, 2]))
        head = self._head_now()
        pan = float(np.clip(head[0] + np.arctan2(np.sin(off), np.cos(off)), -LOOK_MAX_PAN_RAD, LOOK_MAX_PAN_RAD))
        z, rel = pose[:3, 2], p[:3] - pose[:3, 3]  # the camera's axis; the position from the camera
        down_now = float(np.arctan2(-z[2], np.hypot(z[0], z[1])))
        down_wanted = float(np.arctan2(-rel[2], np.hypot(rel[0], rel[1])))
        live = (getattr(self._env, "cfg", None) or {}).get("live") or {}
        bounds = live.get("head_range") or {"lower": [-1.0, -0.2], "upper": [1.0, 0.95]}
        tilt = float(np.clip(head[1] + down_wanted - down_now, float(bounds["lower"][1]) + HEAD_FRONT_TOL_RAD,
                             float(bounds["upper"][1]) - HEAD_FRONT_TOL_RAD))
        if abs(pan - float(head[0])) <= HEAD_FRONT_TOL_RAD and abs(tilt - float(head[1])) <= HEAD_FRONT_TOL_RAD:
            return False
        if self._tilt_back is None:
            self._tilt_back = self._tilt_to_return(head)
        self._set_head(pan, tilt)
        return True

    def _look_again(self, name: str, det: Detection | None, seen: list[Detection], pick) -> tuple[Detection | None, list[Detection], bool]:
        """`det`, the one `pick` chose of `seen`; or, with no depth on it while it may lie within the depth camera's reach
        (MEDIAN_MIN_POINTS comment), as a look at it shows it: the camera pointed along its line (_look_at works on its
        direction marker: only the direction matters), and of what it shows then the one it points at, if `pick` takes
        that. Once: still no depth on it, it stays its direction only. Beyond the reach no head turn, nor where the camera
        looks at it already. The one place find, search and approach do this. Returns the detection, those seen in the view
        it came from, and whether the head moved: the positions are in the chassis frame, which the head does not move, and
        it stays on what it looked at unless the caller turns it back."""
        if det is None or not det.rough or det.floor_m is None:
            return det, seen, False
        if self._reach_m is None or not det.floor_m <= self._reach_m:
            self._log_only(f"[look again] not at {name}: no depth on it, up to {det.floor_m:.2f} m along the camera's line, the "
                           f"depth camera reaching {'nothing yet' if self._reach_m is None else f'{self._reach_m:.2f} m'}")
            return det, seen, False
        try:
            if not self._look_at(self._to_world(det.position)):
                return det, seen, False
        except (RuntimeError, ValueError, TimeoutError) as exc:
            if _out_of_time(exc):
                raise
            self._log_only(f"[look again] the head could not turn to {name}: {exc}")
            return det, seen, True  # it may have moved part of the way
        again = self._detections(name)
        k = np.asarray(self._view()["intrinsics"], dtype=float)

        def off_the_axis(d: Detection) -> float:  # the one the camera points at now: the camera moved, so no line tells
            v, u = np.nonzero(d.mask)
            return float(np.hypot(np.median(u) - k[0, 2], np.median(v) - k[1, 2]))

        found = pick(name, sorted(again, key=off_the_axis)[:1])
        self._log_only(f"[look again] {name}, no depth on it, at most {det.floor_m:.2f} m along the camera's line, the depth "
                       f"camera reaching {self._reach_m:.2f} m: " + ("not made out from there" if found is None else
                                                                     "still no depth on it" if found.rough else
                                                                     f"{self._base_distance(found.position):.2f} m from the base"))
        return (det, seen, True) if found is None else (found, again, True)

    def _face_front_after(self) -> None:
        """_face_front where a skill ends with an error already on its way: a second error is only logged."""
        try:
            self._face_front()
        except Exception as exc:
            if _out_of_time(exc):
                raise
            print(f"[head] could not turn back to the front: {type(exc).__name__}: {exc}")

    def _head_frame(self) -> np.ndarray | None:
        """The frame the head turns in (chassis frame, 4 x 4): the torso's end as the torso is now (arm model), its z axis
        the head's pan axis, which stands HEAD_AXIS_ABOVE_TORSO_END_M up it; None without the arm model."""
        if "ee_frame" not in self._cfg():
            return None
        self._arm_planner()
        return self._planner.world_t_torso(self._env.get_observation().get("torso_joint_pos"))

    @staticmethod
    def _placed_in_view(seen: list[Detection]) -> str:
        """Where what is seen by a name lies, place having put it there: "in blue plate" (or "in A and in B")."""
        targets = list(dict.fromkeys(d.placed_in for d in seen if d.placed_in and d.put is not None))
        return " and ".join(f"in {t}" for t in targets)

    def _pick_open(self, name: str, seen: list[Detection]) -> Detection | None:
        """find's and search's one found among `seen`: of those that are not what place put down (Detection.put: the
        run's own record of what the robot let go of and where, _known_by_doing), as the training
        simulator's find offered only those (the student in the simulated room, shown the cube it had placed as
        the one found, with the other "seen earlier from another spot", it picked the placed one up again, in both runs,
        and once called done with one cube on the plate). None when every one lies so: find and search then say that
        only those are in view, with how many by that name the run has seen and placed (_seen_so_far_note).
        What lies in a target without the robot having put it there is found like anything else, and said to lie there
        (counting whatever lay in a target something was placed in as placed, in one run the purple
        cube, on the plate from the start, was "in view only in blue plate, where place put it", which place had not,
        and find looked around for another)."""
        return self._pick_detection(name, [d for d in seen if d.put is None])

    def _look_around(self, skill: str, name: str, face_front: bool = True, skip_first: bool = False
                     ) -> tuple[Detection | None, list[Detection], bool]:
        """find's and search's look for `name` (also approach's for an object it has not found yet): the detection to go
        by (the one remembered under that name, else the best) and all those seen in its view; and whether the head
        turned; which of several is wanted is the policy's choice (other_than, after reading the report). First
        in the current view; then, with the arm out where pick left it, from its working pose (the arm may hide what is
        behind it); then with the head turned LOOK_PANS_RAD from the front. The head faces the front again afterwards
        unless face_front is False and the object was seen with it turned (the positions are in the chassis frame,
        which the head does not move)."""
        self._looked_up = ""
        placed: list[Detection] = []  # what lies where place put something: said when nothing else is found

        def look() -> tuple[Detection | None, list[Detection]]:
            seen = self._detections(name)
            self._integrate()  # what this view shows, into the scene map: what stands near (_table_under_the_view)
            placed.extend(d for d in seen if d.put is not None)
            det, seen, _ = self._look_again(name, self._pick_open(name, seen), seen, self._pick_open)
            return det, seen

        best = (None, []) if skip_first else look()  # skip_first: the current view was just looked at
        if best[0] is not None:
            return (*best, False)
        # not while holding something: on its way back the banana swept the red cube
        if self._held is None and not self._at_home() and self._go_home():
            best = look()
            if best[0] is not None:
                return (*best, False)
        if not self._can_turn_head():
            return (*(best if best[0] is not None or not placed else (None, placed)), False)
        found = False
        try:
            for offset in LOOK_PANS_RAD:
                self._turn_head(self._front_pan() + offset)
                view = look()
                if view[0] is not None:
                    best, found = view, True
                    break
            tilt = None if found else self._other_tilt()
            if tilt is not None:  # for find's and search's report
                head = self._head_now()
                self._looked_up = "lowered" if head is not None and tilt > float(head[1]) else "raised"
            if tilt is not None:
                # then at the other height, from the side the head is at to the other; _face_front tilts it back
                if self._tilt_back is None:
                    self._tilt_back = self._tilt_to_return(self._head_now())
                for offset in (LOOK_PANS_RAD[-1], 0.0, LOOK_PANS_RAD[0]):
                    self._set_head(float(np.clip(self._front_pan() + offset, -LOOK_MAX_PAN_RAD, LOOK_MAX_PAN_RAD)),
                                   tilt)
                    view = look()
                    if view[0] is not None:
                        best, found = view, True
                        break
        except Exception as exc:
            if _out_of_time(exc):  # the trial's time limit: no more commands
                raise
            self._face_front_after()  # whatever stopped the look, the head does not stay turned
            if isinstance(exc, SkillFailure) or not isinstance(exc, (RuntimeError, ValueError, TimeoutError)):
                raise  # the detector or the camera (SkillFailure), or a fault of this code
            raise SkillFailure(f"{skill}: the head could not turn to look around: {exc}") from None
        if face_front or not found:
            try:
                self._face_front()
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if _out_of_time(exc):
                    raise
                raise SkillFailure(f"{skill}: the head could not turn back to the front: {exc}") from None
        if best[0] is None and placed:
            best = (None, placed)
        return (*best, True)

    # ------------------------------------------------------------------ the arm out of its working pose
    def _arm_hides(self, det: Detection) -> bool:
        """Whether the arm, out of its working pose, may hide part of `det` from the head camera: some of the
        detection's pixels within HIDE_MARGIN_PX of the outline of the forearm, the wrist, the gripper and what it holds
        (balls of ARM_RADIUS_M along them, from the arm model), in the current view. False at the working pose or when
        it cannot be told."""
        cfg = self._cfg()
        if self._at_home() or det.pixels is None or "ee_frame" not in cfg:
            return False
        obs = self._env.get_observation()
        joints, view = obs.get("robot_joint_pos"), obs.get("robot0_robotview")
        if joints is None or view is None:
            return False
        self._arm_planner()
        frames = self._planner.kin.frames(np.asarray(joints[:7], dtype=float),
                                          self._planner.world_t_torso(obs.get("torso_joint_pos")))
        knots = [frames[i][:3, 3] for i in ARM_OUTLINE_FRAMES]
        along = [a + (b - a) * s for a, b in zip(knots[:-1], knots[1:], strict=False)
                 for s in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(b - a) / 0.02) + 1))]
        ee = frames[-1]
        local = np.asarray(cfg["ee_frame"]["gripper_points_in_ee"], dtype=float)
        if self._held is not None:  # the held object, from the grasp point down to its bottom
            bottom = Rotation.from_matrix(ee[:3, :3]).inv().apply([0.0, 0.0, -self._held[1]])
            local = np.vstack([local, self._grasp_point, self._grasp_point + bottom])
        pts = np.vstack([np.asarray(along), ee[:3, 3] + local @ ee[:3, :3].T])
        world_t_camera, k = np.asarray(view["pose_mat"]), np.asarray(view["intrinsics"])
        cam = (pts - world_t_camera[:3, 3]) @ world_t_camera[:3, :3]
        cam = cam[cam[:, 2] > 0.05]
        if not len(cam):
            return False
        u, v = k[0, 0] * cam[:, 0] / cam[:, 2] + k[0, 2], k[1, 1] * cam[:, 1] / cam[:, 2] + k[1, 2]
        reach = k[0, 0] * ARM_RADIUS_M / cam[:, 2] + HIDE_MARGIN_PX
        rows, cols = det.pixels[:, 0].astype(float), det.pixels[:, 1].astype(float)
        return bool((np.hypot(cols[:, None] - u[None, :], rows[:, None] - v[None, :]) < reach[None, :]).any())

    def _target_in_view(self, name: str) -> Detection | None:
        """place's target as seen now (objects placed in it included). With the arm out where pick left it, and the
        target unseen or perhaps partly behind the arm, the arm goes back to its working pose and it is looked for
        again; not while it holds something: then what is seen of the target, or where it was last seen."""
        target = self._pick_detection(name, self._detections(name))
        if self._held is not None:
            if target is not None:  # what the run remembers of the target, to where the view has it now: only of what
                self._settle_on_view(name, target)  # something is about to be let go on (a cube 1.2 m off, a few
                # hundred pixels, fits its own outline anywhere within 3 cm: run after run "lies 3.1 cm from ...")
            target = self._seen_or_remembered(name, target)[0]
            return target if target is not None else self._remembered(name)
        if (target is None or self._arm_hides(target)) and not self._at_home() and self._go_home():
            target = self._pick_detection(name, self._detections(name))
        return target

    # ------------------------------------------------------------------ spatial memory
    def _keep_view(self, view: dict) -> None:
        """Spatial memory: the head views the tools looked
        at with the arm at its working pose (out of the way), each with where the camera was in the episode frame, the
        newest per viewpoint, all of the run's (of those before the newest, the image, its depth and the camera's
        intrinsics alone: not what was worked out on them). find and search look for an object in them too, so what the
        robot saw from elsewhere is not forgotten (in one run, from the plate's stance both cubes were in view, but
        find("cube") came later, from where only the one right of the plate was, and the policy took that one)."""
        if "pose_mat" not in view or "images" not in view or (self._kept_views and self._kept_views[-1]["view"] is view):
            return
        if not self._at_home():
            return
        c, s = np.cos(self._pose[2]), np.sin(self._pose[2])
        base = np.array([[c, -s, 0.0, self._pose[0]], [s, c, 0.0, self._pose[1]], [0.0, 0.0, 1.0, 0.0], [0, 0, 0, 1.0]])
        cam = base @ np.asarray(view["pose_mat"], dtype=float)
        self._view_seq += 1
        hand = None if self._held is None else self._hand()
        entry = {"view": view, "cam": cam, "base": self._pose.copy(), "seq": self._view_seq, "dets": {},
                 "held": None if hand is None else (self._held[0], self._to_world(hand))}
        for i, kept in enumerate(self._kept_views):
            turn = float(np.arccos(np.clip(kept["cam"][:3, 2] @ cam[:3, 2], -1.0, 1.0)))  # between the optical axes
            if np.linalg.norm(kept["cam"][:3, 3] - cam[:3, 3]) < VIEW_SAME_M and turn < VIEW_SAME_RAD:
                del self._kept_views[i]
                break
        for kept in self._kept_views:
            if kept["view"].keys() - {"images", "intrinsics"}:
                kept["view"] = {"images": {"rgb": kept["view"]["images"]["rgb"], "depth": kept["view"]["images"]["depth"]},
                                "intrinsics": kept["view"]["intrinsics"]}
        self._kept_views.append(entry)

    def _seen_in_kept(self, entry: dict, name: str) -> list[tuple[np.ndarray, np.ndarray, float, str | None]]:
        """`name` in a kept view (SAM3, once per view and name): (position, points, score, doubt), episode frame; doubt:
        what the VLM calls it when it does not take it for `name` (kept all the same when the view shows it whole, as
        in the view now: _detections), else None."""
        if name not in entry["dets"]:
            view, cam = entry["view"], entry["cam"]
            depth, k = view["images"]["depth"][:, :, 0], np.asarray(view["intrinsics"])
            valid = np.isfinite(depth) & (depth > 0)
            try:
                results = self.sam3_seg_fn(view["images"]["rgb"], text_prompt=name)
            except RuntimeError:
                return []  # the detector is down: nothing recalled this time, asked again next time
            found = []
            for result in results:
                if result["score"] < SAM3_MIN_SCORE:
                    continue
                mask = np.asarray(result["mask"]).astype(bool)
                v, u = np.nonzero(mask & valid)
                # measured, as the view now counts it (_detections: not MIN_POINTS depth points, which a cube
                # 2 m off does not have in the simulated world's quarter-size image)
                if len(v) < max(MEDIAN_MIN_POINTS, int(mask.sum()) / 2):
                    continue
                z = depth[v, u]
                pts = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=1) @ cam[:3, :3].T \
                    + cam[:3, 3]
                middle = np.median(pts, axis=0)
                # what the hand held then is no object seen there (the student in the simulated room: the cube in the hand
                # at the working pose came back as a third one, a metre up, and the second was never looked for)
                held = entry.get("held")
                if held is not None and held[0] == name and np.linalg.norm(middle - held[1]) < HAND_RADIUS_M:
                    continue
                m = IN_VIEW_MARGIN_PX  # at the image's edge: a part of it, which the VLM's no leaves out (_a_part)
                part = bool(mask[:m].any() or mask[-m:].any() or mask[:, :m].any() or mask[:, -m:].any())
                doubt = None
                if not self._may_be(name, middle, float(_extent(pts)[0]), False, view["images"]["rgb"], mask, part=part):
                    if self._doubt is None or part:
                        continue
                    doubt = self._doubt
                found.append((middle, pts, float(result["score"]), doubt))
                # All of it in this view, as the view now counts it for a target's outline (_remember): none of its
                # points where the image or its depth ends, nothing standing in front of it (_cut_off; the arm was at
                # its working pose in every kept view). Kept with how far off the base stood then (_outline_from_kept)
                if not part and len(v) >= MIN_POINTS:
                    if "edge_px" not in entry:  # once per kept view; heights in the episode frame are the chassis' own
                        entry["edge_px"] = view_edge_distance(valid)
                        entry["height"] = np.where(valid, height_image(np.where(valid, depth, 0.0), k, cam), np.nan)
                    if not (entry["edge_px"][v, u] <= VIEW_EDGE_PX).any() and \
                            not self._cut_off(mask, depth, valid, entry["height"], v, u, pts).any():
                        entry.setdefault("whole", {}).setdefault(name, []).append(
                            (middle, pts, float(np.linalg.norm(middle[:2] - entry["base"][:2]))))
            entry["dets"][name] = found
        return entry["dets"][name]

    def _outline_from_kept(self, name: str, det: Detection) -> bool:
        """The outline of `name`, seen now with a part of it behind the robot's own arm and never yet whole, from the
        views this run kept: the nearest of them that shows all of it where it is seen now (its middle then within its
        own size of the part in view). True when one does; the outline is then kept as a view of it whole is (_remember).
        The run's views are looked through newest first, SAM3 asked once per view and name as for what find and search
        recall (_seen_in_kept), of at most RECENT_VIEWS views not yet asked a time, until one shows it whole.

        In seven of nineteen runs the plate was first asked for with a cube in the hand ("blue plate has not been
        seen whole yet (the part in view 0.11 m across)") and the base went on to where it faces the plate, 60 to 80 s
        with the cube held out, twice with no way on from there (once the student then let go of the cube over
        the floor). Every one of those runs had looked at the table from the cube's stance, arm at its working pose, a
        view that shows the plate beside the cube: what the run has seen it knows."""
        from scipy.spatial import cKDTree

        here = self._to_world(det.position)
        part = self._to_world(det.points)[:, :2] if len(det.points) >= 3 else None
        # The part in view now, measured from where the base stands, has to lie on the outline kept: within how far the
        # base's and the arm's stops put two views of this run apart, and the depth's step. An outline from a view
        # across the room is wide with depth noise and off by it (in one run one from 4.5 m lay 0.22 m short
        # of the plate, and every place came down beside it); such a one is not taken, and the base goes on as before
        apart = self._measured.margin("base_pos_m", "camera_hand_m") + DEPTH_STEP_M
        best, asked = None, 0
        for entry in reversed(self._kept_views):
            new = name not in entry["dets"]
            if new and (asked >= RECENT_VIEWS or best is not None):
                continue
            asked += new
            self._seen_in_kept(entry, name)
            for middle, pts, far in entry.get("whole", {}).get(name, []):
                if float(np.linalg.norm(middle[:2] - here[:2])) > float(_extent(pts)[0]) or (best is not None and far >= best[0]):
                    continue
                if part is not None and float(np.percentile(cKDTree(pts[:, :2]).query(part)[0], 95)) > apart:
                    self._log_only(f"[seen] {name}: an earlier view shows all of it from {far:.2f} m, but the part in view "
                                   f"now does not lie on that outline (within {apart * 100:.1f} cm): not taken")
                    continue
                best = (far, pts)
        if best is None:
            return False
        self._outlines[name] = best
        self._log_only(f"[seen] {name}, a part of it behind the arm now: its outline from an earlier view of this run that "
                       f"shows all of it ({float(_extent(best[1])[0]):.2f} m across, seen from {best[0]:.2f} m)")
        return True

    @staticmethod
    def _in_image(view: dict, p: np.ndarray) -> bool:
        """Whether a chassis-frame point lies inside the view's image (IN_VIEW_MARGIN_PX in), in front of the camera."""
        k, cam = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"], dtype=float)
        c = (np.asarray(p, dtype=float)[:3] - cam[:3, 3]) @ cam[:3, :3]
        if c[2] < 0.2:
            return False
        h, w = view["images"]["depth"].shape[:2]
        u, v = k[0, 0] * c[0] / c[2] + k[0, 2], k[1, 1] * c[1] / c[2] + k[1, 2]
        m = IN_VIEW_MARGIN_PX
        return bool(m <= u < w - m and m <= v < h - m)

    def _seen_elsewhere(self, name: str, current: list[Detection], every: bool = False,
                        most: int | None = None) -> list[Detection]:
        """`name` as seen in the kept views but not in view now (chassis frame, what the VLM takes for it first, then
        newest view first, one per object): leaving out what the current view shows, what it should show and does not
        (inside its image: moved or hidden; looked at so from nearby, not kept in that view any more), what was seen
        there before an object by that name was picked up from there, and other_than's positions. The views looked
        through: the newest RECENT_VIEWS and any older one already looked through for `name` (SAM3 once per view and
        name); with `every`, all of the run's, those in which the run found something first (what a task names lies
        together more often than not), then the newest first, until one shows `name` as the VLM takes it too, leaving
        out what place put down (find and search do not offer that: _pick_open). `most`: SAM3 asked of no more views
        than that (those already looked through for `name` cost nothing and are not counted)."""
        try:
            now = self._view()
        except SkillFailure:
            return []
        here = [self._to_world(d.position)[:2] for d in current]
        reach = self._passed_radius(name)
        # the last two: for a direction, seen from there; what the VLM calls it when not `name`
        out: list[tuple[np.ndarray, np.ndarray, float, np.ndarray | None, str | None]] = []
        entries = list(reversed(self._kept_views))
        looked = [e for k, e in enumerate(entries) if k < RECENT_VIEWS or name in e["dets"]]
        if every:
            rest = [e for e in entries if not any(e is x for x in looked)]
            looked += sorted(rest, key=lambda e: not any(e["dets"].values()))  # stable: newest first within each
        asked = 0
        for entry in looked:
            if entry["view"] is now:
                continue
            if most is not None and name not in entry["dets"] and asked >= most:
                break
            asked += name not in entry["dets"]
            items = list(self._seen_in_kept(entry, name))
            # where the base stood for that view (its camera, for an entry kept without it)
            at = np.asarray(entry["base"] if "base" in entry else entry["cam"][:3, 3], dtype=float)[:2]
            gone = self._passed_among(name, [(x[0], x[1], float(np.linalg.norm(x[0][:2] - at))) for x in items], [])
            for nth, item in enumerate(items):
                pos, pts, score, doubt = item
                p = pos[:2]
                if any(np.linalg.norm(p - q) < SAME_INSTANCE_M for q in here) or \
                        any(np.linalg.norm(p - o[0][:2]) < SAME_INSTANCE_M for o in out):
                    continue
                if any(n == name and entry["seq"] <= seq and np.linalg.norm(p - q) < 2 * SAME_INSTANCE_M
                       for n, q, seq in self._moved_from):
                    continue
                if nth in gone:  # what other_than passes over (_passed_among)
                    continue
                base = self._to_base(pos)
                if self._in_image(now, base) and not self._own_arm_over(now, base):
                    if self._at_home() and self._base_distance(base) <= SIGHT_NEAR_M:
                        # looked at from nearby and not there: moved, or never what it seemed (as a sighting, below)
                        entry["dets"][name] = [x for x in entry["dets"][name] if x is not item]
                    continue
                if every and self._gone_from(name, p):
                    continue
                out.append((pos, pts, score, None, doubt))
            if every and any(o[4] is None for o in out):
                break
        if every and asked:
            self._log_only(f"[seen] {name} not in view from here: SAM3 asked of {asked} earlier view"
                           f"{'s' if asked > 1 else ''} of this run (of {len(self._kept_views)} kept), "
                           + (f"{name} in one of them" if out else "none shows it"))
        out.sort(key=lambda o: o[4] is not None)  # stable: what both readers take for it first
        # what the tools saw by that name and no kept view shows any more (the look around at each new spot pushes old views
        # out; the student in the simulated room, with a second cube seen from afar or from the first's stance: find only
        # said how many it had seen, and it went round the table until its calls ran out); seen near first
        sightings = self._sightings.get(name, [])
        named = self._passed_things(name)
        for seen in sorted(sightings, key=lambda e: not e.near):
            p = seen.pos[:2]
            if any(np.linalg.norm(p - q) < SAME_INSTANCE_M for q in here) or \
                    any(np.linalg.norm(p - o[0][:2]) < SAME_INSTANCE_M for o in out) or self._gone_from(name, p) or \
                    any(np.linalg.norm(p - q) < reach for q in self._other_than) or any(seen is t for t in named):
                continue
            base = self._to_base(seen.pos)
            if self._at_home() and ("intrinsics" not in now or (self._in_image(now, base) and not self._own_arm_over(now, base))):
                if self._base_distance(base) <= SIGHT_NEAR_M:  # looked at from nearby and not there: moved, or never what it seemed
                    sightings[:] = [e for e in sightings if e is not seen]
                continue  # with the arm out it may well be behind the arm
            # one seen with no depth on it stays a direction, from where it was seen (else approach takes it for a position)
            out.append((seen.pos, seen.pts, 0.0, seen.seen_from if seen.rough else None, None))
        return [Detection(self._to_base(pos), self._to_base(pts), np.zeros((2, 2), bool), score, rough=seen_from is not None,
                          seen_from=seen_from, doubt=doubt) for pos, pts, score, seen_from, doubt in out]

    def _own_arm_over(self, view: dict, p: np.ndarray) -> bool:
        """Whether the robot's own arm covers this chassis-frame point in this view: not looked at, whatever the head did.

        """
        own = self._self_mask(view)
        if own is None or "pose_mat" not in view or "intrinsics" not in view:
            return False
        k, cam = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"], dtype=float)
        c = (np.asarray(p, dtype=float)[:3] - cam[:3, 3]) @ cam[:3, :3]
        if c[2] <= 0.0:
            return False
        u, v = int(k[0, 0] * c[0] / c[2] + k[0, 2]), int(k[1, 1] * c[1] / c[2] + k[1, 2])
        return 0 <= v < own.shape[0] and 0 <= u < own.shape[1] and bool(own[v, u])

    def _taken_from(self, name: str, det: Detection) -> None:
        """pick took `name` from where `det` saw it: the kept views showing it there no longer count."""
        self._moved_from.append((name, self._to_world(det.position)[:2], self._view_seq))

    def _remembered(self, name: str) -> Detection | None:
        """`name` where it was last seen (chassis frame now, from the episode frame), or None; known only by its direction,
        still that (in one run, not in view with the arm out, the plate's direction came back from here as a place:
        place aimed 6.10 m off for it, _remember took it for measured, and the next approach planned a stance beside it)."""
        if name not in self._pos or len(self._points.get(name, ())) < MIN_POINTS:
            return None
        return Detection(self._to_base(self._pos[name]), self._to_base(self._points[name]), np.zeros((2, 2), bool), 0.0,
                         rough=name in self._rough, seen_from=self._rough.get(name), eye_z=self._rough_z.get(name))

    def _line_looks(self, name: str) -> list[np.ndarray]:
        """Where to point the camera for `name`, known only by its direction: points (episode frame) on the line it was
        seen along, the views on them together taking in every part of that line where it can be, as the camera stands
        now. It rests on something at or above the floor, so it is not over floor the scene map has seen bare, nor
        farther along than where the line meets the floor (or than its marker, FAR_POINT_M out). From afar that part
        of the line is a few degrees and one look takes it in; next to what the thing stands on it runs from steeply
        below the camera to the marker. In one run, after 3.84 m towards a cube seen from 5 m the base
        stood 0.8 m from it, the camera still on the marker beyond and below the floor, the table top under the
        image; "not seen that way any more", and find and search from there the same. The nearest part first."""
        return self._looks_along(np.asarray(self._rough[name], dtype=float)[:2], self._rough_z.get(name),
                                 np.asarray(self._pos[name], dtype=float))

    def _looks_along(self, seen_from: np.ndarray, eye_z: float | None, marker: np.ndarray) -> list[np.ndarray]:
        """_line_looks for any sighting with no depth on it: seen from `seen_from` (episode xy) with the camera `eye_z`
        high (as it is now when not known), its marker at `marker`."""
        marker = np.asarray(marker, dtype=float)
        try:
            view = self._view()
            k, cam = np.asarray(view["intrinsics"], dtype=float), np.asarray(view["pose_mat"], dtype=float)
            height = int(np.asarray(view["images"]["rgb"]).shape[0])
        except (SkillFailure, KeyError, TypeError, ValueError):
            return [marker]
        here = self._to_world(cam[:3, 3])
        start = np.array([*np.asarray(seen_from, dtype=float)[:2], float(cam[2, 3]) if eye_z is None else float(eye_z)])
        way = marker - start
        far = float(np.linalg.norm(way))
        if far < 1e-6:
            return [marker]
        way = way / far
        end = min(far, start[2] / -way[2]) if way[2] < -1e-6 else far  # where the line meets the floor
        along = np.append(np.arange(0.0, end, self._scene.cell / 2), end)
        points = start + along[:, None] * way
        can_be = ~self._scene.bare_floor(points[:, :2])
        can_be[-1] = True  # lying on the floor itself, or as far as the marker
        off = points - here
        can_be &= off[:, :2] @ way[:2] > 0.0  # ahead of the camera along the line
        if not can_be.any():
            return [marker]
        points, off = points[can_be], off[can_be]
        down = np.arctan2(-off[:, 2], np.hypot(off[:, 0], off[:, 1]))  # below the horizon, as the camera stands now
        half = float(np.arctan((height / 2 - IN_VIEW_MARGIN_PX) / k[1, 1]))  # what one view takes in, either side of its axis
        steepest, flattest = float(down.max()), float(down.min())
        if steepest - flattest <= 2 * half:
            axes = [(steepest + flattest) / 2]
        else:
            axes = list(np.arange(steepest - half, flattest - half, -2 * half))
        return [points[int(np.argmin(np.abs(down - axis)))] for axis in axes]

    def _settle_on_view(self, name: str, det: Detection) -> None:
        """What the run remembers of `name` moved to where the view shows it now: its outline (the whole of it, from an
        earlier view), where it was last seen, what place put on it and the extent things placed on it lie in. They
        are kept in the episode frame, and from another stance the base's moves and the head's pose between the two
        views shift that frame against what the camera measures now by centimetres. In one run the plate
        and the cube on it in plain view 0.6 m ahead, the arm near, holding the second cube; place went by where the
        run had them from the table's other side, 1.4 m and a turn of 107 deg ago, 5 cm from where they lay, and let
        the second cube go on the first with half the plate empty beside it. What is seen now says where it is; what
        was seen before, its shape where the arm may hide it, and what lies on it goes with it (_least_shift). Only
        a sighting of this view measured by depth; nothing when no outline of it is kept."""
        kept = self._outlines.get(name)
        if kept is None or det.rough or det.at_view_edge is None or len(det.points) < MIN_POINTS:
            return
        shift = _least_shift(kept[1], self._to_world(det.points))
        if not shift.any():
            return
        move = np.array([shift[0], shift[1], 0.0])
        self._outlines[name] = (kept[0], kept[1] + move)
        self._points[name] = self._outlines[name][1]
        self._pos[name] = np.median(self._points[name], axis=0)
        was = self._placements
        self._placements = [(held, target, np.asarray(q, dtype=float) + move if target == name else q)
                            for held, target, q in was]
        now_at = {id(old[2]): new[2] for old, new in zip(was, self._placements)}
        self._landed_shapes = [(now_at[id(at)], pts if now_at[id(at)] is at else pts + move)
                               for at, pts in self._landed_shapes if id(at) in now_at]
        for target, zone in self._placed:
            if target == name:
                zone.lo = zone.lo + shift
        self._log_only(f"[seen] {name} lies {100.0 * float(np.linalg.norm(shift)):.1f} cm from where the run had it "
                       f"(by {np.round(100.0 * shift, 1).tolist()} cm, episode frame): its outline and what was put on "
                       "it taken to lie where the view has it now")

    def _seen_or_remembered(self, name: str, det: Detection | None) -> tuple[Detection | None, bool]:
        """With the arm out of its working pose (holding something, or where pick left it), what the head camera shows
        of `name` may be the arm itself, or `name` may be behind it (on the robot SAM3 took the white arm
        for "plate", 0.42 m across and 0.44 m tall; holding the cube, find and search never saw the plate behind the
        arm, and the run got stuck): then `name` where it was last seen, if remembered; only its direction
        remembered, what the camera measures now, as that is no place to go by instead. Returns the detection to go by and
        whether it is the remembered one."""
        if self._at_home() or (det is not None and not self._arm_hides(det)):
            return det, False
        kept = self._remembered(name)
        return (det, False) if kept is None or (kept.rough and det is not None and not det.rough) else (kept, True)

    def _release_within_reach(self, name: str) -> Detection | None:
        """approach while something is held: `name` as seen now, if place can let go over it from where the base stands
        (a release PLACE_CHECK_HEIGHT_M above its middle, planned from where the arm is), else None. The plan is kept for
        a place asking for that release; not again where place found no way for the arm from this same spot."""
        if self._no_release_here == (name, tuple(np.round(self._pose, 3))):
            return None
        target = self._target_in_view(name)
        if target is not None and target.rough:  # a look may measure it, and then the base need not move at all
            target = self._look_again(name, target, [target], self._pick_detection)[0]
        if target is None or target.rough:  # known only by its direction: nowhere to let go yet
            return None
        if (target.behind_arm or name in self._part_seen) and name not in self._outlines \
                and not self._outline_from_kept(name, target):
            # A part of it behind the robot's own arm, and never yet seen whole (_remember keeps its outline from a view that
            # shows all of it): what is in view of it now is not the target to lay out on. In the simulated room, 150 starts and
            # layouts: the plate first looked at with a cube in the hand showed 4-18 cm of its 25,
            # approach stayed, place took that part for the plate, and of 84 second cubes 82 came down on the first; seen whole,
            # 33 of 33 beside it. Two runs on the robot saw 9 and 11 cm of the plate so, and went on to its stance
            # only because no release was planned from where they stood. So on to its stance. Seen whole, or with nothing known
            # to hide it, the base stays as before
            self._log_only(f"[approach] {name} has not been seen whole yet (the part in view "
                           f"{float(_extent(target.points)[0]) if len(target.points) >= 3 else 0.0:.2f} m across): on to "
                           f"where the base faces it, not letting go over the part in view from here")
            return None
        target = self._fuller(name, target)
        _, offset, grasp_quat = self._held
        middle, centre = self._release_point(target, PLACE_CHECK_HEIGHT_M, None, 0.0, 0.0, offset)
        # where place would let go, only those the reach map says the arm gets to from here (with its margin, else by
        # its cells alone, which the plan decides: in one run the plate 0.72 m off was out of reach only by the margin):
        # else the base moves on, without planning the arm for each (in one run four such plans, about 6 s each, before
        # driving anyway); at the height place lets go at, so that it takes this plan
        low = min(PLACE_CHECK_HEIGHT_M, RELEASE_HEIGHT_M)
        footprints = self._footprints(grasp_quat)
        spots = self._release_spots(target, middle[:2], footprints, name, z=float(middle[2]), reached_only=True)
        lying = self._lying_over(target, name)
        no_way = []  # the release points planned for from here with no way found: place does not plan for them again
        for spot, _, skip in spots:
            here = self._top_under(target, spot, footprints[0.0], lying)
            release, _ = self._release_point(target, low, here, float(spot[0] - centre[0]), float(centre[1] - spot[1]),
                                             offset)
            plan = self._plan_release(release, grasp_quat, offset, skip=skip, floor=self._place_floor(here))
            if plan is not None:
                self._release_plan = (name, release, plan, self._arm_state(), self._pose.copy(), self._held,
                                      self._camera_offset().copy(), tuple(no_way))
                return target
            no_way.append(release)
        # in the log: why approach did not stay (it did not, and nothing told why)
        self._log_only(f"[approach] no release over {name} planned from here: {len(spots)} spot(s) the reach map has the "
                       f"arm getting to, {self._base_distance(middle):.2f} m from the base (its middle)")
        return None

    def _kept_release(self, name: str) -> tuple[np.ndarray, tuple, tuple] | None:
        """What approach planned for letting go over `name` from here: (the release point it has a plan for, the plan,
        the release points it found no way to), when neither the arm, the torso, the base, what the hand holds nor the
        camera–arm offset the plans were made with (_plan_release) changed since; None otherwise. It is used once."""
        kept, self._release_plan = self._release_plan, None
        if kept is None or kept[0] != name or np.any(kept[4] != self._pose) or kept[5] is not self._held \
                or np.linalg.norm(kept[6] - self._camera_offset()) > 0.002:
            return None
        (q, t), (q0, t0) = self._arm_state(), kept[3]
        if q is None or q0 is None or np.abs(q - q0).max() > 0.01 or (t is None) != (t0 is None) or \
                (t is not None and np.abs(t - t0).max() > 0.01):
            return None
        return kept[1], kept[2], kept[7]

    @staticmethod
    def _base_distance(pos: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(pos)[:2]))  # chassis frame: its origin is the base, on the floor

    def _size_note(self, name: str) -> str:
        return "" if name in self._rough else self._points_size(self._points.get(name))

    @staticmethod
    def _points_size(points: np.ndarray | None) -> str:
        """", the part in view about X m across and Y m tall" for an object's points, "" with fewer than 10 (also for the
        others find lists: in a simulated trial a "cube" 0.25 m across was counted as a third cube)."""
        if points is None or len(points) < 10:
            return ""
        across, tall = _extent(points)
        return f", the part in view about {across:.2f} m across and {tall:.2f} m tall"

    def _passed_radius(self, name: str) -> float:
        points = self._points.get(name)
        if points is None or len(points) < 10 or name in self._rough:  # (a direction's points tell no size)
            return SMALL_PASS_M
        return LARGE_PASS_M if _extent(points)[0] > LARGE_OBJECT_M else SMALL_PASS_M

    @contextlib.contextmanager
    def _passing_over(self, name: str, other_than: list | None):
        points = [] if other_than is None else np.atleast_2d(np.asarray(other_than, dtype=float))
        if len(points) and points.shape[1] not in (2, 3):
            raise SkillFailure(f"other_than takes positions [x, y] (or a list of them), not {other_than!r}")
        self._other_than = [p[:2] for p in points]
        if name in self._pos and self._passed_over(name, self._pos[name]):
            self._pos.pop(name)
            self._points.pop(name, None)
        try:
            yield
        finally:
            self._other_than = []

    def _passed_things(self, name: str) -> list[Sighting]:
        """The objects by `name` the run remembers that the current other_than names: those it has, or had before, at one
        of other_than's positions (within other_than's reach, as ever). A position stands for the object a report gave
        it for, not for the spot: three runs each first measured the yellow cube
        in the table's corner from 4 to 5 m off, the policy later named it by that position, and from the table it
        was measured 0.16 to 0.22 m from there, outside the reach around the position, and handed back as another
        yellow cube (one run went on with it for 25 calls)."""
        if not self._other_than:
            return []
        reach = self._passed_radius(name)
        return [e for e in self._sightings.get(name, [])
                if any(np.linalg.norm(at - q) < reach for q in self._other_than for at in (e.pos[:2], *e.was_at))]

    def _passed_over(self, name: str, pos: np.ndarray) -> bool:
        """Whether a place the run holds under `name` (episode frame; how it was measured not kept) is one the current
        other_than passes over: it lies at one of other_than's positions (within reach), or it is where the run has, or
        had, an object other_than names (_passed_things); with no remembered object there, one named that lies within
        its own error of it."""
        if not self._other_than:
            return False
        xy = np.asarray(pos, dtype=float)[:2]
        reach = self._passed_radius(name)
        if any(np.linalg.norm(xy - q) < reach for q in self._other_than):
            return True
        things = self._passed_things(name)
        there = [e for e in self._sightings.get(name, [])
                 if any(np.linalg.norm(xy - at) < SAME_INSTANCE_M for at in (e.pos[:2], *e.was_at))]
        if there:
            return any(e is t for e in there for t in things)
        return any(np.linalg.norm(xy - t.pos[:2]) <= t.radius for t in things)

    def _passed_among(self, name: str, seen: list[tuple[np.ndarray, np.ndarray, float]], taken: list[Sighting]) -> set[int]:
        """Which of the things one view shows by `name` the current other_than passes over (their indices in `seen`:
        each its position and points, episode frame, and how far it was measured from): those at one of other_than's
        positions (within reach, as ever), and those that are the objects other_than names (_passed_things), told as
        the run's own record tells one object from another (_same_as: a thing seen near at that place before one seen
        from afar). An object is in one place: of several things in the view that may be it, the nearest to where the
        run has it is it, the others are other things; `taken` holds the named objects found in this view so far."""
        if not self._other_than:
            return set()
        reach = self._passed_radius(name)
        out = {j for j, (pos, _, _) in enumerate(seen) if any(np.linalg.norm(pos[:2] - q) < reach for q in self._other_than)}
        things = self._passed_things(name)
        if not things:
            return out
        mine = self._sightings.get(name, [])
        whose: dict[int, Sighting] = {}  # each thing in view: the remembered object it is, when it is one
        for j, (pos, pts, distance) in enumerate(seen):
            same, _ = self._same_as(mine, pos, pts, distance, False)
            same = [i for i in same if mine[i].near] or same
            if same:
                whose[j] = mine[min(same, key=lambda i: float(np.linalg.norm(mine[i].pos[:2] - pos[:2])))]
        for t in things:
            if any(t is x for x in taken):
                continue
            its = [j for j, e in whose.items() if e is t]
            if its:
                out.add(min(its, key=lambda j: float(np.linalg.norm(seen[j][0][:2] - t.pos[:2]))))
                taken.append(t)
        return out

    def _passed_in_direction(self, name: str, position: np.ndarray, points: np.ndarray, cam: np.ndarray) -> bool:
        """Whether a detection with no depth on it (chassis frame, out along the camera's lines; the camera at `cam`)
        lies in the direction of an object other_than names that the run has measured: as far as a direction tells it
        is that object seen again (_confirmed takes such a sighting for what was measured that way), and it is passed
        over with it instead of being handed back as another one, its distance not measured."""
        return any(self._in_direction(position, points, cam, self._to_base(e.pos)) is not None
                   for e in self._passed_things(name) if not e.rough)

    def _detections(self, name: str) -> list[Detection]:
        """Every SAM3 detection of `name` in the current head image with enough depth, best score first, in the chassis
        frame, each saying whether it lies in a target an object was placed in (placed_in); leaving out only what
        other_than passes over (the policy's own choice: _passed_among; with no depth on it, _passed_in_direction) and,
        for the object the gripper holds, at the gripper
        (for every name, it hid the plate under the hand). Objects in a target are no longer left
        out."""
        # The view SAM3 was last asked of for `name`, and its answer, stand while the robot has been sent nothing since
        # (its base, head and arm are where they were, and so is what it sees) and that view showed, measured, something
        # both SAM3 and the VLM take for `name`: asked again of the next frame it says the same, 0.94 s later each
        # time (measured). In one run, with a cube just lifted the plate was asked for three times running
        # (find, approach, place) and the arm stood 15 s before it set off. What was not sure in that view is asked
        # of the newest frame as before; what the policy passes over (other_than), where things were placed and what
        # the hand holds are worked out anew each time, on the same answer.
        seq = getattr(self._env, "command_seq", None)
        asked = self._asked.get(name)
        again = asked is None or seq is None or asked[0] != seq
        view = self._view() if again else asked[1]
        if again:
            self._keep_view(view)
        rgb, depth = view["images"]["rgb"], view["images"]["depth"][:, :, 0]
        k, world_t_camera = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"])
        if again:
            self._note_reach(view)
        hand = self._hand() if self._held is not None and self._held[0] == name else None
        passed = bool(self._other_than)
        if again:
            try:
                results = self.sam3_seg_fn(rgb, text_prompt=name)
            except RuntimeError as exc:  # not "not seen": the detector is down or out of reach
                raise SkillFailure(f"the object detector cannot be reached: {exc}") from None
        else:
            results = asked[2]
        measured = np.isfinite(depth) & (depth > 0)  # where the depth camera gives a depth
        valid = measured.copy()
        own = self._self_mask(view)
        if own is not None and own.shape == valid.shape:
            valid &= ~own  # the robot's own arms, grippers and what they hold are not part of what is seen
        if "view_edge_px" not in view:  # once per frame
            view["view_edge_px"] = view_edge_distance(valid)
            view["height"] = np.where(valid, height_image(np.where(valid, depth, 0.0), k, world_t_camera), np.nan)
            # with the robot's own arm and what it holds: what stands in front of a thing and cuts the view of it off
            # (_cut_off). Without them a plate two thirds behind the arm that held a cube counted as seen whole, its
            # 8 cm in view kept as its outline (the simulated room)
            view["height_all"] = np.where(measured, height_image(np.where(measured, depth, 0.0), k, world_t_camera), np.nan)
        found = []

        def collect(results: list[dict]) -> None:
            for result in results:
                if result["score"] < SAM3_MIN_SCORE:
                    continue
                mask = np.asarray(result["mask"]).astype(bool)
                v, u = np.nonzero(mask & valid)
                if len(v) < MEDIAN_MIN_POINTS:  # where the arms are in the image: of its depth points, those off them in 3D
                    v, u = np.nonzero(mask & measured)
                    off = self._off_arms(_lifted(u, v, depth[v, u], k, world_t_camera), view.get("own_points"))
                    if len(v) - off.sum() >= MEDIAN_MIN_POINTS > off.sum():
                        continue  # measured on the robot's own arm or gripper, not off it: the robot itself
                    v, u = v[off], u[off]
                visible = int((mask & ~own).sum()) if own is not None and own.shape == mask.shape else int(mask.sum())
                rough = len(v) < max(MEDIAN_MIN_POINTS, visible / 2)  # the depth camera does not measure most of it
                if rough:  # only its direction: FAR_POINT_M out along the camera's line through it
                    v, u = np.nonzero(mask)
                    z = np.full(len(v), FAR_POINT_M)
                else:
                    z = depth[v, u]
                at_view_edge = view["view_edge_px"][v, u] <= VIEW_EDGE_PX
                points = _lifted(u, v, z, k, world_t_camera)
                pos = np.median(points, axis=0)
                if passed and rough and self._passed_in_direction(name, pos, points, world_t_camera[:3, 3]):
                    continue
                # in another target something was placed in (the target itself is not "in" its own zone);
                # with no depth on it its position says nothing of that: by the camera's line through it (_placed_on_line)
                on_line = self._placement_on_line(name, mask, k, world_t_camera) if rough else None
                zone = (None if on_line is None else on_line[0]) if rough else \
                    self._placed_in(name, self._to_world(pos)[:2]) if self._placed else None
                put = (None if on_line is None else on_line[1]) if rough else \
                    self._known_by_doing(name, self._to_world(pos), zone)
                if hand is not None and np.linalg.norm(pos - hand) < HAND_RADIUS_M:
                    continue
                cut = None if rough else self._cut_off(mask, depth, measured, view["height"], v, u, points)
                # The robot's own arm, or what it holds, in front of a part of it: asked of every pixel SAM3 gave it, as the
                # points kept above stay clear of the arm's outline by a margin and so never lie next to it. Without this
                # a plate two thirds behind the arm that held a cube counted as seen whole, and the 8 cm in view were kept
                # as its outline (the simulated room)
                behind = False
                if not rough and own is not None and own.shape == mask.shape and (mask & own).any():
                    vm, um = np.nonzero(mask & measured & own)  # its pixels next to the arm: not next to what lies on it
                    behind = bool(len(vm)) and bool(self._cut_off(mask, depth, measured, view["height_all"], vm, um, points).any())
                found.append(Detection(pos, points, mask, float(result["score"]), at_view_edge, np.stack([v, u], axis=1),
                                       view["height"], zone, rough=rough, cut=cut,
                                       floor_m=self._floor_along(points, world_t_camera) if rough else None,
                                       seen_from=self._to_world(world_t_camera[:3, 3])[:2] if rough else None,
                                       eye_z=float(world_t_camera[2, 3]) if rough else None, behind_arm=behind, put=put))

        def as_seen() -> None:
            """What the VLM calls each (name_check): what it takes for `name` is kept. So is what it does not, when the
            depth camera measures it and the view shows it whole, with what it called it (Detection.doubt): SAM3 and the
            VLM are two readers of one view, neither knows better, and the tools do not settle it for the policy. Left
            out as before: a thing with no depth on it (seen from afar: left out when the VLM's answers agree on what
            else it is, something to look at from nearer when they do not), and a part of a thing (asked again when
            whole).
            The VLM's no does not leave a thing out for good. It is asked what the thing is, and then, in words alone,
            whether a thing so described is the one named: of 37 real task objects as it had described them, that left
            out 9 ("Purple foam block" no purple cube, "Green rectangular block on blue plate" no green cube; five other
            wordings of the second question 5 to 12). On the robot, of
            five runs with the cubes: the green cube let go on the plate a "sponge", the green cube 1.9 m ahead,
            529 pixels, a "Green rectangular block on table." (the search that had gone up to it went on to
            another table). The training simulator's find has no such check: it gives what the detector matched, and a
            look-alike is the policy's to pass over (other_than).
            (Leaving out a measured thing the VLM did not take for `name` once it had taken
            another thing for `name` in the run, unless the policy asked with other_than, failed: for a red foam cube on the
            counter, "Pink cube-shaped sponge", that find had given as a purple cube. The VLM's words
            for one and the same kind of thing change from look to look. In one run, two yellow foam
            cubes, one out of reach: the policy asked for another with other_than, was given the one on the
            counter and went up to it; pick, asking without other_than, was told "not in view", the VLM calling it
            "Yellow cube-shaped sponge" that time, and the policy went looking for a third. What is measured is
            found, with what the VLM calls it, whoever asks; passing a look-alike over is the policy's.)"""
            kept = []
            for d in found:
                if self._may_be(name, self._to_world(d.position),
                                0.0 if d.rough or len(d.points) < 10 else float(_extent(d.points)[0]), d.rough, rgb, d.mask,
                                d.score, self._to_world(world_t_camera[:3, 3]), part=self._a_part(d), put=d.put):
                    d.doubt = None
                    kept.append(d)
                elif self._doubt is not None and not d.rough and not self._a_part(d):
                    d.doubt = self._doubt
                    kept.append(d)
            found[:] = kept

        taken: list[Sighting] = []  # the objects other_than names that this view has shown so far

        def pass_over() -> None:
            """What other_than passes over of the measured things in view (_passed_among), before the VLM is asked."""
            if not passed:
                return
            measured_ones = [j for j, d in enumerate(found) if not d.rough]
            gone = self._passed_among(name, [(self._to_world(found[j].position), self._to_world(found[j].points),
                                              self._base_distance(found[j].position)) for j in measured_ones], taken)
            drop = {measured_ones[i] for i in gone}
            found[:] = [d for j, d in enumerate(found) if j not in drop]

        collect(results)
        pass_over()
        as_seen()
        if not any(d.doubt is None for d in found):  # nothing sure by the name: the best low results, each as SAM3 judges it on a closer look
            low = sorted((r for r in results if float(r["score"]) < SAM3_MIN_SCORE
                          and self._seen_small(np.asarray(r["mask"]).astype(bool))), key=lambda r: -float(r["score"]))
            collect([{**r, "score": self._closer_look(rgb, np.asarray(r["mask"]).astype(bool), name)}
                     for r in low[:CLOSER_LOOKS]])
            pass_over()
            as_seen()
        found.sort(key=lambda d: (d.doubt is not None, -d.score))  # what both readers take for it first
        if seq is not None and any(d.doubt is None and not d.rough for d in found):
            self._asked[name] = (seq, view, results)
        else:
            self._asked.pop(name, None)
        if not self._other_than and self._kept_views and self._kept_views[-1]["view"] is view:
            # what this view shows by `name`, measured, kept with the view (spatial memory): a later look through the
            # run's views does not ask SAM3 of it again (_seen_in_kept), and looks first through those that showed
            # something (_seen_elsewhere). Not with other_than: what it passes over is in the view all the same.
            self._kept_views[-1]["dets"][name] = [(self._to_world(d.position), self._to_world(d.points), float(d.score), d.doubt)
                                                  for d in found if not d.rough]
        return found

    @staticmethod
    def _floor_along(points: np.ndarray, world_t_camera: np.ndarray) -> float:
        """How far from the camera its lines through these points meet the floor (chassis z 0: the base stands on it), the
        median over them, as most of a thing's pixels decide whether it counts as measured; inf for a line that does not
        point below the horizon. What rests on something at or above the floor lies no farther along them."""
        cam = np.asarray(world_t_camera, dtype=float)[:3, 3]
        lines = np.asarray(points, dtype=float) - cam
        down = -lines[:, 2] / np.maximum(np.linalg.norm(lines, axis=1), 1e-9)  # the sine of its angle below the horizon
        with np.errstate(divide="ignore"):
            return float(np.median(np.where(down > 0.0, float(cam[2]) / down, np.inf)))

    def _known_by_doing(self, name: str, where: np.ndarray, zone: str | None) -> np.ndarray | None:
        """Where the run has the object by `name` that a thing seen at `where` (episode frame, measured) is, by what the
        robot did; None when it did nothing that tells. Two things tell: this place has just let go of `name` and the
        thing lies within LANDED_SEARCH_M of the release point, where its landing is looked for (then it is where it is
        seen); or it lies in the target `zone` and place put one by that name there (then it is that one, the nearest).
        The gripper held it, taken for `name` when it was picked up, and let it go there. What it is, and that it lies
        there, the run knows from then on: a later look confirms that or shows otherwise, and is not asked to find it out
        again (_may_be asks the VLM only about what the run does not know; _placed_when_done reports it where place
        measured it when a look has no depth on it).
        Two trial runs, both cubes on the plate after six minutes and neither run ended. In the first the green
        foam cube let go on the plate was "Green cube-shaped sponge on plate." to the VLM (5712 pixels) and left out, for
        what lay there from then on; place did not see its landing, and find, asked by the policy for a last check, did
        not see it. Next, it lay in view with no depth on most of it, and find did not offer it. Both times the policy
        searched on and the search set off for another table top."""
        xy = np.asarray(where, dtype=float)[:2]
        if self._let_go is not None and self._let_go[0] == name and np.linalg.norm(xy - self._let_go[1]) < LANDED_SEARCH_M:
            return np.asarray(where, dtype=float)
        there = [np.asarray(q, dtype=float) for o, t, q in self._placements if o == name and t == zone] if zone else []
        return min(there, key=lambda q: float(np.linalg.norm(q[:2] - xy))) if there else None

    def _may_be(self, name: str, where: np.ndarray, across: float, rough: bool, rgb: np.ndarray | None,
                mask: np.ndarray, score: float = 0.0, eye: np.ndarray | None = None, part: bool = False,
                put: np.ndarray | None = None) -> bool:
        """Whether a detection of `name` (episode-frame `where`, about `across` large; with no depth on it, a point
        FAR_POINT_M out its way) may be that as the VLM sees it (name_check.py): asked once for each object, by where it
        is, within its own size or as far as this run's base and camera errors (for one seen only by its direction, its
        head error FAR_POINT_M out) put it apart, and again when it shows VERDICT_VIEW_GAIN times the pixels it was asked
        on. True when there is no VLM to ask (the simulated world, the tests) or it cannot be asked: SAM3 alone, as before.
        One with no depth on it that the VLM cannot tell from this view (name_check.UNTOLD) is not that, and is kept in
        _untold, with SAM3's `score` for it and where the camera stood (`eye`, episode xyz), as something by that name
        to look at from nearer (search).
        Of a `part` of a thing (its mask at the image's edge, or something standing in front of it, the robot's own arm
        included) the VLM's no is not kept: it is left out of this view, and the next view of it is asked again, however
        many pixels it shows. In one run the purple cube came into the image's bottom edge, 1065 of its
        some 1500 pixels, "Purple rectangular eraser", and it stayed left out for what lay within its size of there:
        a kept answer is asked again only of a view with VERDICT_VIEW_GAIN times the pixels, which the whole cube from
        there does not have."""
        check = getattr(self, "name_check_fn", None)
        self._doubt = None
        if check is None or rgb is None or not np.asarray(mask).any():
            return True
        if put is not None:  # the run knows which object this is by what the robot did (_known_by_doing): not asked
            if not any(n == name and verdict is True and looked_at == float("inf") and np.linalg.norm(p[:2] - put[:2]) < 1e-6
                       for n, p, _, verdict, looked_at, _, _ in self._named):
                # kept where it is, for good: were it to lie beside the target after all, it is still what was let go
                self._named.append((name, np.asarray(put, dtype=float), across / 2, True, float("inf"), "", 0))
                self._log_only(f"[seen] SAM3's {name} at {np.round(np.asarray(where, dtype=float)[:2], 2).tolist()} is the one "
                               f"place let go of: known by that, not asked what it looks like")
            return True
        near = max(across / 2, self._measured.bound("base_pos_m") + self._measured.bound("camera_hand_m"))
        if rough:
            near = max(near, FAR_POINT_M * self._measured.bound("head_rad"))
        v, u = np.nonzero(np.asarray(mask).astype(bool))
        pixels, again = int(len(v)), None
        for k, (n, p, r, verdict, looked_at, said_then, frame) in enumerate(self._named):
            apart = float(np.linalg.norm(p[:2] - np.asarray(where, dtype=float)[:2]))
            if frame == id(rgb) and apart > 1e-3:  # not this same mask again (worked out along another path: its place to the mm)
                # Asked in this very image of another mask: another thing, however near. How far two sightings of one
                # thing may lie apart (near) is between views; within one image the masks tell them apart. (Two far
                # things 2.9 degrees apart, the cubes and the plate from the start, shared one answer.)
                continue
            if n == name and apart <= max(r, near):
                if pixels < VERDICT_VIEW_GAIN * looked_at:
                    if verdict == UNTOLD:  # not asked again from the same view: still something to look at from nearer
                        self._untold.setdefault(name, []).append((np.asarray(where, dtype=float), float(score), pixels, eye))
                        return False
                    if verdict is False and not rough:
                        self._doubt = said_then
                    return verdict
                again = k  # seen much better than when it was asked: what it says now holds, not what it said then
                break
        box = (int(u.min()), int(v.min()), int(u.max()), int(v.max()))
        around = self._around(np.asarray(mask).astype(bool), np.asarray(rgb).shape)
        # what has no depth on it is asked so that the answer may be "the view does not tell" (a check that takes it)
        verdict, seen = check(rgb, box, name, around, far=True) if rough and getattr(check, "tells_far", False) else \
            check(rgb, box, name, around)
        at = np.round(np.asarray(where, dtype=float)[:2], 2).tolist()
        if verdict is None:
            self._log_only(f"[seen] could not ask what SAM3's {name} at {at} is ({seen}): taken as SAM3 says")
            return True
        if verdict is False and part:
            self._log_only(f"[seen] SAM3's {name} at {at} looks like \"{seen}\": left out of this view, which shows a "
                           f"part of it (on {pixels} pixels): asked again when it shows whole")
            return False
        if again is not None:
            del self._named[again]
        self._named.append((name, np.asarray(where, dtype=float), near, verdict, pixels, seen, id(rgb)))
        untold = verdict == UNTOLD
        if verdict is False and not rough:
            self._doubt = seen
        said = "not told from here (too small in the view, or its answers not agreeing): something to look at from nearer" \
            if untold else \
            "taken for one" if verdict else "left out" if rough else \
            "not what the VLM calls it: found all the same, and said with what it calls it"
        self._log_only(f"[seen] SAM3's {name} at {at} looks like \"{seen}\": {said} "
                       f"(on {pixels} pixels, for what lies within {near:.2f} m"
                       + (", asked again from a better view)" if again is not None else ")"))
        if untold:
            self._untold.setdefault(name, []).append((np.asarray(where, dtype=float), float(score), pixels, eye))
            return False
        return verdict

    @staticmethod
    def _a_part(det: Detection) -> bool:
        """Whether the view shows only a part of a detection: its mask comes within IN_VIEW_MARGIN_PX of the image's
        edge, or something stands in front of it (Detection.cut: nearer and higher right next to it; behind_arm: the
        robot's own arm or what it holds)."""
        mask = np.asarray(det.mask).astype(bool)
        v, u = np.nonzero(mask)
        m = IN_VIEW_MARGIN_PX
        at_edge = bool(len(v)) and (int(v.min()) < m or int(u.min()) < m or int(v.max()) >= mask.shape[0] - m
                                    or int(u.max()) >= mask.shape[1] - m)
        return at_edge or det.behind_arm or (det.cut is not None and bool(np.asarray(det.cut).any()))

    @staticmethod
    def _around(mask: np.ndarray, shape: tuple) -> tuple[int, int, int, int]:
        """The image area round a detection that a closer look shows (x0, y0, x1, y1): CLOSER_MARGIN times its size each
        way from its middle, no less than CLOSER_MIN_HALF_PX."""
        v, u = np.nonzero(mask)
        cy, cx = int(np.median(v)), int(np.median(u))
        size = max(int(v.max() - v.min()), int(u.max() - u.min())) + 1
        half = max(int(CLOSER_MARGIN * size), CLOSER_MIN_HALF_PX)
        return max(cx - half, 0), max(cy - half, 0), min(cx + half, shape[1]), min(cy + half, shape[0])

    @staticmethod
    def _cut_off(mask: np.ndarray, depth: np.ndarray, measured: np.ndarray, height: np.ndarray, v: np.ndarray, u: np.ndarray,
                 points: np.ndarray) -> np.ndarray:
        """Which of a detection's points (pixels v, u; chassis-frame `points`) have, right next to them in the image and not
        of it, something both nearer and higher than its surface, by more than NOISE_SIGMAS of its own height noise (as
        TargetShape's): something standing in front of it, which cuts the view of it off there. The surface in front of
        it, nearer but lower (the table before a plate), does not."""
        surface = float(np.median(points[:, 2]))
        band = NOISE_SIGMAS * max(1.4826 * float(np.median(np.abs(points[:, 2] - surface))), DEPTH_STEP_M)
        cut = np.zeros(len(v), bool)
        rows, cols = mask.shape
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            vv, uu = np.clip(v + dy, 0, rows - 1), np.clip(u + dx, 0, cols - 1)
            with np.errstate(invalid="ignore"):
                cut |= ~mask[vv, uu] & measured[vv, uu] & (depth[vv, uu] < depth[v, u] - band) & \
                    (height[vv, uu] > surface + band)
        return cut

    @staticmethod
    def _seen_small(mask: np.ndarray) -> bool:
        """Whether SAM3 saw what `mask` covers too small to judge it: under SEEN_SMALL_PATCHES of its patches across
        (the constants' comment). Nothing in the mask: not seen at all."""
        v, u = np.nonzero(mask)
        if not len(v):
            return False
        across = max(int(v.max() - v.min()), int(u.max() - u.min())) + 1
        return across < SEEN_SMALL_PATCHES * SAM3_PATCH_PX * max(mask.shape[:2]) / SAM3_INPUT_PX

    def _closer_look(self, rgb: np.ndarray, mask: np.ndarray, name: str) -> float:
        """SAM3's score for `name` on the image around `mask` magnified (CLOSER_*), as though seen from nearer: the best
        of its results there that covers the middle of `mask`; 0.0 when none does or the detector fails."""
        import cv2

        v, u = np.nonzero(mask)
        cy, cx = int(np.median(v)), int(np.median(u))
        x0, y0, x1, y1 = self._around(mask, rgb.shape)
        scale = CLOSER_SIZE_PX / max(x1 - x0, 1)
        crop = cv2.resize(np.ascontiguousarray(np.asarray(rgb)[y0:y1, x0:x1, :3], dtype=np.uint8), None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC).view(Magnified)
        crop.source = (rgb, (y0, y1, x0, x1), scale)  # for a detector that reads it (the simulator's); SAM3 sees pixels
        try:
            results = self.sam3_seg_fn(crop, text_prompt=name)
        except RuntimeError:
            return 0.0
        my, mx = min(int((cy - y0) * scale), crop.shape[0] - 1), min(int((cx - x0) * scale), crop.shape[1] - 1)
        scores = [float(r["score"]) for r in results
                  if np.asarray(r["mask"]).shape[:2] == crop.shape[:2] and np.asarray(r["mask"]).astype(bool)[my, mx]]
        return max(scores, default=0.0)

    def _pick_detection(self, name: str, found: list[Detection]) -> Detection | None:
        """The detection that is the object remembered under `name` (nearest to its estimate), else the best one; with no
        depth on it, what was measured earlier in its direction, when anything was (_confirmed)."""
        if not found:
            return None
        known = self._pos.get(name)
        if known is None:
            return self._confirmed(name, found[0])
        if name in self._rough:  # only its direction known: the best in that direction
            return self._confirmed(name, next((d for d in found if self._on_its_way(name, d)), found[0]))
        expected = self._to_base(known)
        near = [d for d in found if np.linalg.norm(d.position[:2] - expected[:2]) < SAME_OBJECT_M]
        return self._confirmed(name, min(near, key=lambda d: np.linalg.norm(d.position[:2] - expected[:2])) if near
                               else found[0])

    def _confirmed(self, name: str, det: Detection) -> Detection:
        """`det`, or, with no depth on it, the object by that name measured earlier in its direction: a sighting with no
        depth on it says which way the object is, not how far, so it confirms what was measured that way instead of
        taking its place (the simulated two-cube run: the second cube, measured at the table, seen again
        with no depth on it, was taken for something too far to measure). The directions agree within the detection's
        own angular size plus the head's and the camera's errors as this run measured them."""
        if not det.rough:
            return det
        try:
            cam = np.asarray(self._view()["pose_mat"], dtype=float)[:3, 3]
        except (SkillFailure, KeyError, TypeError):
            return det
        best = None
        for pos, points in self._measured_estimates(name):
            angle = self._in_direction(det.position, det.points, cam, self._to_base(pos))
            if angle is not None and (best is None or angle < best[0]):
                best = (angle, pos, points)
        if best is None:
            return det
        points = self._to_base(best[2]) if best[2] is not None and len(best[2]) else self._to_base(best[1])[None]
        return Detection(self._to_base(best[1]), points, det.mask, det.score)

    def _in_direction(self, position: np.ndarray, points: np.ndarray, cam: np.ndarray, target: np.ndarray) -> float | None:
        """The angle between the camera's line to a detection with no depth on it (`position`, its `points`, out along
        the camera's lines) and its line to `target` (all chassis frame, the camera at `cam`); None when they differ by
        more than the detection's own angular size plus the head's and the camera's errors as this run measured them."""
        cam = np.asarray(cam, dtype=float)
        ray = (position - cam) / max(float(np.linalg.norm(position - cam)), 1e-9)
        rays = np.asarray(points, dtype=float) - cam
        rays = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
        size = float(np.max(np.arccos(np.clip(rays @ ray, -1.0, 1.0)))) if len(rays) else 0.0
        head, camera = self._measured.bound("head_rad"), self._measured.bound("camera_hand_m")
        to = np.asarray(target, dtype=float) - cam
        far = float(np.linalg.norm(to))
        angle = float(np.arccos(np.clip(float(np.dot(to / max(far, 1e-9), ray)), -1.0, 1.0)))
        return angle if angle <= size + head + camera / max(far, 1e-9) else None

    def _measured_estimates(self, name: str) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """Where objects by `name` were measured by depth in this run (episode frame, with their points): the one
        remembered under the name and those seen, leaving out where one was picked up from or one place put, and what
        the current other_than passes over."""
        out = []
        if name in self._pos and name not in self._rough and not self._passed_over(name, self._pos[name]):
            out.append((np.asarray(self._pos[name], dtype=float), self._points.get(name)))
        named = self._passed_things(name)
        out += [(np.asarray(e.pos, dtype=float), e.pts) for e in self._sightings.get(name, [])
                if not e.rough and not any(e is t for t in named)]
        return [(pos, pts) for pos, pts in out if not self._gone_from(name, pos[:2]) and
                all(np.linalg.norm(pos[:2] - np.asarray(q, dtype=float)[:2]) >= self._passed_radius(name)
                    for q in self._other_than)]

    def _on_its_way(self, name: str, det: Detection) -> bool:
        """Whether `det` lies in the direction `name` was seen in with no depth on it (ROUGH_SIDE_SHARE), however far along."""
        base = self._rough[name]
        way = self._pos[name][:2] - base
        at = self._to_world(det.position)[:2] - base
        across = abs(float(way[0] * at[1] - way[1] * at[0])) / max(float(np.linalg.norm(way)), 1e-9)
        return across <= max(SAME_OBJECT_M, ROUGH_SIDE_SHARE * float(np.linalg.norm(at)))

    def _remember(self, name: str, det: Detection) -> None:
        self._pos[name], self._points[name] = self._to_world(det.position), self._to_world(det.points)
        if det.rough:
            self._rough[name] = np.asarray(self._pose[:2] if det.seen_from is None else det.seen_from, dtype=float).copy()
            if det.eye_z is not None:
                self._rough_z[name] = float(det.eye_z)
        else:
            self._rough.pop(name, None)
            self._rough_z.pop(name, None)
            pos = self._pos[name]
            if any(self._explains_rough(e, pos) for e in self._sightings.get(name, [])):
                self._note_sightings(name, [det])  # measured now (approach on its way): no more a second one from afar
        # Its outline, for a target that stays put (what place lays out on: _fuller, _room_note): from the nearest view
        # that shows all of it, none of its points where the image, its depth or the robot's own arm ends the view or
        # something stands in front of it (_cut_off), as
        # depth is the more precise the nearer. The widest view was, in one run, the
        # one from 4.5 m at the start, wide with depth noise: every place laid out 0.22 m short of the plate and 0.1 m
        # below it, and found no way down. Only fresh views count, not ones made up from memory (no view edge known).
        if not det.rough and len(det.points) >= MIN_POINTS and det.at_view_edge is not None and \
                not det.at_view_edge.any() and (det.cut is None or not det.cut.any()) and not det.behind_arm:
            far = float(np.linalg.norm(det.position[:2]))
            if far <= self._outlines.get(name, (np.inf, None))[0]:
                self._outlines[name] = (far, self._to_world(det.points))
        if name in self._outlines:
            self._part_seen.discard(name)
        elif det.behind_arm and not self._outline_from_kept(name, det):
            self._part_seen.add(name)

    def _fuller(self, name: str, det: Detection) -> Detection:
        """`det`, or `name` as its outline showed it (_remember: its nearest whole view) when that covers much more than
        `det` (now partly behind the arm, or under what was put on it): what place lays out on (with the arm
        holding the second cube over the plate, the plate in view was 0.07 by 0.11 m, and place found no room on it).
        Where things lie on it comes from the current view and the placements."""
        kept = self._outlines.get(name)
        if kept is None:
            return det
        pts = self._to_base(kept[1])
        if len(det.points) >= 3 and float(np.prod(np.ptp(det.points[:, :2], axis=0))) >= \
                OUTLINE_SHARE * float(np.prod(np.ptp(pts[:, :2], axis=0))):
            return det
        return Detection(np.median(pts, axis=0), pts, det.mask, det.score, placed_in=det.placed_in)

    def _locate(self, skill: str, name: str) -> Detection:
        det = self._pick_detection(name, self._detections(name))
        if det is None:
            raise SkillFailure(f"{skill}: {name} not in view")
        self._remember(name, det)
        return det

    def _own_arm_points(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Points along both arms (shoulder, elbow, wrist, hand) and the corners of both grippers, chassis frame, from
        the arm model and the joints the robot reports (the other arm's, or its working pose): depth points within
        OWN_ARM_M of the arms and OWN_HAND_M of the grippers (depth noise along their outline too) are the robot itself
        (once the head turned to the way showed the right hand, raised in the working posture, and
        approach called it something in view 0.35 m from the way, 0.84 m above the floor). None when it cannot tell."""
        cfg = self._cfg()
        obs = self._env.get_observation()
        joints = obs.get("robot_joint_pos")
        if "ee_frame" not in cfg or joints is None:
            return None
        self._arm_planner()
        torso = self._planner.world_t_torso(obs.get("torso_joint_pos"))
        other = obs.get("other_arm_joint_pos")
        other = np.asarray(other[:7], dtype=float) if other is not None and len(other) >= 7 else self._planner.other_q
        local = np.asarray(cfg["ee_frame"]["gripper_points_in_ee"], dtype=float)
        arms, hands = [], []
        for kin, q in ((self._planner.kin, np.asarray(joints[:7], dtype=float)), (self._planner.other_kin, other)):
            frames = kin.frames(q, torso)
            knots = [frames[i][:3, 3] for i in ARM_OUTLINE_FRAMES]
            arms += [a + (b - a) * t for a, b in zip(knots[:-1], knots[1:], strict=False)
                     for t in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(b - a) / 0.02) + 1))]
            hands += list(frames[-1][:3, 3] + local @ frames[-1][:3, :3].T)
        return np.asarray(arms), np.asarray(hands)

    @staticmethod
    def _room(room: str) -> str:
        """The one room, as the tools name it: ROOM, and when another room was named, that it was taken for this one. The
        S1 works in one room, so a room the policy names from its training scenes can only mean it; refused,
        that only cost a call at the start of the runs ("office" three times, "childs_room_0" once)."""
        key = str(room).strip().lower().removeprefix("the ").replace(" ", "_")
        return ROOM if key == ROOM else f"{ROOM} (the one room here, which {room!r} is taken for)"

    def _lift(self, dz: float = LIFT_M) -> None:
        pos, quat = self.get_end_effector_pose()
        self.goto_pose(np.asarray(pos) + np.array([0.0, 0.0, dz]), quat)

    def _lift_back(self) -> None:
        """Back up the way the hand came down, still holding what it holds: the arm stays out; to the working pose if it cannot."""
        try:
            self._lift(PREGRASP_M)
        except Exception as up:
            if _out_of_time(up):
                raise
            self._go_home()

    def _top_under(self, target: Detection, xy: np.ndarray, held: np.ndarray | float,
                   lying: np.ndarray | None = None) -> float | None:
        """The height of the highest thing under what is held, its grasp point at chassis `xy`: the target's top there
        (the 90th percentile of the target's points under its footprint, `held`: _footprints' for the turn of the hand,
        or a size, a ring that large: a plate's rim when it reaches over it), or the top of what lies on the target there
        (`lying`: _lying_over's points under it: the highest of them), whichever is higher. None with too few points of
        either. By
        the target's own top alone, on the robot the second cube was let go over the first
        at 2 cm above the plate, 3 cm into the first, and the plate tipped up under it."""
        from scipy.spatial import Delaunay

        xy = np.asarray(xy, dtype=float)[:2]

        def under(points: np.ndarray) -> np.ndarray:
            pts = np.asarray(points, dtype=float)
            if isinstance(held, (int, float)):
                return pts[np.linalg.norm(pts[:, :2] - xy, axis=1) <= float(held)]
            try:
                return pts[Delaunay(xy + np.asarray(held, dtype=float)).find_simplex(pts[:, :2]) >= 0]
            except Exception:  # its footprint all on a line
                return pts[np.linalg.norm(pts[:, :2] - xy, axis=1) <= float(np.max(np.linalg.norm(held, axis=1)))]

        tops = []
        for own, pts in ((True, target.points), (False, lying)):
            if pts is None or np.ndim(pts) != 2 or np.shape(pts)[1] < 3 or not len(pts):
                continue
            near = under(pts)
            if len(near) < 5:
                continue
            # Of the target itself, the height nine in ten of its points there lie under. Of what lies on it, the
            # highest of it there, four readings aside: what is let go comes to rest on the highest thing under any
            # part of it, however small a part. In the simulated room a third cube let go onto two that lay
            # one on the other: what was known of the upper one was a tenth of the points under the third, the height
            # nine in ten lay under was the lower one's top, and the third was let go 1.4 to 4 cm inside the upper.
            tops.append(float(np.percentile(near[:, 2], 90)) if own else float(np.sort(near[:, 2])[-5]))
        return max(tops) if tops else None

    def _hand_aside(self) -> bool:
        """The empty hand out to its own side, a little back and up, in joint space (not a straight line, which
        the robot side refused after 22 s of checking at the end of two runs' places): out of the camera's
        line of sight to where it let go (place), and on the way home. False when it cannot."""
        try:
            route = self._route_home(self._straighten(), only_out=True)
            if route is None:
                return False
            self._env.move_joints_blocking(route[0])
            self._arm_moved(joints=route[0])
            return True
        except Exception as exc:
            if _out_of_time(exc):
                raise
            return False

    # ------------------------------------------------------------------ wrist camera
    def _wrist_view(self) -> dict | None:
        """The wrist camera's frame taken after the last command, waiting up to WRIST_WAIT_S for it, when
        activemoma_astribot.json wrist_camera enables it; None otherwise or when none comes."""
        cfg = getattr(self._env, "cfg", None)
        if not isinstance(cfg, dict) or not (cfg.get("wrist_camera") or {}).get("enabled") \
                or not hasattr(self._env, "fresh_wrist_view"):
            return None
        try:
            return self._env.fresh_wrist_view(WRIST_WAIT_S)
        except Exception as exc:
            if _out_of_time(exc):
                raise
            self._log_only(f"[wrist camera] no frame: {type(exc).__name__}: {exc}")
            return None

    def _wrist_detections(self, view: dict, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """SAM3's detections of `name` in a wrist camera frame with enough depth, best score first: (median, points)
        in the chassis frame as the wrist camera's pose has them. Raises RuntimeError when the detector is down."""
        rgb, depth = view["images"]["rgb"], view["images"]["depth"][:, :, 0]
        k, world_t_camera = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"])
        valid = np.isfinite(depth) & (depth > 0)
        found = []
        for result in sorted(self.sam3_seg_fn(rgb, text_prompt=name), key=lambda r: -float(r["score"])):
            if result["score"] < SAM3_MIN_SCORE:
                continue
            v, u = np.nonzero(np.asarray(result["mask"]).astype(bool) & valid)
            if len(v) < MIN_POINTS:
                continue
            z = depth[v, u]
            cam = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=1)
            points = cam @ world_t_camera[:3, :3].T + world_t_camera[:3, 3]
            found.append((np.median(points, axis=0), points))
        return found

    @staticmethod
    def _wrist_shift(view: dict, wrist: np.ndarray, head: np.ndarray) -> np.ndarray | None:
        """How far the wrist camera's frame puts the target's points (`wrist`, chassis frame) off the head camera's
        (`head`): the difference of their medians over what both cameras saw, which for the head camera's points means
        inside the wrist image and not hidden there (the wrist's depth at them agrees), and for the wrist camera's near
        the head camera's once shifted. The wrist image often shows only part of the target, and the two medians of
        different parts differ by more than the pose's error. None when they do not match: too few common points, or a
        shift past WRIST_SHIFT_MAX_M."""
        from scipy.spatial import cKDTree

        depth = view["images"]["depth"][:, :, 0]
        k, world_t_camera = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"])
        rows, cols = depth.shape
        # a few thousand of each are plenty (from 0.3 m a plate fills tens of thousands of wrist pixels)
        wrist, head = wrist[:: max(1, len(wrist) // 4000)], head[:: max(1, len(head) // 4000)]
        tree = cKDTree(head)
        shift = np.median(wrist, axis=0) - np.median(head, axis=0)
        for _ in range(12):  # each round halves what the cut of the view leaves of the error, about
            cam = (head + shift - world_t_camera[:3, 3]) @ world_t_camera[:3, :3]
            z = np.where(cam[:, 2] > 1e-3, cam[:, 2], np.nan)
            with np.errstate(invalid="ignore"):
                u, v = k[0, 0] * cam[:, 0] / z + k[0, 2], k[1, 1] * cam[:, 1] / z + k[1, 2]
                inside = np.nonzero((u >= WRIST_BORDER_PX) & (u < cols - WRIST_BORDER_PX) & (v >= WRIST_BORDER_PX)
                                    & (v < rows - WRIST_BORDER_PX))[0]
            seen = inside[np.abs(depth[v[inside].astype(int), u[inside].astype(int)] - z[inside]) < WRIST_SAME_M]
            near = tree.query(wrist - shift, distance_upper_bound=WRIST_SAME_M)[0] < WRIST_SAME_M
            if len(seen) < MIN_POINTS or int(near.sum()) < MIN_POINTS:
                return None
            new = np.median(wrist[near], axis=0) - np.median(head[seen], axis=0)
            settled = float(np.linalg.norm(new - shift)) < 1e-3
            shift = new
            if settled:
                break
        return shift if float(np.linalg.norm(shift)) <= WRIST_SHIFT_MAX_M else None

    def _landing_by_wrist(self, held: str, target_name: str, target: Detection, xy: np.ndarray,
                          already: list[np.ndarray]) -> np.ndarray | None:
        """Where the released object lies, in the chassis frame as the head camera has it, from the wrist camera's
        frame after the lift: the target seen in it gives the shift between the cameras (_wrist_shift), and the object
        by that name nearest to the release point, other than those there before (already; placements of that name),
        is the one let go. None when the wrist camera is off or does not tell (the head camera looks then, as before)."""
        view = self._wrist_view()
        if view is None:
            return None
        head = np.asarray(target.points, dtype=float)
        try:
            shift, match = None, None
            for median, points in sorted(self._wrist_detections(view, target_name),
                                         key=lambda d: float(np.linalg.norm(d[0] - target.position))):
                shift = self._wrist_shift(view, points, head)
                if shift is not None:
                    match = points
                    break
            if shift is None:
                self._log_only(f"[wrist camera] {target_name} not seen as the head camera saw it")
                return None
            self._log_wrist_pair(view, target_name, target, match, shift)
            # those seen before the release, and what place put down by that name that they are not (_pair)
            placed = [self._to_base(p) for o, _, p in self._placements if o == held]
            half = self._held_half()
            before = list(already) + [p for j, p in enumerate(placed)
                                      if j not in _pair(list(already), placed, half).values()]
            known = self._points.get(held)  # its points when it was picked up: a match is not much larger
            largest = ODD_SIZE_RATIO * float(np.max(_extent(known))) if known is not None and len(known) >= 3 else np.inf
            found = [median - shift for median, points in self._wrist_detections(view, held)
                     if float(np.max(_extent(points))) <= largest]
        except Exception as exc:  # e.g. the detector down: never place's failure, the head camera looks as before
            if _out_of_time(exc):
                raise
            self._log_only(f"[wrist camera] {type(exc).__name__}: {exc}")
            return None
        around = [p for p in found if np.linalg.norm(p[:2] - xy) < LANDED_SEARCH_M]
        paired = _pair(around, before, half)
        near = [p for i, p in enumerate(around) if i not in paired]
        if not near:
            self._log_only(f"[wrist camera] {held} not seen where it was released ({len(found)} by that name)")
            return None
        landed = min(near, key=lambda p: float(np.linalg.norm(p[:2] - xy)))
        self._log_only(f"[wrist camera] {held} landed at {np.round(landed, 3).tolist()}, "
                       f"{float(np.linalg.norm(landed[:2] - target.position[:2])):.2f} m from {target_name}'s middle "
                       f"(cameras {np.round(shift, 3).tolist()} m apart)")
        return landed

    def _log_wrist_pair(self, view: dict, name: str, target: Detection, wrist: np.ndarray, shift: np.ndarray) -> None:
        """One line of WRIST_PAIRS_LOG: the target as both cameras saw it and where the arm was, for a later fit of the
        wrist camera's pose (3-5 cm off the head camera's)."""
        obs = self._env.get_observation()
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "target": name, "shift": shift,
                 "head_median": target.position, "wrist_median": np.median(wrist, axis=0),
                 "wrist_points": len(wrist), "head_points": len(target.points), "stamp": view.get("stamp"),
                 "world_T_camera": view.get("pose_mat"), "world_T_parent": view.get("parent_mat"),
                 "ee_pose_xyzw": obs.get("ee_pose_xyzw"), "arm_joints": obs.get("robot_joint_pos"),
                 "torso_joints": obs.get("torso_joint_pos"), "head_joints": obs.get("head_joint_pos")}
        try:
            line = {k: v if v is None or isinstance(v, (str, int, float)) else
                    np.round(np.asarray(v, dtype=float), 5).tolist() for k, v in entry.items()}
            WRIST_PAIRS_LOG.parent.mkdir(parents=True, exist_ok=True)
            with WRIST_PAIRS_LOG.open("a") as f:
                f.write(json.dumps(line) + "\n")
        except (OSError, TypeError, ValueError) as exc:  # a log for later, never the landing check's failure
            self._log_only(f"[wrist camera] pair not logged: {exc}")

    def _grasp_candidates(self, det: Detection, view: dict | None = None) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Contact-GraspNet grasps on the detected object, as (position, quaternion_wxyz, score) in the chassis frame,
        best first; only those approaching from above or leaning away from the robot. `view`: the frame the object was
        detected in (default: the current one)."""
        import viser.transforms as vtf

        view = self._view() if view is None else view
        depth = view["images"]["depth"][:, :, 0]
        camera = vtf.SE3.from_rotation_and_translation(rotation=vtf.SO3(wxyz=np.asarray(view["pose"])[3:]),
                                                       translation=np.asarray(view["pose"])[:3])
        out = []
        for _ in range(GRASP_CALLS):  # Contact-GraspNet samples: one call can leave 22 usable grasps, the next none
            grasps, scores, _ = self.grasp_net_plan_fn(depth, np.asarray(view["intrinsics"]), det.mask.astype(np.int32), 1)
            for i in np.argsort(-np.asarray(scores)) if grasps is not None else []:
                world = camera @ vtf.SE3.from_matrix(grasps[i]) @ vtf.SE3.from_translation(np.array([0, 0, GRASP_DEPTH_M]))
                approach = world.rotation().as_matrix()[:, 2]
                # From above, or leaning away from the robot. Leaning back towards it (from the object's far side) puts
                # the left arm's wrist past its limits: once all 18 of 29 such candidates were out of reach, and the
                # five tried first were among them, while 7 of the other 11 were reachable (robot-side IK, offline).
                if approach[2] > -0.5 or approach[0] < -0.15:
                    continue
                out.append((world.wxyz_xyz[-3:], world.wxyz_xyz[:4], float(scores[i])))
            if len(out) >= MAX_GRASPS:
                break
        return sorted(out, key=lambda c: -c[2])

    @staticmethod
    def _top_rect(det: Detection) -> tuple | None:
        """The object's top as its depth points give it: ((x, y) middle, (side, other side), angle in degrees, the top's
        height, how many points), the minimum-area rectangle round the points within 1 cm of its top; None with fewer
        than 5 of them."""
        import cv2

        z = det.points[:, 2]
        top = float(np.percentile(z, 95))
        upper = det.points[z > top - 0.01][:, :2]
        if len(upper) < 5:
            return None
        (cx, cy), (w, h), angle = cv2.minAreaRect((upper * 1000).astype(np.float32))
        return (cx / 1000, cy / 1000), (w / 1000, h / 1000), float(angle), top, len(upper)

    @staticmethod
    def _box_grasps(det: Detection) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Grasps from above across the sides of the object's top (its minimum-area rectangle), as (position,
        quaternion_wxyz, score) like _grasp_candidates: fingers across each side that fits, leaning each of BOX_LEANS_DEG
        away from the robot when the fingers run across that direction (else straight down only). Either way round
        about the approach is _plan_grasp's choice."""
        rect = AstribotSkillApi._top_rect(det)
        if rect is None:
            return []
        (cx, cy), (w, h), angle, top, _ = rect
        z = det.points[:, 2]
        point = np.array([cx, cy, max(top - BOX_GRASP_DEPTH_M, float(np.percentile(z, 5)) + 0.01)])
        out = []
        for side, across in ((w, np.radians(angle)), (h, np.radians(angle) + np.pi / 2)):
            if side > BOX_MAX_SIDE_M:
                continue
            x = np.array([np.cos(across), np.sin(across), 0.0])  # finger opening
            away = np.array([1.0, 0.0, 0.0]) - x[0] * x  # away from the robot, across the fingers
            for lean in BOX_LEANS_DEG if np.linalg.norm(away) > 0.3 else (0,):
                lean_dir = away / max(float(np.linalg.norm(away)), 1e-9)
                approach = np.cos(np.radians(lean)) * np.array([0.0, 0.0, -1.0]) + np.sin(np.radians(lean)) * lean_dir
                q = Rotation.from_matrix(np.column_stack([x, np.cross(approach, x), approach])).as_quat()
                out.append((point, np.array([q[3], q[0], q[1], q[2]]), 1.0))
        return out

    @_spends("planning")
    def _plan_grasp(self, position: np.ndarray, quat_wxyz: np.ndarray, min_z: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(pregrasp joints, end-effector position and quaternion_wxyz at the grasp) for a grasp, either way round about
        its approach, from the arm planner (arm_planner.py); None if neither is reachable safely or the arm model does
        not match where the robot reports the hand (more than 2 cm). `min_z`: the pick's floor for the descent and lift
        (_pick_floor)."""
        q = np.asarray(quat_wxyz, dtype=float)
        grasp_rot = Rotation.from_quat([q[1], q[2], q[3], q[0]])
        flips = (Rotation.identity(), Rotation.from_euler("z", np.pi))
        return self._plan_reach(position, [[grasp_rot * flip * self._grasp_to_ee for flip in flips]],
                                -PREGRASP_M * grasp_rot.apply([0.0, 0.0, 1.0]), min_z=min_z)

    def _place_yaw(self, plan: tuple, grasp_quat: np.ndarray) -> tuple[float, ...]:
        """Which of PLACE_YAWS_DEG a release plan turns the hand by (empty if none)."""
        q, p = np.asarray(grasp_quat, dtype=float), np.asarray(plan[2], dtype=float)
        ee_grasp = Rotation.from_quat([q[1], q[2], q[3], q[0]]) * self._grasp_to_ee
        got = Rotation.from_quat([p[1], p[2], p[3], p[0]])
        return tuple(a for yaws in PLACE_YAWS_DEG for a in yaws
                     if (Rotation.from_euler("z", np.radians(a)) * ee_grasp * got.inv()).magnitude() < np.radians(2))

    def _hold(self, name: str, det: Detection, bottom: float, closed_on: tuple, taken: np.ndarray,
              aim: np.ndarray | None = None) -> None:
        """`name` in the hand, as it was when the fingers closed on it (`closed_on`: _hand_pose then; in one run it met
        the block 1.8 cm above the grasp point, place took the block for that much lower in the hand and pressed it onto
        the plate 2 cm early); `taken`: the grasp's quaternion_wxyz, the way round the hand takes it; `aim`: how far pick
        aimed the hand off where the camera saw the object (chassis xy, the run's camera–arm offset, _camera_offset). Its
        shape in the hand is the object as the arm's model has it, the camera's points less that, where pick aimed: kept
        as seen it would sit `aim` off the grasp point, place would lay it out on the target that far back (the offset
        undone once) and, with it hidden, go down by the offset besides (_aimed: undone twice)."""
        self._held = (name, float(closed_on[0][2]) - bottom, taken)
        self._task_done_seen = False  # whatever place saw done, something is in the hand again
        shape = np.asarray(det.points, dtype=float)
        if aim is not None:
            shape = shape - [float(aim[0]), float(aim[1]), 0.0]
        self._held_shape, self._held_surface = self._shape_in_hand(shape, closed_on[1], closed_on[2]), bottom
        flat = np.asarray(det.points, dtype=float)[:, :2]
        self._held_half_m = float(np.percentile(np.linalg.norm(flat - flat.mean(axis=0), axis=1), 90)) if len(flat) >= 3 else None
        self._rough.pop(name, None)
        self._taken_from(name, det)

    def _hand_pose(self, position: np.ndarray | None = None, plan: tuple | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the robot says the hand is: the grasp point, and the end effector's position and quaternion_wxyz; with no
        word from it, where `plan` was to take it, with the grasp point at `position`."""
        try:
            ee_pos, ee_rot = self._current_ee()
        except RuntimeError:
            if plan is None:
                raise
            return np.asarray(position, dtype=float), np.asarray(plan[1], dtype=float), np.asarray(plan[2], dtype=float)
        qx, qy, qz, qw = ee_rot.as_quat()
        return ee_pos + ee_rot.apply(self._grasp_point), ee_pos, np.array([qw, qx, qy, qz])

    def _held_seen(self, name: str, above: float) -> np.ndarray | None:
        """Where the head camera sees the held object now: chassis xy, the middle of the depth points of the detection of
        `name` with most of them higher than `above` and within HELD_SEEN_M of the hand; None when it sees too little of it
        (HELD_SEEN_POINTS, HELD_SEEN_SHARE of how long pick saw it: of a sliver past the hand the middle says little). Its
        arm is left out, not its fingers (the discs of _self_mask would hide most of what they hold)."""
        try:
            view = self._view()
            rgb, depth = view["images"]["rgb"], view["images"]["depth"][:, :, 0]
            k, cam = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"], dtype=float)
            results = self.sam3_seg_fn(rgb, text_prompt=name)
            results = [r for r in results if r["score"] >= SAM3_MIN_SCORE]
            hand, _, ee_quat = self._hand_pose()
        except (SkillFailure, RuntimeError, KeyError, TypeError):
            return None
        valid = np.isfinite(depth) & (depth > 0)
        own = self._own_arm_points()
        if own is not None:
            valid &= ~self._outline_in_image((own[0], np.zeros((0, 3))), cam, k, 1, valid.shape)
        best = np.zeros((0, 3))
        for result in results:
            v, u = np.nonzero(np.asarray(result["mask"]).astype(bool) & valid)
            pts = _lifted(u, v, depth[v, u], k, cam)
            pts = pts[(pts[:, 2] > above) & (np.linalg.norm(pts[:, :2] - hand[:2], axis=1) < HELD_SEEN_M)]
            best = pts if len(pts) > len(best) else best
        if len(best) < HELD_SEEN_POINTS:
            return None
        if self._held_shape is not None:
            shape = Rotation.from_quat(ee_quat[[1, 2, 3, 0]]).apply(self._held_shape)
            if float(_extent(best)[0]) < HELD_SEEN_SHARE * float(_extent(shape)[0]):
                return None
        return np.median(best[:, :2], axis=0)

    def _aimed(self, plan: tuple, spot: np.ndarray, name: str, above: float,
               floor: float | None = None) -> tuple[np.ndarray, tuple | None]:
        """Where the end effector goes down to from above the release point, and the in-hand look that said so (the held
        object as seen, chassis xy, with _hand_pose then; None without one), a sample of the camera–arm offset for place
        to keep (_offset_sample). The plan's target, moved so that the held object, as the head camera sees it now, comes
        over `spot`, where it saw the target (what stands behind HELD_SEEN_M above): camera against camera, the offset
        cancels. Believed as far as the camera–arm offset and the arm's end error (independent errors) and the
        held object's own size (its middle may lie that far off the grasp point) can put it from `spot`; farther, it is
        something else. Not seen so (a small object seen along the hand's axis hides behind it), the plan's target
        itself: the plan already has this run's estimate of the offset (_plan_release), so the object, held where the
        arm's model has it (_hold), comes over `spot` as the camera sees it. The plan's target too when the arm cannot
        go the way the look asks, down to `floor` (the place's own, as the way down itself: _down_to); why not is logged."""
        target = np.asarray(plan[1], dtype=float)
        spot = np.asarray(spot, dtype=float)[:2]
        seen, look = self._held_seen(name, above), None
        if seen is not None:
            limit = self._measured.margin("camera_hand_m", "arm_end_m") + self._held_half()
            if float(np.linalg.norm(spot - seen)) > limit:
                self._log_only(f"[place] {name} seen in the hand at {np.round(seen, 3).tolist()}, "
                               f"{100 * float(np.linalg.norm(spot - seen)):.1f} cm from {np.round(spot, 3).tolist()}: more "
                               f"than the camera–arm offset, the arm's end error and its size account for ({100 * limit:.1f} "
                               "cm), taken for something else")
                seen = None
        if seen is not None:
            shift, how = spot - seen, f"seen in the hand at {np.round(seen, 3).tolist()}"
            with contextlib.suppress(RuntimeError):  # no word from the robot on the hand: the look counts, not as a sample
                look = (seen, self._hand_pose())
        else:
            shift = np.zeros(2)
            off = self._camera_offset()
            how = "not seen in the hand" + (f", the plan made {(np.round(-off * 100, 1) + 0.0).tolist()} cm off where the "
                                            "camera sees it, by the camera–arm offset this run measured" if np.any(off) else "")
        moved = target + [float(shift[0]), float(shift[1]), 0.0]
        why_not: list[str] = []
        ok = bool(np.any(shift)) and self._line_clear(moved, plan[2], coming_down=True, floor=floor, why=why_not)
        self._log_only(f"[place] {name} {how} for {np.round(spot, 3).tolist()}: "
                       + (f"going down {np.round(shift * 100, 1).tolist()} cm to the side" if ok else "going down as planned")
                       + (f" (the way down {np.round(shift * 100, 1).tolist()} cm to the side does not plan: "
                          f"{'; '.join(why_not) or 'not told'})" if np.any(shift) and not ok else ""))
        return (moved if ok else target), look

    def _for_the_arm(self, points: np.ndarray) -> np.ndarray:
        """Where the arm's model has what the camera sees at `points` (chassis frame, one point or rows of them): this
        run's camera–arm offset taken off (_camera_offset), the heights as they are. What is asked of the arm's
        reach, and what it is sent to."""
        out = np.array(points, dtype=float, copy=True)
        out[..., :2] -= self._camera_offset()
        return out

    def _camera_offset(self) -> np.ndarray:
        """This run's estimate of how far the head camera sees things off where the arm's model has them, chassis xy
        (Measured.centre of "camera_hand_m"): the hand-eye calibration where the backend has one (__init__), and on top
        what the run's own samples leave over it (_offset_sample, _offset_looked); without a calibration, zero until
        something measured it, as at a run's first pick. In the chassis frame: the camera's pose and the arm's model
        both come up from the chassis through the torso, so whatever they disagree on turns with the base, not with the
        episode's frame."""
        return self._measured.centre("camera_hand_m")

    def _offset_sample(self, seen: np.ndarray, hand: tuple, source: str) -> None:
        """One sample of the camera–arm offset (Measured "camera_hand_m", chassis frame): where the head camera sees a held
        or just released object (chassis xy, the middle of its points) less the grasp point where the robot reports the
        hand (`hand`: _hand_pose then, not where the hand was sent: the arm's end error is not the camera's; the arm's
        model as the robot side has it, which the planner's matches within model_hand_m), logged with `source`. Only its
        part along the fingers' opening measures the offset: the fingers close what they hold onto their middle, so the
        arm's model has its middle at the grasp point that way (in one run 5.5 cm off that way, which only the camera
        and the arm's model disagreeing explains). Along the fingers the object stays where pick closed on it, off where
        the camera saw it by the offset, and the camera puts it back when it sees it again: that part tells where pick's
        aim fell on what it saw, not the offset. Fingers opening more up and down than sideways measure nothing in xy."""
        opening = Rotation.from_quat(np.asarray(hand[2], dtype=float)[[1, 2, 3, 0]]).apply([1.0, 0.0, 0.0])
        sideways = float(np.linalg.norm(opening[:2]))
        if sideways < abs(float(opening[2])):
            self._log_only(f"[camera-arm] {source}: the fingers open more up and down than sideways, no sample")
            return
        off = np.asarray(seen, dtype=float)[:2] - np.asarray(hand[0], dtype=float)[:2]
        along = self._measured.add_along("camera_hand_m", off, opening[:2])
        if along is None:
            return
        n = len(self._measured.along["camera_hand_m"])
        # where the hand was too: whether the offset stays the same as the hand moves is not known yet
        self._log_only(f"[camera-arm] {source}: seen {np.round(off * 100, 1).tolist()} cm off the hand at "
                       f"{np.round(np.asarray(hand[0], dtype=float), 3).tolist()}, {100 * along:+.1f} cm of it along the "
                       f"fingers' opening {np.round(opening[:2] / sideways, 2).tolist()}, which alone measures the offset; "
                       f"offset now {(np.round(self._camera_offset() * 100, 1) + 0.0).tolist()} cm "
                       f"({n} sample{'' if n == 1 else 's'})")

    def _landing_sample(self, held: str, landed: np.ndarray, released: tuple, half: float, source: str) -> None:
        """Where `held` came to rest (chassis xy, as the camera sees it) against where the hand let go of it (`released`:
        _hand_pose then), as a sample of the camera–arm offset (_offset_sample). Not when it lies farther from there
        than the offset, the arm's end error and its own size (`half`) account for, as with a look in the hand (_aimed):
        it rolled or slid there. In one run a cube came to rest 10.7 cm from the hand, and the run's offset
        went by it."""
        limit = self._measured.margin("camera_hand_m", "arm_end_m") + half
        off = float(np.linalg.norm(np.asarray(landed, dtype=float)[:2] - np.asarray(released[0], dtype=float)[:2]))
        if off > limit:
            self._log_only(f"[camera-arm] {source}: {held} lies {off * 100:.1f} cm from where the hand let go, more than "
                           f"the camera–arm offset, the arm's end error and its size account for ({limit * 100:.1f} cm): "
                           "it rolled or slid, no sample")
            return
        self._offset_sample(landed, released, source)

    def _gripper_seen(self, grasp: int) -> list[tuple[np.ndarray, float]] | None:
        """How far the head camera has the open gripper off where the robot reports it, from a grasp's pregrasp: samples
        of the camera–arm offset there and then, each along the level direction it was read along (hand_look.seen_gripper:
        the finger on the camera's side, its outer face along the fingers' opening and its middle across it; as many as
        the view reads surely, an empty list when it does not tell). None when no look could be had: without a frame
        from after the arm's move or a word from the robot on the hand: it is the robot's report the camera is read against, as a landing's sample is
        (_offset_sample). Read straight from the backend, as _keep_hand_view: the scene map is fed no view it was not fed
        before."""
        try:
            obs = self._env.get_observation()
            view, pose, frame = obs.get("robot0_robotview"), obs.get("ee_pose_xyzw"), self._cfg().get("ee_frame")
            if view is None or pose is None or frame is None \
                    or view.get("done_seq", 0) < getattr(self._env, "command_seq", 0):
                return None
            depth = view["images"]["depth"][:, :, 0]
            start, left = self._measured.start.get("camera_hand_m", (None, None))
            look = hand_look.seen_gripper(
                depth, np.asarray(view["intrinsics"], dtype=float), np.asarray(view["pose_mat"], dtype=float),
                np.asarray(pose[:3], dtype=float), Rotation.from_quat(np.asarray(pose[3:7], dtype=float)).as_matrix(),
                hand_look.OpenGripper.of(frame["gripper_points_in_ee"]), SCATTER["camera_hand_m"],
                view_edge_distance(np.isfinite(depth) & (depth > 0)), VIEW_EDGE_PX,
                # no farther off than that offset gets: its size as past runs bound it, and one sample's scatter
                most=self._measured.priors["camera_hand_m"] + SCATTER["camera_hand_m"],
                # and with a calibration, no farther off that than its own looks lay, and one sample's scatter
                expected=start, within=None if start is None else left + SCATTER["camera_hand_m"])
        except Exception as exc:  # a look that cannot be had is no look, never pick's failure
            if _out_of_time(exc):
                raise
            self._log_only(f"[hand look] grasp {grasp}: {type(exc).__name__}: {exc}")
            return None
        self._log_only(f"[hand look] grasp {grasp}: the camera has the gripper off where the robot reports it: {look.note}"
                       if look.samples else f"[hand look] grasp {grasp}: nothing read: {look.note}")
        return look.samples

    def _offset_looked(self, samples: list[tuple[np.ndarray, float]]) -> None:
        """A look at the gripper (_gripper_seen) as samples of the run's camera–arm offset (Measured "camera_hand_m"),
        one along each direction it read: what a later pick starts from and place goes by with the held object hidden."""
        for direction, value in samples:
            self._measured.add_along("camera_hand_m", value * np.asarray(direction, dtype=float), direction)
        n = len(self._measured.along["camera_hand_m"])
        self._log_only(f"[camera-arm] the gripper as the camera sees it: {len(samples)} sample"
                       f"{'' if len(samples) == 1 else 's'}; offset now "
                       f"{(np.round(self._camera_offset() * 100, 1) + 0.0).tolist()} cm ({n} sample{'' if n == 1 else 's'})")

    def _grasp_plan(self, candidate: tuple, aim: np.ndarray, top: float, floor: float | None
                    ) -> tuple[np.ndarray | None, tuple | None, tuple[str, str] | None]:
        """A grasp candidate's grasp point, aimed `aim` off where the head camera saw the object (chassis xy) and clear
        of the table (_clear_of_the_table), and the arm's plan to it (_plan_grasp: pregrasp in joint space, then straight
        down); without one, why: what pick says and what its failure lists."""
        point, quat = np.asarray(candidate[0], dtype=float) - [float(aim[0]), float(aim[1]), 0.0], candidate[1]
        raised = self._clear_of_the_table(point, quat, top) if floor is None else \
            self._clear_of_the_table(point, quat, top, floor)
        if raised is None:  # only by going too low: like a refused move (not a matter of reach)
            return None, None, ("the gripper would go below the allowed height",
                                "the gripper would have to go too close to the surface under it")
        plan = self._plan_grasp(raised, quat) if floor is None else self._plan_grasp(raised, quat, floor)
        if plan is None:
            return None, None, ("no safe way for the arm to reach it", "out of the arm's reach from here")
        return raised, plan, None

    def _keep_hand_view(self, name: str, grasp: int, stage: str, position: np.ndarray, plan: tuple,
                        det: Detection) -> None:
        """The head camera's frame with the hand over `name` at a grasp's pregrasp (`stage` "over") and down at the
        grasp before the fingers close ("at"), kept with what the robot reports of the arm then, in the folder the
        robot's backend names (hand_views_dir; the simulated room names none). A record: what the look at the gripper
        from over the object read (_gripper_seen) is read again from the frame kept there, and the
        frame at the grasp shows where the fingers came down beside the object, to check that against. Read straight
        from the backend, so that the scene map is not fed a view it was not fed before."""
        folder = getattr(self._env, "hand_views_dir", None)
        if folder is None:
            return
        try:
            obs = self._env.get_observation()
            view = obs.get("robot0_robotview")
            if view is None or view.get("done_seq", 0) < getattr(self._env, "command_seq", 0):
                self._log_only("[hand view] no camera image since the arm's move, none kept")
                return
            state = {key: np.asarray(obs[key], dtype=float) for key in
                     ("ee_pose_xyzw", "robot_joint_pos", "torso_joint_pos", "head_joint_pos") if obs.get(key) is not None}
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (f"{time.strftime('%Y%m%d_%H%M%S')}_{re.sub(r'[^A-Za-z0-9]+', '_', name)}_grasp{grasp}"
                             f"_{stage}.npz")
            np.savez_compressed(path, rgb=view["images"]["rgb"], depth=view["images"]["depth"][:, :, 0],
                                intrinsics=np.asarray(view["intrinsics"]), pose_mat=np.asarray(view["pose_mat"]),
                                grasp_point=np.asarray(position, dtype=float),
                                plan_ee_position=np.asarray(plan[1], dtype=float),
                                plan_ee_quat_wxyz=np.asarray(plan[2], dtype=float),
                                object_position=np.asarray(det.position, dtype=float),
                                object_points=np.asarray(det.points, dtype=float), **state)
            self._log_only(f"[hand view] kept {path.name}")
        except Exception as exc:  # a record for later, never pick's failure
            if _out_of_time(exc):
                raise
            self._log_only(f"[hand view] not kept: {type(exc).__name__}: {exc}")

    @_spends("planning")
    def _plan_release(self, position: np.ndarray, grasp_quat: np.ndarray, offset: float, skip: tuple = (),
                      floor: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Like _plan_grasp, for letting go of the held object with the grasp point at `position`: the hand as at the
        grasp (`grasp_quat` the way round pick took it), turned about the vertical by the fewest degrees of
        PLACE_YAWS_DEG that the arm can reach, so the object comes down upright as it stood; from PREGRASP_M straight
        above, which the lift after the release retraces. Either way round about the approach would not do: about a
        grasp leaning 20 degrees, the other way round tilts the object 40 degrees. The object's bottom, `offset` below
        the grasp point, stays above the lowest height too, and so does its shape as pick saw it. `skip`: turns of
        PLACE_YAWS_DEG to leave out (one the robot side refused). `floor`: how low the hand and what it holds may go
        on the way down (_place_floor), else gripper_min_z.

        `position` is where the camera sees the place to let go; the plan is for where the arm's model has that point,
        this run's camera–arm offset (_camera_offset) taken off, as pick plans its grasps (_grasp_plan). Planned
        for `position` itself, with the offset taken off at the last moment, above the release
        point, only if the straight line to the shifted point planned (_aimed), checked against gripper_min_z and not
        the place's own floor; when it did not plan, the hand went down "as planned", the offset uncorrected, and
        nothing told. On the robot in two runs that was every one of nine places: each came down
        4-6 cm nearer the robot than the spot, the fingers on the plate's near rim, and the plate tipped up."""
        position = np.asarray(position, dtype=float) - np.append(self._camera_offset(), 0.0)
        q = np.asarray(grasp_quat, dtype=float)
        ee_grasp = Rotation.from_quat([q[1], q[2], q[3], q[0]]) * self._grasp_to_ee
        bottom = self._grasp_point + ee_grasp.inv().apply([0.0, 0.0, -offset])  # in the end-effector frame
        groups = [[Rotation.from_euler("z", np.radians(a)) * ee_grasp for a in yaws if a not in skip]
                  for yaws in PLACE_YAWS_DEG]
        groups = [g for g in groups if g]
        if not groups:
            return None
        return self._plan_reach(position, groups, np.array([0.0, 0.0, PREGRASP_M]), held=self._held_points(bottom),
                                min_z=floor)

    def _place_floor(self, top: float | None) -> float | None:
        """How low the held object and the gripper may go to let go over a target whose top under the object is `top`
        (as measured: _top_under, the 90th percentile of its points there): that top, as pick's floor follows the
        surface it picks from (_pick_floor), and no lower than the robot side's gripper_min_z_floor. None when the top
        or those limits are not known; then gripper_min_z holds. In one run, with that fixed 0.75 m (the table had
        been guessed at 0.74 m; it is 0.71-0.72 m) no place over the plate, 0.72-0.73 m up, had a plan."""
        floor_limit = getattr(self._env, "gripper_min_z_floor", None)
        if top is None or floor_limit is None or getattr(self._env, "gripper_min_z", None) is None:
            return None
        return max(float(floor_limit), float(top))

    @staticmethod
    def _shape_in_hand(points: np.ndarray, ee_pos: np.ndarray, ee_quat_wxyz: np.ndarray) -> np.ndarray | None:
        """The object's points as seen before the grasp (chassis frame), each also lowered to its bottom (the underside
        of a lying object is out of view), in the end-effector frame at the grasp: at most HELD_SHAPE_POINTS of them,
        spread out, from within HELD_SHAPE_MAX_M of its middle. None with too few points. On the robot,
        planned as one point under the hand, a 17 cm banana swung an end into the table on the way to the plate and the
        wrist locked."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(pts) < 3:
            return None
        bottom = float(np.percentile(pts[:, 2], 5))
        pts = pts[pts[:, 2] >= bottom]
        pts = pts[np.linalg.norm(pts[:, :2] - np.median(pts[:, :2], axis=0), axis=1) <= HELD_SHAPE_MAX_M]
        if len(pts) < 3:
            return None
        low = pts.copy()
        low[:, 2] = bottom
        q = np.asarray(ee_quat_wxyz, dtype=float)
        local = Rotation.from_quat([q[1], q[2], q[3], q[0]]).inv().apply(np.vstack([pts, low]) - np.asarray(ee_pos))
        chosen = [int(np.argmax(np.linalg.norm(local, axis=1)))]  # farthest-point sampling from the farthest out
        dist = np.linalg.norm(local - local[chosen[0]], axis=1)
        while len(chosen) < min(HELD_SHAPE_POINTS, len(local)) and float(dist.max()) > 1e-6:
            chosen.append(int(np.argmax(dist)))
            dist = np.minimum(dist, np.linalg.norm(local - local[chosen[-1]], axis=1))
        return local[chosen]

    def _held_points(self, bottom: np.ndarray) -> np.ndarray:
        """The held object's points the planners keep above the lowest height, in the end-effector frame: its bottom
        under the hand, and its shape as pick saw it when it has one."""
        bottom = np.asarray(bottom, dtype=float).reshape(1, 3)
        return bottom if self._held_shape is None else np.vstack([bottom, self._held_shape])

    @_spends("planning")
    def _plan_reach(self, position: np.ndarray, rot_groups: list[list[Rotation]], back: np.ndarray,
                    held: np.ndarray | None = None, min_z: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
        """(joints at the pose `back` from the target, end-effector position and quaternion_wxyz at the target, torso
        joints to lean to on the way or None) with the grasp point at `position`: a joint move there, then a straight
        line in. The end effector in one of the rotations of the first group with a safe way, the one that moves the arm
        least; with the torso as it is if it can, else as the reach map says the target asks (reach.CONFIGS, TORSO_OPTIONS
        around that; only with the working pose to get back to recorded); clear of what stands there on the way, or as
        low as it has to go if nothing else plans. None if nothing is reachable safely or the arm model does not match where
        the robot reports the hand (more than 2 cm). `held`: a held object's points in the end-effector frame."""
        self._arm_planner()
        self._clear_asked = {}  # what the robot's self-collision check said of this plan's arm poses (_cleared_by_the_robot)
        obs = self._env.get_observation()
        joints, ee = obs.get("robot_joint_pos"), obs.get("ee_pose_xyzw")
        if joints is None or ee is None:
            return None
        q_now = np.asarray(joints[:7], dtype=float)
        torso_now = obs.get("torso_joint_pos")
        world_t_torso = self._planner.world_t_torso(torso_now)
        off = float(np.linalg.norm(self._planner.kin.fk(q_now, world_t_torso)[:3, 3] - np.asarray(ee[:3])))
        self._measured.add("model_hand_m", off)
        if off > 0.02:  # said in the log (a release that did not plan, and nothing told why)
            self._log_only(f"[plan] no plan: the arm model has the hand {100 * off:.1f} cm from where the robot reports it"
                           f" (torso {np.round(np.asarray(torso_now, dtype=float), 3).tolist() if torso_now is not None else None})")
            return None
        q_home = self._home_joints if self._home_joints is not None else \
            np.asarray(self._env.cfg["live"]["pretask"][f"arm_{self._env.arm}"], dtype=float)
        torsos: list[np.ndarray | None] = [None]
        if torso_now is not None and self._home_joints is not None and self._home_torso is not None:
            for config in reach_map.configs_reaching(position, self._env.arm, margin=False)[:TORSO_OPTIONS]:
                torso = reach_map.torso_of(self._home_torso, config)
                if float(np.abs(torso - np.asarray(torso_now, dtype=float)).max()) > 0.03:
                    torsos.append(torso)
        heights, carried = self._seen_heights(), self._planner._carrying(held)
        # every torso option (in order), every group of orientations (in order), every orientation and way in: its targets
        stages = []
        for torso in torsos:
            tasks = []
            for group, rots in enumerate(rot_groups):
                for ee_rot in rots:
                    target = np.eye(4)
                    target[:3, :3] = ee_rot.as_matrix()
                    target[:3, 3] = np.asarray(position, dtype=float) - ee_rot.apply(self._grasp_point)
                    lift = target.copy()
                    lift[:3, 3] += [0.0, 0.0, LIFT_M]  # _lift goes straight up
                    for way, rank in self._ways_in(back, target, carried, heights):
                        pre = target.copy()
                        pre[:3, 3] += way
                        tasks.append((2 * group + rank, ee_rot, target, dict(
                            q_now=q_now, q_home=q_home, world_t_torso=world_t_torso, pre=pre, grasp=target, held=held,
                            torso_now=torso_now, torso=torso, torso_home=self._home_torso, lift=lift, min_z=min_z,
                            heights=heights)))
            stages.append((torso, world_t_torso if torso is None else self._planner.world_t_torso(torso), tasks))
        from activemoma.integrations.astribot import arm_planner

        pool = arm_planner.planner_pool(self._env.arm, self._env.cfg)
        if pool is not None:
            try:
                return self._reach_search(pool, stages, 2 * len(rot_groups), q_now, q_home)
            except Exception as exc:  # e.g. a worker died
                if _out_of_time(exc):  # the trial's time limit, while waiting on the workers
                    raise
                print(f"[plan] the planning workers failed ({type(exc).__name__}: {exc}); planning in this process")
                arm_planner.drop_pool(self._env.arm)
        return self._reach_search(None, stages, 2 * len(rot_groups), q_now, q_home)

    def _seen_heights(self):
        """What the arm keeps clear of on its way, as the head camera has seen it from where the base stands now
        (in one run 2-4 cm over the table, past another block; 10 cm over the table would not do for a bottle)."""
        return self._scene.heights_around(self._pose, ARM_CLEAR_M)

    @staticmethod
    def _ways_in(back: np.ndarray, target: np.ndarray, carried: np.ndarray, heights) -> list[tuple[np.ndarray, int]]:
        """Where a reach comes in from, as (offset from `target`, rank; the lower the rank the sooner tried): `back`, and
        first, when what stands around would reach above the hand and what it holds there, `back` made long enough to come
        in above that (PRE_SAG_M, PRE_RISE_MAX_M), for a way in that comes down at all (PRE_RISE_MIN_DOWN_M; a grasp from
        the side would go far off for it)."""
        at = target[:3, 3] + back + carried @ target[:3, :3].T
        short = heights.margin + PRE_SAG_M - heights.clearance(at)
        if short <= 0.0 or float(back[2]) < PRE_RISE_MIN_DOWN_M:
            return [(back, 1)]
        return [(back * (1.0 + min(short, PRE_RISE_MAX_M) / float(back[2])), 0), (back, 1)]

    @staticmethod
    def _better(best: tuple | None, q_pre: np.ndarray | None, ee_rot: Rotation, target: np.ndarray, torso,
                q_now: np.ndarray) -> tuple | None:
        """A plan for this orientation instead of `best` if it moves the arm less (the first of equals stays)."""
        if q_pre is None or (best is not None and np.abs(q_pre - q_now).max() >= np.abs(best[0] - q_now).max()):
            return best
        xyzw = ee_rot.as_quat()
        return q_pre, target[:3, 3], np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]]), torso

    def _reach_search(self, pool, stages: list, n_groups: int, q_now: np.ndarray, q_home: np.ndarray) -> tuple | None:
        """_plan_reach's answer: torso option after torso option, group of orientations after group, the first plan keeping
        the height over the platform, else, from the same results, the first keeping only the lowest height allowed (no
        second round of IK and lines: it doubled the time of a target out of reach). With the workers' `pool`, the
        quick reach checks of a torso option's orientations at once, then the seeds of every reachable one queued; the
        answers are taken in that order, the rest cancelled. (Queuing every torso option at once was no faster in an
        isolated benchmark, and its leftovers held up the next plan.)"""
        reach, jobs, answers = {}, {}, {}

        def answer(s: int, k: int, call: dict) -> tuple:
            if (s, k) not in answers:
                answers[(s, k)] = self._planner.pregrasp(**call) if pool is None else \
                    pool.collect(self._planner, jobs[(s, k)], q_now)
            return answers[(s, k)]

        try:
            for keeping_only_the_floor in (0, 1):
                for s, (torso, wt, tasks) in enumerate(stages):
                    if s not in reach:
                        checks = [(target, wt, [q_now, q_home]) for _, _, target, _ in tasks]
                        reach[s] = [self._planner.reachable(*c) for c in checks] if pool is None else pool.reachable_many(checks)
                        for k, (_, _, _, call) in enumerate(tasks):
                            if pool is not None and reach[s][k]:
                                jobs[(s, k)] = pool.submit_pregrasp(self._planner, call)
                    for group in range(n_groups):
                        found = []
                        for k, (g, ee_rot, target, call) in enumerate(tasks):
                            if g == group and reach[s][k]:
                                q_pre = answer(s, k, call)[keeping_only_the_floor]
                                if q_pre is not None:
                                    found.append((q_pre, ee_rot, target))
                        best = None
                        for q_pre, ee_rot, target in self._cleared_by_the_robot(found, torso, wt, q_now):
                            best = self._better(best, q_pre, ee_rot, target, torso, q_now)
                        if best is not None:
                            if keeping_only_the_floor:
                                self._log_only("[plan] no way keeps clear of what the camera saw standing there: going by "
                                               "the lowest height allowed")
                            return best
            tried, reached = sum(len(t) for _, _, t in stages), sum(int(np.sum(r)) for r in reach.values())
            # which check each solution failed, at the first pose the IK reached (computed here only on failure)
            first = next(((s, k) for s, (_, _, tasks) in enumerate(stages) for k in range(len(tasks))
                          if reach.get(s) is not None and reach[s][k]), None)
            why = ""
            if first is not None:
                with contextlib.suppress(Exception):
                    counts = self._planner.why_not(**stages[first[0]][2][first[1]][3])
                    why = "; " + ", ".join(f"{n} x {r}" for r, n in sorted(counts.items(), key=lambda c: -c[1]))
            self._log_only(f"[plan] no plan: {reached} of {tried} poses (torso options x hand turns x ways in) reached by "
                           f"the IK, none with a safe way{why}")
            self._plan_why = (f"the arm's model reaches {reached} of the {tried} hand poses tried; for them, " + why[2:]) \
                if why else (f"the arm's model reaches none of the {tried} hand poses tried" if not reached else "")
            return None
        finally:
            for futures in jobs.values():
                for job in futures:
                    job.cancel()

    def _cleared_by_the_robot(self, found: list[tuple], torso, world_t_torso: np.ndarray,
                              q_now: np.ndarray) -> list[tuple]:
        """Of the arm poses a reach could go by ((joints before the line in, the hand's rotation, the target)), the one
        the search would take (_better: the least move of the arm) that the robot's own self-collision check clears,
        both before the line in and at the target (the joints the line ends at, by the arm model from the first), as a
        list of that one; [] when it clears none. Asked of the robot side (self_clear), nothing moves, one pose of the
        reach at a time in the order the search would take them, with the torso the plan leans to (as it is when the
        plan keeps it). All of them where the robot side cannot be asked (the simulated robot) and when the asking
        fails.
        The robot's SDK has its own model of the body, and it is the one that lets a move with the torso go or not.
        In five runs a grasp or a release was planned with the upper arm in against the body; the lines down and up
        are not put to that check, so the arm got there; then each move to or from there with the torso was refused
        ("the arm cannot get over pink plate", twice from one stance and again from the same stance after another
        approach; "the arm could not get back to its working pose", four times, and the policy let the cube go on the
        table). Asked directly, the refused poses were not cleared at any distance; which poses those are
        depends on all of the arm's joints (the shoulder's second joint at -0.15, -0.5, -0.05 and -0.25 for four poses
        of those runs), so no bound on a joint tells it."""
        ask = getattr(self._env, "self_clear", None)
        if ask is None or not found:
            return found
        lean = torso if torso is not None else self._torso_now()
        known = self._clear_asked  # asked once for each pose of one plan (the search comes by them again in its second pass)

        def key(pose: tuple) -> tuple:
            q, t = pose
            return (tuple(np.round(np.asarray(q, dtype=float), 3).tolist()),
                    None if t is None else tuple(np.round(np.asarray(t, dtype=float), 3).tolist()))

        left_out = 0
        for one in sorted(found, key=lambda f: float(np.abs(f[0] - q_now).max())):  # stable: the first of equals first
            q_pre, _, target = one
            poses = [(q_pre, lean)]
            with contextlib.suppress(Exception):
                q_at, off, _turned = self._planner.kin.ik(target, world_t_torso, q_pre)
                if off <= 0.01:  # where the line ends; else not asked
                    poses.append((q_at, lean))
            new = [pose for pose in poses if key(pose) not in known]
            try:
                if new:
                    for pose, ok in zip(new, ask(new)):
                        known[key(pose)] = bool(ok)
            except Exception as exc:
                if _out_of_time(exc) or type(exc).__name__ == "RobotHalted":
                    raise
                self._log_only(f"[plan] the robot's self-collision check could not be asked ({type(exc).__name__}: {exc})")
                return found
            if all(known[key(pose)] for pose in poses):
                if left_out:
                    self._log_only(f"[plan] the robot's own self-collision check does not clear {left_out} arm pose(s) "
                                   "this reach would have gone by: the next one it clears")
                return [one]
            left_out += 1
        self._log_only(f"[plan] the robot's own self-collision check clears none of {len(found)} arm pose(s) for this "
                       "reach with this torso and turn of the hand")
        return []

    def _over_release(self, plan: tuple) -> None:
        """To above where place lets go: with the arm out where pick left it (and no lean of the torso planned), in a
        straight line when that line keeps the hand and what it holds clear;
        else the plan's joint move."""
        if plan[3] is None and self._held is not None and not self._at_home():
            pre = np.asarray(plan[1], dtype=float) + [0.0, 0.0, PREGRASP_M] if self._planner is None else \
                self._planner.kin.fk(plan[0], self._planner.world_t_torso(self._torso_now()))[:3, 3]
            if self._line_clear(pre, plan[2]):
                self._env.move_to_pose_blocking(pre, plan[2])
                self._arm_moved(position=pre)
                return
        self._to_pregrasp(plan)

    def _line_clear(self, position: np.ndarray, quat_wxyz: np.ndarray, coming_down: bool = False,
                    floor: float | None = None, why: list | None = None) -> bool:
        """Whether the straight end-effector line from where the hand is to this pose plans (as the robot side would)
        with the held object's points above the lowest height too (`floor`: a place's own, _place_floor; else
        gripper_min_z), and all clear of what stands there (coming_down: not that, it is to come close); False when that
        cannot be told. `why`: given, gets the reason when False (for the log)."""
        say = why.append if why is not None else (lambda _: None)
        try:
            self._arm_planner()
            obs = self._env.get_observation()
            joints = obs.get("robot_joint_pos")
            if joints is None:
                say("no word from the robot on its joints")
                return False
            q_now = np.asarray(joints[:7], dtype=float)
            wt = self._planner.world_t_torso(obs.get("torso_joint_pos"))
            held = self._held_in_ee(q_now, wt)
            carry = self._planner.points if held is None else np.vstack([self._planner.points, held])
            target = np.eye(4)
            q = np.asarray(quat_wxyz, dtype=float)
            target[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            target[:3, 3] = position
            heights = None if coming_down else self._seen_heights()
            if floor is None:
                return self._planner.line_ok(q_now, target, wt, carry, heights, why=why) is not None
            with self._planner._line_floor(floor):
                return self._planner.line_ok(q_now, target, wt, carry, heights, why=why) is not None
        except Exception as exc:  # the planner's own fault: the joint move as before
            if _out_of_time(exc):
                raise
            say(f"{type(exc).__name__}: {exc}")
            return False

    def _line_from_here(self, position: np.ndarray, quat_wxyz: np.ndarray, floor: float | None) -> bool | None:
        """Whether the straight end-effector line from where the arm and the torso are now, as the robot reports them, to
        this pose plans as the robot side plans it (sdk_arm.move_pose: no joint jump, no lower than `floor`, in the
        workspace, within max_move_s), with what the hand holds above that floor too; None when that cannot be told."""
        if "ee_frame" not in self._cfg():
            return None
        try:
            self._arm_planner()
            obs = self._env.get_observation()
            joints = obs.get("robot_joint_pos")
            if joints is None:
                return None
            q_now = np.asarray(joints[:7], dtype=float)
            wt = self._planner.world_t_torso(obs.get("torso_joint_pos"))
            held = self._held_in_ee(q_now, wt)
            carry = self._planner.points if held is None else np.vstack([self._planner.points, held])
            target = np.eye(4)
            q = np.asarray(quat_wxyz, dtype=float)
            target[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            target[:3, 3] = position
            why: list[str] = []
            with self._planner._line_floor(floor):
                ok = self._planner.line_ok(q_now, target, wt, carry, why=why) is not None
        except Exception as exc:  # the planner's own fault: the robot side decides, as before
            if _out_of_time(exc):
                raise
            return None
        if not ok:
            self._log_only(f"[plan] the way down from where the arm and the torso stopped does not plan: {'; '.join(why)}")
        return ok

    def _down_to(self, position: np.ndarray, quat_wxyz: np.ndarray, floor: float | None) -> None:
        """place's way down, a straight line, to the target's measured top when known (the robot side takes it no lower
        than gripper_min_z_floor)."""
        if floor is None:
            self._env.move_to_pose_blocking(position, quat_wxyz)
        else:
            self._env.move_to_pose_blocking(position, quat_wxyz, min_z=floor)
        self._arm_moved(position=position)

    def _to_pregrasp(self, plan: tuple) -> None:
        """The joint move of a _plan_reach plan, leaning the torso on the way when the plan says so."""
        if plan[3] is None:
            self._env.move_joints_blocking(plan[0])
            self._arm_moved(joints=plan[0])
        else:
            self._env.move_joints_blocking(plan[0], torso=plan[3])
            self._arm_moved(joints=plan[0], torso=plan[3])

    @staticmethod
    def _release_point(target: Detection, height: float, top: float | None, beyond: float, sideways: float,
                       offset: float) -> tuple[np.ndarray, np.ndarray]:
        """Where place lets go (the grasp point) and the middle of the target's visible part (xy)."""
        surface = float(top) if top is not None else float(np.percentile(target.points[:, 2], 95))
        centre = np.median(target.points[:, :2], axis=0)
        xy = centre + np.array([beyond, -sideways])  # beyond: away from the robot (+x); sideways: to its right (-y)
        return np.array([xy[0], xy[1], surface + height + offset]), centre  # offset holds for the grasp's orientation

    def _pick_floor(self, bottom: float) -> float | None:
        """How low the gripper may go for an object whose bottom is at `bottom`: GRIPPER_ABOVE_SURFACE_M above the surface
        it stands on, and no lower than gripper_min_z_floor. None without
        those limits (then gripper_min_z holds)."""
        floor_limit = getattr(self._env, "gripper_min_z_floor", None)
        if floor_limit is None or getattr(self._env, "gripper_min_z", None) is None:
            return None
        return max(float(floor_limit), float(bottom) + GRIPPER_ABOVE_SURFACE_M)

    def _clear_of_the_table(self, position: np.ndarray, quat_wxyz: np.ndarray, top: float,
                            floor: float | None = None) -> np.ndarray | None:
        """The grasp point, moved back along the grasp's approach until the gripper stays GRIPPER_MARGIN_M above the
        lowest height allowed (`floor`, a pick's own, else gripper_min_z); None if that leaves less than
        GRASP_MIN_DEPTH_M of the object (whose top is `top`) between the fingers."""
        points, min_z = getattr(self._env, "gripper_points", None), getattr(self._env, "gripper_min_z", None)
        min_z = min_z if floor is None else floor
        if points is None or min_z is None:
            return position
        ee_rot = self._ee_rotation(quat_wxyz)
        lowest = float(position[2] + ee_rot.apply(np.asarray(points) - self._grasp_point)[:, 2].min())
        need = min_z + GRIPPER_MARGIN_M - lowest
        if need <= 0:
            return position
        q = np.asarray(quat_wxyz, dtype=float)
        approach = Rotation.from_quat([q[1], q[2], q[3], q[0]]).apply([0.0, 0.0, 1.0])
        moved = np.asarray(position, dtype=float) - approach * need / max(-approach[2], 0.3)
        return moved if moved[2] <= top - GRASP_MIN_DEPTH_M else None

    def _gripper_holds(self) -> bool:
        """The gripper's reading says it closed on something (_gripper_width); False when that cannot be told."""
        width = self._gripper_width()
        return width is not None and width > 0.0

    def _lies_there_still(self, name: str, grasped_at: np.ndarray, others: list[np.ndarray]) -> bool | None:
        """After a grasp and its lift: whether the object still lies where it was grasped, as the view shows that place
        now; None when the view does not show the place (outside the image, or the robot's own arm in front of it).
        `others`: same-name objects seen before the grasp, which are not the one grasped."""
        seen = self._detections(name)
        half = max((float(_extent(d.points)[0]) / 2 for d in seen if len(d.points) >= 3), default=0.0)
        paired = _pair([d.position for d in seen], others, half)
        if any(np.linalg.norm(d.position[:2] - grasped_at[:2]) < STAYED_M and d.position[2] < grasped_at[2] + STAYED_Z_M
               and i not in paired for i, d in enumerate(seen)):
            return True
        view = self._view()
        if not self._in_image(view, grasped_at):
            return None
        own = self._self_mask(view)
        if own is not None:
            k, cam = np.asarray(view["intrinsics"]), np.asarray(view["pose_mat"], dtype=float)
            c = (np.asarray(grasped_at, dtype=float)[:3] - cam[:3, 3]) @ cam[:3, :3]
            u, v = int(round(k[0, 0] * c[0] / c[2] + k[0, 2])), int(round(k[1, 1] * c[1] / c[2] + k[1, 2]))
            if own[min(max(v, 0), own.shape[0] - 1), min(max(u, 0), own.shape[1] - 1)]:
                return None
        return False

    def _holding(self, name: str, grasped_at: np.ndarray, others: list[np.ndarray], across: float | None = None) -> bool:
        """After the lift, whether the gripper holds the object. Two things measure it: how wide what stands between the
        fingers is (the gripper's reading, _gripper_width), and whether the object still lies where it was grasped (the
        camera).
        Closed on nothing: not held. Closed on something as wide as the object is across the fingers (`across`, from its
        depth points) rather than on nothing, nearer that width than none: held, the two measurements agreeing, and the
        arm stays where it lifted it. Closed on something
        thinner (a soft or thin thing pressed flat, or something else than the object: a wad of tissue, a
        plate's rim): the camera says, the object held when it no longer lies where it was; with the hand in the way of
        that place it is moved aside, as place does to see a landing. Where no view shows the place, it is taken as
        held: the fingers are on something, and opening them would drop it.
        Without a reading (back at the working pose): by the view alone. Leaving out
        detections near the hand instead also left out an object still on the table 10 cm below the lifted hand, so
        every missed grasp read as holding."""
        width = self._gripper_width()
        if width is None:
            return self._lies_there_still(name, grasped_at, others) is not True
        if width == 0.0:
            return False
        if across is None or width > across / 2:
            return True
        self._log_only(f"[pick] the gripper closed on something {width * 100:.1f} cm wide, {name} being {across * 100:.1f} cm "
                       f"across the fingers: whether it still lies where it was, by the camera")
        there = self._lies_there_still(name, grasped_at, others)
        if there is None and self._hand_aside():
            there = self._lies_there_still(name, grasped_at, others)
        self._log_only(f"[pick] {name} " + ("still lies where it was: not held" if there else
                                            "no longer lies where it was: held" if there is False else
                                            "is not in view where it was, the arm in the way: taken as held"))
        return there is not True

    # ------------------------------------------------------------------ the tools
    @_skill
    def go_to(self, room: str) -> tuple[float, float, float]:
        """This robot works in one room: the base is in it already, and stays. Said plainly, so that the policy does not
        take it for a move to another spot (once: "reposition the robot to the lab's central free spot", and it went
        on as though it had moved). Driving back to where the run started, as the
        simulator's go_to drives to a room's open spot even from inside it, the robot once went from the table
        to the start and back, again and again."""
        name = self._room(room)
        self._say(f"[go_to] already in {name}, the only room: the base did not move")
        return tuple(float(v) for v in self._pose)

    @_skill
    def search(self, object_name: str, room: str, other_than: list | None = None) -> np.ndarray:
        name = self._room(room)
        if self._held is not None and object_name == self._held[0]:
            return self._in_hand("search", object_name)
        if other_than is not None and np.size(other_than) == 0:  # [] for none (refused on the robot otherwise)
            other_than = None
        line = None
        with self._passing_over(object_name, other_than):
            # once the task was seen done, what place put down, where it lies, as for find (_placed_when_done): the run
            # knows where it is, and the base does not set off to look for it (both trial runs: the search asked
            # for after find had failed went off towards another table top, both cubes on the plate behind it)
            det, seen = self._placed_when_done(object_name) if other_than is None else (None, [])
            looked, how, spots = False, "", int(det is not None)
            if det is None and other_than is None:  # as find: what the run put down, out of view, from its record
                det = self._placed_out_of_view(object_name)
                how, spots = ("placed", 1) if det is not None else ("", 0)
            while det is None:  # spot after spot until the object is in view, as the simulator's search (SEARCH_SPOTS)
                spots += 1
                self._untold.pop(object_name, None)  # what this spot's look cannot tell
                det, seen, looked, how = (None, [], False, "") if line is None else self._look_from_nearer(object_name, line)
                later = False  # the look around from this spot left for after a look from nearer
                if det is None:
                    # with a spot left to go to, what the view shows by that name and cannot tell is gone nearer to
                    # before the head turns (_look_or_recall, untold_first; _nearer)
                    det, seen, looked, how = self._look_or_recall(
                        "search", object_name, untold_first=spots < SEARCH_SPOTS)
                    later = det is None and not looked and bool(self._untold.get(object_name))
                    if det is None and other_than is None:
                        det, _ = self._placed_when_done(object_name, seen)
                if det is None and looked:
                    self._note_look(object_name)  # the table tops this spot's look around showed from near
                # Where the run saw it, out of view from here (the look's answer from memory): the base goes that way
                # for a look that shows it, as the simulator's search goes on until the object is in view; from memory
                # when it cannot go, or its spots are used up. Asked again after the policy had asked for the purple
                # cube in one run, the student went for the cube when search answered with it in view; told
                # only that it had been seen earlier, 0.57 m from the green cube it could not get to, it searched for the
                # plate "to obtain a new viewpoint" and then for the green cube again.
                if det is not None and how == "elsewhere" and not det.rough and spots < SEARCH_SPOTS:
                    line = self._nearer(object_name, name, towards=self._to_world(det.position))
                    if line is not None:
                        det, how = None, ""
                        continue
                if det is not None or spots >= SEARCH_SPOTS:
                    break
                line = self._nearer(object_name, name)
                if line is None and later:  # no nearer to it: the look around from here after all
                    det, seen, looked, how = self._look_or_recall("search", object_name)
                    if det is None and other_than is None:
                        det, _ = self._placed_when_done(object_name, seen)
                    if det is None and looked:
                        self._note_look(object_name)
                if line is None:
                    break
        if det is None:
            turned = (", looking ahead, left and right" + (f", also with the head {self._looked_up}" if self._looked_up else "")
                      if looked else "")
            # from one spot as before; from more, as the simulator's search says it
            where = f"in {name} from where the robot stands{turned}" if spots == 1 else f"from any of {spots} spots in {name}"
            if any(d.put is not None for d in seen):  # as find: what is seen is what place put down, said first
                raise SkillFailure(f"search: {object_name} in view only {self._placed_in_view(seen)}, where place put it; "
                                   f"no other {object_name} seen {where}"
                                   f"{self._other_than_note(object_name, other_than)}{self._seen_so_far_note(object_name)}")
            only = " (this robot searches only what it sees from here)" if spots == 1 else ""
            raise SkillFailure(f"search: {object_name} not seen {where}{only}"
                               f"{self._other_than_note(object_name, other_than)}{self._seen_so_far_note(object_name)}")
        if how:
            return self._recall_report("search", object_name, det, how)
        self._remember(object_name, det)
        pos = self._pos[object_name]
        self._say(f"[search] {object_name} {self._located(det)}{self._odd_size_note(object_name, det)}, seen from spot "
                  f"{spots} of {spots} in {name}{self._seen_report(object_name, det, seen, other_than)}")
        return pos

    def _look_from_nearer(self, name: str, line: tuple) -> tuple[Detection | None, list[Detection], bool, str]:
        """search's first look from a spot it went nearer to: the camera on where along the line of that sighting the
        thing can be (_looks_along: next to what it stands on, steeply below the camera, not at the marker far along
        it), and what the views there show of `name`. As _look_or_recall returns."""
        seen_from, eye_z, marker = line
        # a table top gone up to (no sighting, seen_from None): the camera on the point of it gone towards
        for point in ([np.asarray(marker, dtype=float)] if seen_from is None else self._looks_along(seen_from, eye_z, marker)):
            try:
                self._look_at(point)
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if _out_of_time(exc):
                    raise
                self._log_only(f"[search] the head could not turn to where {name} may be: {exc}")
                break
            seen = self._detections(name)
            det, seen, _ = self._look_again(name, self._pick_open(name, seen), seen, self._pick_open)
            if det is not None:
                return det, seen, True, ""
        return None, [], True, ""

    def _nearer(self, name: str, room: str, towards: np.ndarray | None = None) -> tuple | None:
        """search's next spot, one stretch of the way there as approach goes towards a thing known only by its direction
        (_drive_up: as far as the way is free and seen, the camera on it for where the base ends):
        `towards` (episode frame) when given, where a view of this run showed `name`, now out of view (the base turned
        that way counts as gone there, a look from it following); else
        nearer to what its look saw by `name` with no depth on it and could not tell (_untold; of several, the one SAM3
        scored best); with no such sighting, up to the nearest part of a table top the scene map holds that its looks
        for `name` have not shown from near (_table_to_look_at): small things are not told, often not found at all,
        from across a room, and what they stand on is seen from there (in one run, nothing by "green cube"
        from 5 m, three calls long, the base never moved; the training simulator's search goes from spot to spot
        whatever the first shows).
        Returns the line of that sighting (where the camera stood, episode xy, how high, and its marker), or (None, None,
        the table top's point), when the base went, for the look from there (_look_from_nearer); else None. It stays
        where the way to a sighting is not free or not seen clear (logged), and when no table top is left to look at.
        With something in the gripper it goes as approach goes with it (_drive_up's carry: a short stretch with the arm
        out, the arm back at its working pose first for a longer one). Staying, with search looking
        only from where the robot stood, failed: one run picked the yellow cube up at the counter before it had
        seen the plate from near, two searches for the plate turned the head on the spot, the plate on the table beside
        it out of their views, and the policy let the cube go where the hand was. The simulator's search goes from
        spot to spot whatever is held.
        A base that stopped along the stretch is search's failure, as it is approach's."""
        carry = self._held is not None and not self._at_home()  # as approach sets off with something held
        untold = None if towards is not None else self._untold.get(name)
        if towards is not None:
            where, eye = np.asarray(towards, dtype=float), None
            self._log_only(f"[search] {name} not in view from here; this run saw it {self._bearing(self._to_base(where))}, "
                           f"{self._base_distance(self._to_base(where)):.2f} m off: that way, for a look at it from there")
        elif untold:
            where, score, pixels, eye = max(untold, key=lambda e: (e[1], e[2]))
            self._log_only(f"[search] {name} not seen from here; SAM3's {name} {self._bearing(self._to_base(where))} "
                           f"(score {score:.2f}, on {pixels} pixels) not told from here: nearer to it, for a look from there")
        else:
            where, eye = None, None
            for _ in range(len(self._scene.surfaces()) + 1):  # each turn rules one table top out: no more than there are
                where = self._table_to_look_at(name)
                if where is None or self._scene.line_free(self._pose[:2], where[:2], known_only=False) > STANCE_TOL_M:
                    break
                # as near to it as the base gets (the straight way to it ends here): not this one again
                self._gone_up_to.setdefault(name, []).append(where)
                where = None
            if where is None:
                return None
            self._log_only(f"[search] {name} not seen from here: up to the table top "
                           f"{self._bearing(self._to_base(where))}, {self._base_distance(self._to_base(where)):.2f} m "
                           "off, for a look at it from there")
        before = self._pose.copy()
        try:
            self._drive_up(name, 0.0, 0.0, None, STANDOFF_DEFAULT_M, 0.0, carry, towards=where)
        except SkillFailure as exc:
            if float(np.linalg.norm(self._pose[:2] - before[:2])) > STANCE_TOL_M:  # stopped somewhere along the stretch
                raise SkillFailure(f"search: on the way to another spot in {room}: "
                                   f"{str(exc).removeprefix('approach: ')}") from None
            self._log_only(f"[search] no nearer to it: {exc}")
        went = float(np.linalg.norm(self._pose[:2] - before[:2]))
        turned = towards is not None and abs(nav.wrap(float(self._pose[2] - before[2]))) > STANCE_TOL_RAD
        if went <= STANCE_TOL_M and not turned:
            if not untold and towards is None:  # the way there was free and the base stayed all the same: not this table top again
                self._gone_up_to.setdefault(name, []).append(where)
            return None
        self._log_only(f"[search] the base went {went:.2f} m that way" if went > STANCE_TOL_M else "[search] the base turned that way")
        if untold:
            return (before[:2] if eye is None else np.asarray(eye, dtype=float)[:2]), \
                (None if eye is None else float(eye[2])), where
        return None, None, where

    def _note_look(self, name: str) -> None:
        """search's look around for `name` from where the robot stands, kept for _looked_over: where the camera is, the
        way the base faces, half the angle the look turned over (LOOK_PANS_RAD and half the image's width), and how far
        below level the upper edge of the view lies with the head lowered as in the working posture (the camera's pitch
        now, less how far the head is from that tilt, less half the image's height)."""
        try:
            view = self._view()
            k, cam = np.asarray(view["intrinsics"], dtype=float), np.asarray(view["pose_mat"], dtype=float)
            rows, cols = (int(n) for n in np.asarray(view["images"]["rgb"]).shape[:2])
        except (SkillFailure, KeyError, TypeError, ValueError):
            return
        head = self._head_now()
        down = (((getattr(self._env, "cfg", None) or {}).get("live") or {}).get("pretask") or {}).get("head")
        if head is None or down is None:
            return
        axis, eye = cam[:3, 2], self._to_world(cam[:3, 3])
        pitch = float(np.arctan2(-axis[2], np.hypot(axis[0], axis[1]))) + (float(down[1]) - float(head[1]))
        edge = pitch - float(np.arctan(rows / 2 / k[1, 1]))
        widest = max(abs(a) for a in LOOK_PANS_RAD) + float(np.arctan(cols / 2 / k[0, 0]))
        self._looked_from.setdefault(name, []).append((eye, float(self._pose[2]), widest, edge))

    def _looked_over(self, name: str, xy: np.ndarray, z: float) -> np.ndarray:
        """Which of these points of a table top at height `z` (episode xy) one of search's looks for `name` showed from
        near (_note_look): within the angle the look turned over, and no farther from the camera than the head lowered
        as in the working posture shows a top that high (where the upper edge of that view meets it: from the camera's
        height above the top and that edge's slope, about 1.5 m for a table 0.6 m under the camera). From farther off
        the raised head shows the top as well, but not what small thing lies on it."""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))[:, :2]
        seen = np.zeros(len(xy), bool)
        for eye, yaw, widest, edge in self._looked_from.get(name, []):
            drop = float(eye[2]) - float(z)
            if drop <= 0.0 or edge <= 0.0:  # a top above the camera, or a view up to the level: not told
                continue
            off = xy - eye[:2]
            turn = np.abs((np.arctan2(off[:, 1], off[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            seen |= (np.hypot(off[:, 0], off[:, 1]) <= drop / np.tan(edge)) & (turn <= widest)
        return seen

    def _table_to_look_at(self, name: str) -> np.ndarray | None:
        """Where search goes up to next for `name`: of the scene map's table tops (SceneMap.surfaces), leaving out those
        it could get no nearer to (_gone_up_to: a point of one within two cells) and the parts its looks have shown from
        near (_looked_over), the cell nearest to the base; its middle at the top's height (episode xyz). None when
        nothing is left."""
        gone, best = self._gone_up_to.get(name, []), None
        for surface in self._scene.surfaces():
            xy = np.asarray(surface["xy"], dtype=float)
            if any(float(np.min(np.linalg.norm(xy - p[:2], axis=1))) <= 2 * self._scene.cell for p in gone):
                continue
            left = xy[~self._looked_over(name, xy, float(surface["z"]))]
            if not len(left):
                continue
            off = np.linalg.norm(left - self._pose[:2], axis=1)
            k = int(np.argmin(off))
            if best is None or float(off[k]) < best[0]:
                best = (float(off[k]), np.array([left[k, 0], left[k, 1], float(surface["z"])]))
        return None if best is None else best[1]

    def _look_or_recall(self, skill: str, name: str, untold_first: bool = False
                        ) -> tuple[Detection | None, list[Detection], bool, str]:
        """find's and search's look. With the arm out of its working pose and `name` remembered: what the camera shows
        of it now, unless the arm may hide it, else where it was last seen (_seen_or_remembered), without looking around.
        Otherwise the current view (with no depth on it, a look at it where that can measure it: _look_again); when it
        does not show `name`, what was seen from another spot before, and only
        without that the look around (_look_around). Returns the detection, all those seen now, whether the head turned,
        and how it was found: "" (in view), "hidden" (where it was last seen, the arm in the way) or "elsewhere".
        Something seen before (where it was found last, or in a kept view) out of the current view: first the camera on
        that place, the head left there when it shows it. When the look around does not show it either: where any view of this
        run showed it (_seen_elsewhere with every: see the constants' comment), "elsewhere" as well.
        `untold_first`: with something by that name in the current view that the VLM cannot tell from here (_untold),
        no look around: turning the head shows other places from as far off, and only a look from nearer tells this
        one."""
        if not self._at_home() and self._remembered(name) is not None:
            seen = self._detections(name)
            det, seen, looked = self._look_again(name, self._pick_detection(name, seen), seen, self._pick_detection)
            det, recalled = self._seen_or_remembered(name, det)
            how = "hidden" if recalled else ""
            # The arm hides what lies in the image behind it. Where it was last seen outside the image, the camera is
            # not on it at all: elsewhere, and search goes that way for a look that shows it, as it does from the
            # working pose. In one run (a pear taken at the small table for the pink plate on the counter
            # behind the robot): search answered "where it was last seen; the arm ... may hide it" from 1.36 m off
            # and the base stayed; asked again, it looked round and went up to a table top, 54 s.
            if recalled and not det.rough:
                try:
                    if not self._in_image(self._view(), det.position):
                        how = "elsewhere"
                except (SkillFailure, KeyError, TypeError):  # no view to tell by: as before
                    pass
            return det, ([] if recalled else seen), looked, how
        # what an earlier view could not tell is that view's: only what this one leaves untold counts below (ee73b11
        # read whatever any earlier look had left, and a find at the table then failed without turning the head)
        self._untold.pop(name, None)
        seen = self._detections(name)
        det, seen, looked = self._look_again(name, self._pick_open(name, seen), seen, self._pick_open)
        if det is not None:
            return det, seen, looked, ""
        untold_here = bool(self._untold.get(name))
        placed = [d for d in seen if d.put is not None]  # said when nothing else is found
        elsewhere = self._seen_elsewhere(name, [])
        if not elsewhere:
            # nor in the views looked through for it so far: the run's other views, before the head turns, SAM3 asked
            # of no more of them than a look around takes (the pans, and three at the other height). In that run,
            # holding the pear, find looked ahead, left and right, raised, 28 s and 18 SAM3 requests, and then
            # found the pink plate in the run's first view, 1.36 m behind the robot where no turn of the head shows it.
            elsewhere = self._seen_elsewhere(name, [], every=True, most=len(LOOK_PANS_RAD) + 3)
        place = self._pos.get(name)
        if place is None and elsewhere:
            place = self._to_world(elsewhere[0].position)
        turned = False
        for aim in [] if place is None else self._line_looks(name) if name in self._rough and name in self._pos else [place]:
            if not self._look_at(aim):
                continue
            turned = True
            seen = self._detections(name)
            det, seen, _ = self._look_again(name, self._pick_open(name, seen), seen, self._pick_open)
            if det is not None:
                return det, seen, True, ""
        if turned:
            elsewhere = self._seen_elsewhere(name, [])  # not what the view on that place just showed not to be there
        if elsewhere:
            return elsewhere[0], [], False, "elsewhere"
        if untold_first and untold_here and not turned:  # with the head turned to a remembered place: the look around, which faces the front again
            self._log_only(f"[{skill}] something by the name of {name} in view that is not told from here: no look "
                           f"around from here, a look at it from nearer first")
            return None, seen, False, ""
        # A look around answers "is it in view from here": it holds while the base stands where it stood, the arm is
        # where it was and nothing was taken up or put down; turning the head does not change it. Asked again for the
        # same thing from there, the same answer, without the six views (a find that missed, then search, looked
        # round twice from one spot before going anywhere: four runs, about 150 s in all)
        head = self._head_now()  # how the head is held when the look begins: what it then takes in (_other_tilt)
        stamp = (tuple(np.round(self._pose, 3).tolist()), self._at_home(), None if self._held is None else self._held[0],
                 tuple(tuple(np.round(np.asarray(o, dtype=float)[:2], 2).tolist()) for o in self._other_than),
                 len(self._placements), None if head is None else round(float(head[1]) / self._measured.priors["head_rad"]))
        before = self._looked_round.get(name)
        if before is not None and before[0] == stamp:
            self._looked_up = before[1]
            self._log_only(f"[{skill}] {name}: the look around from here showed none, and nothing has moved since: not again")
            return None, (placed if placed else seen), True, ""
        det, seen, looked = self._look_around(skill, name, skip_first=True)
        if det is None and placed and not any(d.put is not None for d in seen):
            seen = placed
        if det is None:
            # not in view whichever way the head looks from here: what any view of this run showed by that name
            earlier = self._seen_elsewhere(name, [], every=True)
            if earlier:
                return earlier[0], [], looked, "elsewhere"
            if looked:
                self._looked_round[name] = (stamp, self._looked_up)
        return det, seen, looked, ""

    def _placed_when_done(self, name: str, seen: list[Detection] | None = None) -> tuple[Detection | None, list[Detection]]:
        """find's one found once the task was seen done: `name` where place put it, as a view shows it (`seen`: what a
        look around saw; else the view now, and from the working pose if the arm is in the way), with all that view
        shows by that name; (None, []) when the last place did not see the task done, something was picked since, place
        put down nothing by that name, or no view shows it there. Shown with depth on it, it is where it is measured
        now; shown with none, where place measured its landing (Detection.put: which object it is the run knows by
        what the robot did, _known_by_doing).
        Otherwise find does not offer what place put down (_pick_open: mid-task the policy
        picked such a one up again), and with the task done that sent it looking around for another: in one run
        three finds and 80 s after the last place. Asked then with the placed cube reported as found, the policy
        checked each cube once and called done (the run's own requests replayed);
        told what the run had seen and placed in a failure, or in its lessons, it went on checking. With other_than,
        find looks for another one as before."""
        if not self._task_done_seen or not any(placed == name for placed, _, _ in self._placements):
            return None, []

        def shown(seen: list[Detection]) -> Detection | None:
            there = [d for d in seen if d.placed_in and d.put is not None]
            if not there:
                return None
            d = next((d for d in there if not d.rough), there[0])
            if not d.rough:
                return d
            at = self._to_base(d.put)  # no depth on it in this view: where place measured its landing
            return Detection(at, at[None, :], d.mask, d.score, placed_in=d.placed_in, put=d.put)

        if seen is not None:
            return shown(seen), seen
        for from_home in (False, True):
            if from_home and (self._held is not None or self._at_home() or not self._go_home()):
                break
            seen = self._detections(name)
            det = shown(seen)
            if det is not None:
                return det, seen
        return None, []

    def _placed_out_of_view(self, name: str) -> Detection | None:
        """find's and search's answer, once the task was seen done, for a thing this run put down that the camera is not
        on: where place measured its landing (which object it is and where, the run knows by what the robot did:
        _known_by_doing). None before the task was seen done, with nothing put down by that name, and when where it
        was put lies inside the image (then the view tells: _placed_when_done).
        The run's memory before a look. In one run, four things on two plates
        on two table tops, the task reported done; the policy went back to check each, and find for the banana it had
        put on the plate on the other table looked ahead, left, right and raised for 60 s and said "not seen"; it did
        not call done. Its request sent again with this answer: it checked the next thing.
        """
        if not self._task_done_seen:
            return None
        try:
            now = self._view()
        except SkillFailure:
            return None
        for held, target, at in reversed(self._placements):
            if held != name:
                continue
            base = self._to_base(at)
            try:
                if self._in_image(now, base):
                    return None
            except (KeyError, TypeError):
                return None
            return Detection(base, base[None, :], np.zeros((2, 2), bool), 0.0, placed_in=target, put=at)
        return None

    def _recall_report(self, skill: str, name: str, det: Detection, how: str) -> np.ndarray:
        """find's or search's answer from memory (_look_or_recall): `how` "hidden" (the arm in the way, where it was last
        seen), "elsewhere" (seen from another spot before, not in view from here) or "placed" (what this run put down,
        out of view: _placed_out_of_view)."""
        if how == "placed":
            pos = self._to_world(det.position)
            self._say(f"[{skill}] {name} at {self._where(pos, False)}, {self._base_distance(det.position):.2f} m from the "
                      f"base: where place put it, not in view from here, in {det.placed_in}, where an object was placed "
                      f"earlier{self._seen_so_far_note(name)}")
            return pos
        if how == "elsewhere":
            self._remember(name, det)
            why = "seen earlier from another spot, not in view from here"
        else:
            holding = f", holding {self._held[0]}" if self._held is not None else ""
            why = f"where it was last seen; the arm (out of its working pose{holding}) may hide it from the camera now"
        pos = self._pos[name]
        if name in self._rough:
            self._say(f"[{skill}] {name} {self._bearing(det.position)}, its distance not measured yet: {why}")
        else:
            called = "; the camera's description of it: \"" + det.doubt.rstrip(".") + "\"" if det.doubt else ""
            self._say(f"[{skill}] {name} at {self._where(pos, False)}{self._size_note(name)}, "
                      f"{self._base_distance(det.position):.2f} m from the base: {why}{self._near_note(name, det.position)}"
                      f"{called}")
        return pos

    @_skill
    def find(self, object_name: str, other_than: list | None = None) -> np.ndarray:
        if self._held is not None and object_name == self._held[0]:
            return self._in_hand("find", object_name)
        if other_than is not None and np.size(other_than) == 0:  # [] for none (refused on the robot otherwise)
            other_than = None
        with self._passing_over(object_name, other_than):
            det, seen = self._placed_when_done(object_name) if other_than is None else (None, [])
            looked, how = False, ""
            if det is None and other_than is None:  # the task seen done: what the run put down, out of view, from its record
                det = self._placed_out_of_view(object_name)
                how = "placed" if det is not None else ""
            if det is None:
                # as search: with something by that name in view that is not told from here the head does not turn
                # (find cannot go nearer: search and approach do)
                det, seen, looked, how = self._look_or_recall("find", object_name, untold_first=True)
                if det is None and other_than is None:  # the task seen done: what place put down, as that look showed it
                    det, _ = self._placed_when_done(object_name, seen)
        if det is not None and how:
            return self._recall_report("find", object_name, det, how)
        if det is None:
            passed = " (other than the ones passed over)" if other_than is not None else ""
            # not "during a full turn" as in the simulator: on this robot find turns only the head
            how = (", looking ahead, left and right" + (f", also with the head {self._looked_up}" if self._looked_up else "")
                   if looked else "")
            if any(d.put is not None for d in seen):  # as the training simulator's find, it does not offer those (_pick_open)
                # what it sees said first (the 8B in the simulated room: told "not seen ..., but in blue plate,
                # where place put one", it looked for its two placed cubes again and again till its calls ran out)
                raise SkillFailure(f"find: {object_name} in view only {self._placed_in_view(seen)}, where place put it; no "
                                   f"other {object_name} seen from where the robot stands{how}{passed}"
                                   f"{self._other_than_note(object_name, other_than)}{self._seen_so_far_note(object_name)}")
            raise SkillFailure(f"find: {object_name} not seen from where the robot stands{how}{passed}; the robot does "
                               f"not turn on the spot, so another object's stance may show it"
                               f"{self._other_than_note(object_name, other_than)}{self._seen_so_far_note(object_name)}")
        self._remember(object_name, det)
        pos = self._pos[object_name]
        self._say(f"[find] {object_name} {self._located(det)}{self._odd_size_note(object_name, det)}"
                  f"{self._seen_report(object_name, det, seen, other_than)}")
        return pos

    @_skill
    def approach(self, object_name: str, distance: float = 0.65, angle: float = 0.0, support: str | None = None,
                 standoff: float = 0.3, shift: float = 0.0, other_than: list | None = None) -> tuple[float, float, float]:
        if self._held is not None and object_name == self._held[0]:  # once it drove off to look for it
            raise SkillFailure(f"approach: {object_name} is in the gripper (held since pick); approach where it goes")
        if other_than is not None and np.size(other_than) == 0:  # [] for none, as find takes it
            other_than = None
        # other_than as find takes it: the positions of objects by this name not meant (in a simulated trial, told that
        # three tables were in view, the policy called approach("table", other_than=[the two not meant and another]),
        # refused then as an unknown argument)
        with self._passing_over(object_name, other_than):
            return self._approach(object_name, distance, angle, support, standoff, shift)

    def _approach(self, object_name: str, distance: float, angle: float, support: str | None, standoff: float,
                  shift: float) -> tuple[float, float, float]:
        # the base and the arm stay when place can let go over the target from here, unless the policy asks for another
        # stance (in one run, asked for shifts of -0.5 and 0.8 and a standoff of 0.5, it stayed every time)
        plain = abs(float(shift)) < 1e-6 and abs(float(angle)) < 1e-6 and float(standoff) <= 0.3 + 1e-6
        if self._held is not None and plain:
            target = self._release_within_reach(object_name)
            if target is not None:
                self._remember(object_name, target)
                self._say(f"[approach] base stays where it is: {object_name} is within the arm's reach from here, "
                          f"{self._base_distance(target.position):.2f} m from the base{self._room_note(object_name)}")
                return tuple(float(v) for v in self._pose)
        carry = self._held is not None and not self._at_home()  # the drive takes the arm back only for a long leg
        if not carry and not self._at_home() and not self._go_home():  # out where pick left it: back clear of the view
            raise SkillFailure("approach: the arm could not get back to its working pose clear of the table; the base "
                               "stays put")
        self._drove = False
        try:
            pose = self._drive_up(object_name, distance, angle, support, standoff, shift, carry)
        except Exception as exc:
            # The robot stays in the working posture when the base did not move
            if not _out_of_time(exc):  # past the trial's time limit no more commands
                self._face_front_after()
            raise
        self._look_over_work()
        try:
            self._face_front()  # when the base stayed with the head turned towards the object
        except (RuntimeError, ValueError, TimeoutError) as exc:
            if _out_of_time(exc):
                raise
            raise SkillFailure(f"approach: the head could not turn back to the front: {exc}") from None
        return pose

    def _look_over_work(self) -> None:
        """Arrived where the arm is to work, with the arm out of the view: the head to either side of the front
        (LOOK_PANS_RAD, the camera's field of view apart) and each view kept (spatial memory), so that what lies about the
        work area besides what was approached is known before the arm works there. Only logged when the head
        cannot turn."""
        if not self._at_home() or not self._can_turn_head():
            return
        for offset in LOOK_PANS_RAD:
            try:
                self._turn_head(self._front_pan() + offset)
                self._keep_view(self._view())
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if _out_of_time(exc):
                    raise
                self._log_only(f"[approach] could not look over the work area: {exc}")
                return

    def _drive_up(self, object_name: str, distance: float, angle: float, support: str | None, standoff: float,
                  shift: float, carry: bool = False, towards: np.ndarray | None = None) -> tuple[float, float, float]:
        """approach's way to its stance: a stance from which the arm
        reaches the object (navigation.plan_stance, the reach map) with the base clear of what the scene map holds,
        the cheapest to get to; driven in straight segments along the scene map's way, a stretch not seen yet looked
        at before it is driven, the camera on the object for each drive; after every segment the object, the stance
        and the way again from the new view. An object on the floor, or the support named itself: the base `distance`
        from it, facing it. shift and standoff, as the policy asks, move the stance that way (soft).
        With `towards` (an episode-frame point; search's next spot, _nearer): one such segment that way and no more, as
        towards a thing known only by its direction, with the same looks and checks; nothing is remembered under
        `object_name`, no posture is taken for it and nothing is said."""
        from_memory = towards is None and object_name in self._pos
        # seen just now, it has had its look again there
        obj = np.asarray(towards, dtype=float) if towards is not None else self._approach_target(object_name)
        is_support = support is not None and object_name.strip().lower() == str(support).strip().lower()
        if from_memory and object_name in self._rough:  # only its direction: as the view shows it now, approach needs its distance
            seen = self._detections(object_name)
            det = self._pick_detection(object_name, seen)
            if det is None or not self._on_its_way(object_name, det):  # out of view from here: the camera onto that way first
                try:
                    if self._look_at(obj):
                        seen = self._detections(object_name)
                        det = self._pick_detection(object_name, seen)
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    if _out_of_time(exc):
                        raise
            if det is not None and self._on_its_way(object_name, det):
                self._remember(object_name, self._look_again(object_name, det, seen, self._pick_detection)[0])
                obj = self._pos[object_name]
        seen_here = not from_memory  # whether this call has seen it from where the base stands now (the end's check)
        start = self._pose[:2].copy()  # for the report of a way towards something not measured yet

        def aim() -> tuple[str, float]:
            """What the stance is for, by what has been measured of the object: seen only from afar (its direction), that
            way until the depth camera measures it ("toward", no distance guessed); standing on something, for the arm to
            reach it; else `distance` from it."""
            if towards is not None or object_name in self._rough:
                return "toward", 0.0
            points = self._points.get(object_name)
            bottom = None if points is None or len(points) < 10 else float(np.percentile(points[:, 2], 5))
            return ("reach", 0.0) if bottom is not None and bottom > FLOOR_OBJECT_MAX_Z and not is_support else ("near", float(distance))

        purpose, near_m = aim()
        self._head_down()  # in the working posture with the head left raised: down to the table
        work = self._in_work_posture()  # else it goes as it started and takes the working posture near the stance

        def posture_due() -> bool:
            return towards is None and not carry and object_name not in self._rough and \
                not (work and self._posture_fits(self._platform_z(object_name, obj, is_support)))

        def take_posture() -> None:
            nonlocal work
            # towards a direction no height is known: the posture as configured
            self._take_work_posture(obj, None if towards is not None else self._platform_z(object_name, obj, is_support))
            work = True

        if not work and not self._hand_near_body():
            take_posture()
        if not carry and not self._go_home():  # never drive with the arm out over the table, but for carry moves
            raise SkillFailure("approach: the arm could not get back to its working pose clear of the table; the base "
                               "stays put")
        live = self._env.cfg["live"]
        max_step = BASE_LIMIT_MARGIN * float(live["max_base_step_m"])
        max_turn = BASE_LIMIT_MARGIN * float(live["max_base_turn_rad"])
        prefer = {}
        if abs(float(shift)) > 1e-6:
            prefer["shift"] = float(shift)
        if not is_support and float(standoff) > STANDOFF_DEFAULT_M + 1e-6:
            prefer["standoff"] = float(standoff) - STANDOFF_DEFAULT_M
        side = getattr(self._env, "arm", "left")
        self._scene.stood_on(self._pose[:2], STOOD_ON_M)  # where it stands: the camera never sees right under it
        origin = self._pose[:2].copy()  # a support's point nearest to where the base started stays the target
        seen_from = float(np.linalg.norm(self._to_base(obj)[:2]))  # how far off the object was when last seen
        stance, looked, reached, moves, ended_short = None, 0, False, 0, False

        def serves_as_it_stands() -> bool:
            """The base cannot go on to its stance: whether what the stance is for holds from where it stands, by the
            arm's own plan (with something held, place's release over the object: _release_within_reach, which keeps
            the plan for place; with an empty hand the arm's IK: _serves_from_here). Then approach is done there.
            In one run, holding the green cube 5 cm short of its stance, 1 cm too near the table to go on,
            the plate 0.72 m off: "the way towards blue plate is not clear ...; the base stays put 0.05 m from the
            stance". The policy let the cube go where the hand was, beside the table, and it fell to the floor."""
            if purpose != "reach" or prefer:
                return False
            if self._held is not None:
                served = self._release_within_reach(object_name) is not None
            else:
                served = self._serves_from_here(self._approach_point(object_name, obj, is_support, origin), purpose, near_m,
                                                None if is_support else self._points.get(object_name), by_arm=True)
            if served:
                self._log_only(f"[approach] the base cannot go on to its stance, and the arm's own plan reaches "
                               f"{object_name} from where it stands: done here")
            return served

        stepped_out = False
        while moves < MAX_SEGMENTS:
            self._integrate()
            out = None if stepped_out else self._scene.step_out(self._pose[:2])
            if out is not None:
                # standing nearer to something than it may: every way from here begins in a cell it may not cross
                # (scene.step_out). Out to where it may stand first, sideways or back as that lies, without turning.
                stepped_out = True
                dx, dy = (np.asarray(out, dtype=float) - self._pose[:2]) @ _rot(self._pose[2])
                self._log_only(f"[approach] the base stands nearer to something than it may "
                               f"({self._scene.why_stopped(self._pose[:2], out)}): {float(np.hypot(dx, dy)):.2f} m out to "
                               "where it may stand, without turning, before the way is planned")
                try:
                    self._drive(float(dx), float(dy), 0.0, carry=carry)
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    if _out_of_time(exc):
                        raise
                    self._log_only(f"[approach] the step out did not go through: {exc}")
                continue
            if aim() != (purpose, near_m):  # measured by now: what the stance is for has changed
                purpose, near_m = aim()
                stance = None
            target = self._approach_point(object_name, obj, is_support, origin)
            points = None if is_support else self._points.get(object_name)
            # from the start too, for the arm's reach with an empty hand: where the map has the arm reaching it already,
            # approach is done (holding something, _approach asked place's own plan first)
            if (moves or (purpose == "reach" and self._held is None)) and not prefer and \
                    self._serves_from_here(target, purpose, near_m):
                if posture_due():
                    take_posture()
                    continue
                reached = True  # what the stance is for holds here already: the arm reaches it, the camera sees it
                break
            if purpose == "toward":  # its direction only: that way as far as the way is free (then seen, then a look again)
                way = np.asarray(target, dtype=float)[:2] - self._pose[:2]
                ahead = self._pose[:2] + way / max(float(np.linalg.norm(way)), 1e-9) * max_step
                # not a point a step out, which can lie in what stands there ("no free way", 14 times over)
                free = self._scene.line_free(self._pose[:2], ahead, known_only=False)
                if free <= STANCE_TOL_M:
                    raise SkillFailure(f"approach: the way towards {object_name} is not free right ahead "
                                       f"({self._scene.why_stopped(self._pose[:2], ahead)}); the base stays put")
                goal = self._pose[:2] + (ahead - self._pose[:2]) * (free / max_step)
                stance = nav.Stance(np.array([goal[0], goal[1], float(np.arctan2(way[1], way[0]))]), 0, 0.0, True, "toward")
                search = None
            else:
                search = self._stance_plan(self._scene, target, self._pose, side, purpose, near_m, prefer,
                                         facing_from=origin, keep=stance, own=points,
                                         eye_z=self._eye_z(), arm_off=self._camera_offset())
                if search.beyond:
                    self._log_only(f"[approach] {search.beyond} spot(s) where the base could stand in the arm's reach of "
                                   f"{object_name} have something between them and it: not stances")
            if search is None:
                pass
            elif search.best is not None:
                stance = search.best
            elif purpose == "reach" and self._held is None and not prefer and \
                    self._serves_from_here(target, purpose, near_m, points, by_arm=True):
                # no stance with the map's promise, and the arm's own IK reaches it from here: done, as the simulator's
                # approach was in reach at its stance (the map's cells are 5 cm and its margin another: in one run
                # the IK reached 5-10 cm farther than the map with its margin)
                if posture_due():
                    take_posture()
                    continue
                reached = True
                break
            elif purpose == "reach" and search.nearest is not None:
                # no stance with the map's promise: the nearest the base can stand, where the arm's own IK judges the
                # reach, as the simulator's approach went to its stance and judged the reach there
                stance = search.nearest
                self._log_only(f"[approach] no stance where the reach map has the arm getting to {object_name} "
                               f"({search.blocked} too close to something, {search.unreachable} out of reach or view): "
                               f"the nearest the base can stand, {np.linalg.norm(stance.pose[:2] - target[:2]):.2f} m "
                               f"from it; the base stands {np.linalg.norm(self._pose[:2] - target[:2]):.2f} m from it")
            else:
                # in the log: which of the two it was (one run: twice with a table's free sides in view)
                self._log_only(f"[approach] no spot for the base near {object_name}: of {search.tried} tried it may "
                               f"stand at {search.stand}, and {search.shut} of those have something between them and it")
                raise SkillFailure(f"approach: no free spot near {object_name} where the base can stand, as far as the "
                                   f"robot has seen ({search.blocked} spots too close to something, "
                                   f"{search.unreachable} out of the arm's reach or out of view); the base stays put")
            togo = float(np.linalg.norm(stance.pose[:2] - self._pose[:2]))
            turn_left = nav.wrap(float(stance.pose[2] - self._pose[2]))
            if togo <= WORK_POSTURE_WITHIN_M + WORK_POSTURE_LEG_M and posture_due():
                take_posture()
                continue
            if togo <= STANCE_TOL_M and abs(turn_left) <= STANCE_TOL_RAD:
                reached = stance.note != nav.NEAREST_NOTE  # the map's promise; at the nearest stance the check below
                break
            segment = nav.next_segment(self._scene, self._pose[:2], stance.pose[:2], max_step,  # as it started only so far
                                       stop_short=WORK_POSTURE_WITHIN_M if posture_due() else 0.0)
            if segment is None:  # what stands in the straight way there, said (read as "the table edge")
                if serves_as_it_stands():
                    reached = True
                    break
                raise SkillFailure(f"approach: no free way from here to where the arm would reach {object_name}, as far "
                                   f"as the robot has seen ({togo:.2f} m off; straight there: "
                                   f"{self._scene.why_stopped(self._pose[:2], stance.pose[:2])}); the base stays put")
            end, seen, look = segment
            length = float(np.linalg.norm(end - self._pose[:2]))
            go = seen  # as far as nothing is in the way and it has been seen
            self._log_only(f"[approach-diag] base {np.round(self._pose, 3).tolist()}, {object_name} "
                           f"{np.round(obj, 3).tolist()}, stance {np.round(stance.pose, 3).tolist()} (legs, waist steps "
                           f"{reach_map.CONFIGS[stance.config]}), {togo:.2f} m to go; segment to {np.round(end, 2).tolist()}, {length:.2f} m, "
                           f"{seen:.2f} m of it clear and seen ({self._scene.why_stopped(self._pose[:2], end)})")
            if togo <= STANCE_TOL_M:  # there, only turned the other way: the turn alone
                length = go = 0.0
            if length > STANCE_TOL_M and go < min(length, LOOK_BEFORE_M):  # the way ahead not seen yet: look at it
                if look is not None and looked < MAX_LOOKS:
                    looked += 1
                    self._look_along(look)
                    continue
                if go < min(length, MIN_DRIVE_M):
                    if serves_as_it_stands():
                        reached = True
                        break
                    why = self._scene.why_stopped(self._pose[:2], end)
                    what = "the camera shows no floor there" if why.endswith("floor not seen") else why
                    raise SkillFailure(f"approach: the way towards {object_name} is not clear ({what}); the base stays put "
                                       f"{togo:.2f} m from the stance")
            looked = 0
            arrive = go >= length - 1e-6 and float(np.linalg.norm(end - stance.pose[:2])) <= STANCE_TOL_M
            local = _rot(-self._pose[2]) @ ((end - self._pose[:2]) * (go / max(length, 1e-9)))
            if go <= CRAB_MAX_M:  # a short move: sideways if need be, turned to the stance's heading on the way
                turn = turn_left if arrive else 0.0
            else:  # facing the way it goes, so the camera sees ahead
                turn = float(np.arctan2(local[1], local[0]))
            move = (float(local[0]), float(local[1]), float(np.clip(turn, -max_turn, max_turn)))
            if carry and (go > CARRY_STEP_M or abs(move[2]) > CARRY_TURN_RAD or not self._torso_upright()
                          or not self._carry_height()):
                carry = False  # a long move (or no lifting the hand clear): the arm back to its working pose first
                if not self._go_home():
                    raise SkillFailure("approach: the arm could not get back to its working pose clear of the table; "
                                       "the base stays put")
            if not carry and self._at_home():
                try:
                    self._look_at(obj, move)  # the camera on the object for where the move leaves the base
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    if _out_of_time(exc):  # the trial's limit, a TimeoutError: not dropped here with the rest
                        raise
            try:
                self._drive(*move, carry=carry)
            except ValueError as exc:  # refused before moving
                raise SkillFailure(f"approach: base could not get towards the stance: {exc}") from None
            except (RuntimeError, TimeoutError) as exc:
                self._drove = True
                if _out_of_time(exc):
                    raise
                # At the end of a move, short of where it was to end (the robot side's "the base stopped ... from the
                # target"), with the chassis saying where: the pose has followed it there (_drive), and the way goes on
                # from there as after any move. In one run, 3.0 deg short of a 25 deg turn on the spot, at the
                # stance; the call failed after 67 s and the policy's next one ended it with a 4 deg turn (another run
                # the same). Short again right after, it does not get there: as before
                if ended_short or getattr(exc, "went", None) is None or "the base stopped" not in str(exc):
                    self._pos.clear()  # the base stopped somewhere along the move: positions no longer match it
                    self._points.clear()
                    raise SkillFailure(f"approach: base could not get to or towards the stance: {exc}") from None
                ended_short = True
                self._log_only(f"[approach] {exc}; on from where the chassis has the base")
            else:
                ended_short = False
            self._drove = True
            moves += 1
            seen_here = False
            self._scene.stood_on(self._pose[:2], STOOD_ON_M)
            if towards is not None:  # search's one stretch: its own look follows
                break
            det = self._pick_detection(object_name, self._detections(object_name))
            if det is None and self._at_home():
                # the camera where it can be: known only by its direction, along the line it was seen on (_line_looks)
                for where in self._line_looks(object_name) if object_name in self._rough else [obj]:
                    if self._look_at(where):
                        det = self._pick_detection(object_name, self._detections(object_name))
                    if det is not None:
                        break
            det, recalled = self._seen_or_remembered(object_name, det)
            # the object seen again, unless that is something else: farther from where it was than that estimate
            # could be off (in one run, approaching "table", the view after a move showed another table, and the
            # stance went there); with no depth on it when last seen, only its direction tells
            if det is not None and not recalled and (self._on_its_way(object_name, det) if object_name in self._rough else float(
                    np.linalg.norm(self._to_world(det.position)[:2] - obj[:2])) <= max(SAME_OBJECT_M, REDETECT_SHARE * seen_from)):
                self._remember(object_name, det)
                obj = self._pos[object_name]
                seen_from = float(np.linalg.norm(det.position[:2]))
                seen_here = True
            elif purpose == "toward":  # its direction only, and not seen that way any more: not on blind
                gone = float(np.linalg.norm(self._pose[:2] - start))
                raise SkillFailure(f"approach: after {gone:.2f} m towards {object_name}, it is not seen that way any more; "
                                   f"the base stays here: find it again")
        if towards is not None:
            self._remember_home()
            return tuple(float(v) for v in self._pose)
        if posture_due():  # out of segments on the way
            take_posture()
        purpose, near_m = aim()
        if purpose == "toward":  # still not measured: how far it went that way
            self._remember_home()
            gone = float(np.linalg.norm(self._pose[:2] - start))
            self._say(f"[approach] the base went {gone:.2f} m towards {object_name}, now {self._bearing(self._to_base(obj))}; "
                      f"still no depth on it: approach it again{self._room_note(object_name)}")
            return tuple(float(v) for v in self._pose)
        nearest_only = stance is not None and stance.note == nav.NEAREST_NOTE
        if stance is not None and not reached:
            togo = float(np.linalg.norm(stance.pose[:2] - self._pose[:2]))
            target = self._approach_point(object_name, obj, is_support, origin)
            if nearest_only and self._held is not None:  # where place would let go, planned as place plans it
                reached = self._release_within_reach(object_name) is not None
            else:
                reached = self._serves_from_here(target, purpose, near_m, None if is_support else
                                                 self._points.get(object_name), by_arm=nearest_only)
        where = "at stance" if reached or togo <= STANCE_TOL_M else f"{togo:.2f} m short of the stance"
        if purpose == "reach" and self._held is None and not seen_here:
            # For what stands on something, which pick is to take. As the simulator's approach ends (its documentation, which the policy reads here: a failure when "afterwards
            # the object is out of view or reach"): the object in view from where the base stands, else the failure it
            # gave. A report from memory when the last look did not show the object, or when no
            # look was taken at all, misled one run: find "not seen ... also with the head raised" and then
            # "base at stance (the arm reaches pink LEGO brick from here); pink LEGO brick 0.45 m from the base", five
            # times, each followed by "pick: pink LEGO brick not in view"; the policy took it for confirmed.
            det = self._pick_detection(object_name, self._detections(object_name))
            if det is None and self._at_home() and self._look_at(obj):
                det = self._pick_detection(object_name, self._detections(object_name))
            det, recalled = self._seen_or_remembered(object_name, det)
            if det is None or recalled or not (det.rough or float(np.linalg.norm(
                    self._to_world(det.position)[:2] - obj[:2])) <= max(SAME_OBJECT_M, REDETECT_SHARE * seen_from)):
                raise SkillFailure(f"approach: {object_name} out of view, base {where}")
            if not det.rough:
                self._remember(object_name, det)
                obj = self._pos[object_name]
        legs, bend = (0, 0) if stance is None else reach_map.CONFIGS[stance.config]
        lean = ", lowering and leaning the torso" if legs else ", leaning the torso" if bend else ""
        how = f"the arm reaches {object_name} from here{lean}" if purpose == "reach" else \
            f"{near_m:.2f} m from {object_name}, facing it"
        self._remember_home()
        here = self._to_base(obj)
        dist = self._base_distance(here)
        if purpose == "reach" and not reached:
            stood = "the nearest the base can stand to it, as far as the robot has seen" if nearest_only else \
                "where the reach map has the arm reaching it"
            raise SkillFailure(f"approach: {object_name} is {dist:.2f} m from the base, beyond reach; base {where} "
                               f"({stood})")
        self._say(f"[approach] base {where} ({how}); {object_name} {dist:.2f} m from the base"
                  f"{self._lies_in_note(object_name, obj)}{self._room_note(object_name)}")
        return tuple(float(v) for v in self._pose)

    def _platform_z(self, object_name: str, obj: np.ndarray, is_support: bool) -> float | None:
        """The height of what the robot is going to work on: the object named if that is the support, else the surface it
        stands on as the scene map has it, else its bottom; None for what stands on the floor."""
        if object_name in self._rough:  # no height known yet
            return None
        points = self._points.get(object_name)
        bottom = float(obj[2]) if points is None or len(points) < 10 else float(np.percentile(points[:, 2], 5))
        if bottom <= FLOOR_OBJECT_MAX_Z:
            return None
        if is_support:
            return bottom
        surface = self._scene.surface_z_under(np.array([float(obj[0]), float(obj[1]), bottom]))
        return surface if surface is not None else bottom

    def _posture_fits(self, platform_z: float | None) -> bool:
        """Whether the working posture as it is suits this platform: the grippers HAND_OVER_PLATFORM_M above it (near
        enough), or there is no raising them that far."""
        planner, pretask = self._arm_planner(), self._pretask()
        if platform_z is None or planner is None or not pretask:
            return True
        need = float(platform_z) + HAND_OVER_PLATFORM_M
        return planner.arms_lowest(self._work_arms or pretask) >= need - 0.02 or planner.raised_arms(pretask, need) is None

    def _hand_near_body(self) -> bool:
        """Whether the hand is near enough to the torso's axis to drive as the robot started; True when that cannot be told."""
        planner = self._arm_planner()
        obs = self._env.get_observation()
        ee, torso = obs.get("ee_pose_xyzw"), obs.get("torso_joint_pos")
        if ee is None or torso is None or planner is None:
            return True
        return float(np.linalg.norm(np.asarray(ee[:2]) - planner.world_t_torso(torso)[:2, 3])) <= planner.ak.START_DRIVE_REACH_M

    def _swing_problem(self, obj: np.ndarray, arms: dict | None) -> str | None:
        """Why the arms cannot move into the working posture here: the move's joint path taking a gripper farther forward
        than the hands are now (the start posture's hands only come back) with something too near ahead; None if not."""
        planner, pretask = self._arm_planner(), self._pretask()
        obs = self._env.get_observation()
        joints, other, torso = obs.get("robot_joint_pos"), obs.get("other_arm_joint_pos"), obs.get("torso_joint_pos")
        gap = self._nearest_ahead(obj)
        if joints is None or other is None or torso is None or planner is None or pretask.get("torso") is None:
            return None if gap >= POSTURE_SAFE_M else f"something is {gap:.2f} m in front of the base"
        work = arms or pretask
        here = {planner.side: np.asarray(joints[:7], dtype=float), "right" if planner.side == "left" else "left": np.asarray(other, dtype=float)}
        torso0, torso1 = np.asarray(torso, dtype=float), np.asarray(pretask["torso"], dtype=float)
        sweep = [planner.farthest_forward({side: q + s * (np.asarray(work[f"arm_{side}"], dtype=float) - q) for side, q in here.items()},
                                          torso0 + s * (torso1 - torso0)) for s in np.linspace(0.0, 1.0, 11)]
        far = max(sweep)
        if far <= sweep[0] + 0.02 or gap >= far + POSTURE_CLEAR_M:
            return None
        return f"something is {gap:.2f} m in front of the base, and the arms would come {far:.2f} m forward"

    def _take_work_posture(self, obj: np.ndarray, platform_z: float | None) -> None:
        """Into the working posture for this platform, here (see WORK_POSTURE_WITHIN_M); the hand's pose there is its home."""
        planner = self._arm_planner()
        arms = None if planner is None or platform_z is None or not self._pretask() else \
            planner.raised_arms(self._pretask(), float(platform_z) + HAND_OVER_PLATFORM_M)
        problem = self._swing_problem(obj, arms)
        if problem:
            raise SkillFailure(f"approach: {problem}, too close to bring the arms into the working posture; the base has to "
                               "start further away")
        self._env.set_posture_blocking("pretask", arms=arms)
        self._work_arms, self._took_posture = arms, True
        self._home, self._tilt_cmd, self._tilt_back = None, self._working_tilt(), None
        self._remember_home()

    def _serves_from_here(self, target: np.ndarray, purpose: str, near_m: float, points: np.ndarray | None = None,
                          by_arm: bool = False) -> bool:
        """Whether where the base stands does what approach's stance is for: "reach", the arm reaches the target from
        above (the reach map, with a cell's margin) and it is in the camera's view; "near", about `near_m` from it,
        facing it. The best stance moves a few centimetres with each new view of the object, so the base stops where
        this holds instead of chasing it. by_arm, where no stance has the map's promise: also on the arm's side by the
        arm's own IK (_arm_reaches), at the target or at its part nearest the arm's shoulder (`points`, episode frame;
        the simulator's approach judged reach by an object's nearest part), in view as pick looks (head down at the
        table), or, holding something, as far as the head turns (place goes by the target as last seen when it is
        behind the arm)."""
        if purpose == "toward":  # not measured yet: on until it is
            return False
        local = self._to_base(np.asarray(target, dtype=float)[None])[0]
        bearing = abs(float(np.arctan2(local[1], local[0])))
        if purpose != "reach":
            return abs(float(np.linalg.norm(local[:2])) - near_m) <= 0.1 and bearing <= 0.3
        side = getattr(self._env, "arm", "left")
        # The arm's reach is asked for where the arm's model has the thing: where the camera sees it less this run's
        # camera–arm offset, as the arm is sent there (pick's grasps; place's release). Asked for
        # where the camera sees it, in one run the base stood where the map had the arm reaching the
        # plate as seen, 0.72 m off, the release was 4 cm farther for the arm, no way was planned to it, and approach
        # and place took turns, "at stance" and "the arm cannot get over blue plate", until the operator stopped the
        # run.
        local = self._for_the_arm(local)
        # with the legs as they are: the base drives on where only lowering the torso would reach from here
        if bearing <= nav.VIEW_MAX_RAD and reach_map.config_needed(local, side, legs=False) is not None:
            return True
        if not by_arm:
            return False
        # the arm's own IK, for what lies on the arm's side as the stances turn it (towards the other side the arm has to
        # cross the body, and the plan finds no safe way there: the map's margin said so)
        sign = -1.0 if side == "right" else 1.0
        widest = LOOK_MAX_PAN_RAD if self._held is not None else nav.VIEW_MAX_RAD

        def on_arm_side(p: np.ndarray) -> bool:
            return min(nav.ARM_SIDE_RAD) <= sign * float(np.arctan2(p[1], p[0])) <= widest

        if on_arm_side(local) and self._arm_reaches(local):
            return True
        if points is None or not len(points):
            return False
        pts = self._for_the_arm(self._to_base(np.asarray(points, dtype=float)))
        nearest = pts[int(np.argmin(np.linalg.norm(pts[:, :2] - np.array([0.0, SHOULDER_Y_M * sign]), axis=1)))]
        return float(np.linalg.norm(nearest[:2] - local[:2])) > 0.02 and on_arm_side(nearest) and \
            self._arm_reaches(nearest)

    def _arm_reaches(self, point: np.ndarray) -> bool:
        """Whether the arm gets the grasp point to `point` (chassis frame) from above, the legs as they are and the waist
        bent as the reach map's torsos bend it: those the map gives without its margin, asked of the arm model's IK
        (reach.arm_reaches). Without the arm model: the map with its margin, as before."""
        side = getattr(self._env, "arm", "left")
        planner, pretask = self._arm_planner(), self._pretask()
        working = self._home_torso if self._home_torso is not None else pretask.get("torso")  # as the map has it
        if planner is None or working is None:
            return reach_map.config_needed(point, side, legs=False) is not None
        configs = reach_map.configs_reaching(point, side, legs=False, margin=False)[:TORSO_OPTIONS]
        joints = self._env.get_observation().get("robot_joint_pos")
        seeds = [np.asarray(q, dtype=float) for q in (self._home_joints, None if joints is None else joints[:7],
                                                       pretask.get(f"arm_{side}")) if q is not None]
        return reach_map.arm_reaches(planner, self._cfg(), np.asarray(working, dtype=float), point, configs, seeds)

    def _approach_target(self, object_name: str) -> np.ndarray:
        """Where approach goes (episode frame): the object as remembered, else as seen now (looking around as find does
        when it is not in view); several of that name in view and none chosen: the policy's to say which."""
        if object_name in self._pos:
            return self._pos[object_name]
        seen = self._detections(object_name)
        det, seen, _ = self._look_again(object_name, self._pick_detection(object_name, seen), seen, self._pick_detection)
        if det is None:
            det, seen, _ = self._look_around("approach", object_name, face_front=False)
        if det is None:
            raise SkillFailure(f"approach: {object_name} not in view")
        others = [d for d in seen if d is not det and d.score >= ALSO_SEEN_SHARE * max(d.score for d in seen)]
        if others:
            # Which of several is meant is the policy's to say, not the best score's (in one run
            # approach("table") drove to the desk a person sat at, not to the table with the plate and the
            # cubes on it)
            listing = "; ".join(self._instance_note(object_name, d) for d in [det] + others)
            raise SkillFailure(f"approach: {len(others) + 1} objects named {object_name} in view, so the base stays "
                               f"put: {listing}. To go to one, give the positions of the others in other_than "
                               f"(approach takes it as find does); or approach an object that stands on the one meant")
        self._remember(object_name, det)
        return self._pos[object_name]

    def _approach_point(self, object_name: str, obj: np.ndarray, is_support: bool, origin: np.ndarray) -> np.ndarray:
        """What the stance is planned for (episode frame xyz): the object (its middle, the height the reach map is
        looked up at), or for a support approached itself the point of its top nearest to `origin`, where the base
        started (from where the base is now, that point slid along the table's edge as the base moved)."""
        if not is_support:
            return np.asarray(obj, dtype=float)
        pts = self._points.get(object_name)
        if pts is None or not len(pts):
            return np.asarray(obj, dtype=float)
        return pts[int(np.argmin(np.linalg.norm(pts[:, :2] - np.asarray(origin)[:2], axis=1)))]

    def _nearest_ahead(self, obj: np.ndarray) -> float:
        """How far ahead (within 60 deg of straight ahead) the nearest thing the scene map holds, or the object, is."""
        low, high = self._scene.occupied()
        cells = np.argwhere(low | high)
        here = self._to_base(np.asarray(obj, dtype=float)[None])[0]
        best = float(np.linalg.norm(here[:2]))
        if len(cells):
            local = self._to_base(np.column_stack([self._scene.centre(cells), np.zeros(len(cells))]))[:, :2]
            ahead = (local[:, 0] > 0) & (np.abs(np.arctan2(local[:, 1], local[:, 0])) < np.radians(60))
            if ahead.any():
                best = min(best, float(np.min(np.linalg.norm(local[ahead], axis=1))))
        return best

    def _look_along(self, point: np.ndarray) -> None:
        """The camera on a stretch of the way not seen yet (episode xy on the floor), turning the base towards it when
        the head cannot (in place: the base turns within its own footprint)."""
        p = np.array([float(point[0]), float(point[1]), 0.0])
        bearing = float(np.arctan2(*self._to_base(p[None])[0, 1::-1]))
        if abs(bearing) > LOOK_MAX_PAN_RAD:
            live = self._env.cfg["live"]
            turn = float(np.clip(bearing, -BASE_LIMIT_MARGIN * float(live["max_base_turn_rad"]),
                                 BASE_LIMIT_MARGIN * float(live["max_base_turn_rad"])))
            self._face_front()
            self._drive(0.0, 0.0, turn)
            self._drove = True
        try:
            self._look_at(p)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            if _out_of_time(exc):
                raise
        self._integrate()

    @_skill
    def pick(self, object_name: str, grasp: int | None = None) -> int:
        if self._held is not None:
            raise SkillFailure(f"pick: gripper already holds {self._held[0]}; place or release it before picking again")
        self._head_down()
        if not self._in_work_posture():
            raise SkillFailure(f"pick: {object_name} is not within reach; approach it first")
        self._remember_home()
        found = None
        if not self._at_home():  # e.g. where place or release() left it
            # straight on from here when the camera sees the object clear of the arm; otherwise clear of the
            # view first
            seen = self._detections(object_name)
            near = self._pick_detection(object_name, seen)
            if near is not None and not self._arm_hides(near):
                found = seen
            elif not self._go_home():
                raise SkillFailure("pick: the arm could not get back to its working pose, out of the camera's view")
        if found is None:
            found = self._detections(object_name)
        det = self._pick_detection(object_name, found)
        if det is None and object_name in self._pos and object_name not in self._rough:
            # With the head down over the work area the view does not show it by its name: the camera on where the run
            # last measured it, as find's look has it, before "not in view". In one run a pear standing 0.53
            # m off at the lower left of the head-down view, a green ball with a stem from above; SAM3 gave nothing for
            # "pear" there three picks running, each find between them (the camera turned to it) gave it, and the policy
            # went find, approach, pick three times round.
            try:
                turned = self._look_at(self._pos[object_name])
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if _out_of_time(exc):
                    raise
                turned = False
            if turned:
                found = self._detections(object_name)
                det = self._pick_detection(object_name, found)
                self._log_only(f"[pick] {object_name} not shown with the head down over the work area: the camera on "
                               f"where it was last measured, {'it is in view' if det is not None else 'not there either'}")
        if det is None:
            raise SkillFailure(f"pick: {object_name} not in view")
        if det.rough:  # nothing to grasp at, not FAR_POINT_M out that way ("the object 6.99 m from the base")
            raise SkillFailure(f"pick: {object_name} {self._located(det)}; approach it first")
        self._remember(object_name, det)
        self._note_sightings(object_name, list(found))  # what else by that name it shows, for find later
        others = [d.position for d in found if d is not det]  # same-name objects that are not the one picked
        # The box grasps first, then Contact-GraspNet's, asked for (on the view the object was seen in) only when pick
        # gets to them (a cube has 5-8 box grasps, so GraspNet's were never tried and only cost its calls)
        view, candidates, asked = self._env.get_observation().get("robot0_robotview"), self._box_grasps(det), [False]
        boxed = len(candidates)  # the first ones are across the sides of its top
        rect = self._top_rect(det)
        if rect is not None:  # what the box grasps went by (a grasp not square to the brick let it slip)
            self._log_only(f"[pick] {object_name}'s top as its depth points give it: {rect[1][0] * 100:.1f} by "
                           f"{rect[1][1] * 100:.1f} cm, a side at {rect[2]:.0f} deg ({rect[4]} points)")

        def ask_graspnet() -> None:
            if not asked[0]:
                asked[0] = True
                try:
                    candidates.extend(self._grasp_candidates(det, view))
                except Exception as exc:  # the grasp planner down or out of reach: say so
                    if isinstance(exc, SkillFailure) or _out_of_time(exc):
                        raise
                    raise SkillFailure(f"pick: the grasp planner (Contact-GraspNet) cannot be reached: {exc}") from None

        if not candidates or (grasp is not None and not 0 <= grasp < len(candidates)):
            ask_graspnet()
        if not candidates:
            raise SkillFailure(f"pick: no grasp candidates for {object_name}; centre it in view or move closer")
        if grasp is not None and not 0 <= grasp < len(candidates):
            raise SkillFailure(f"pick: there is no grasp candidate {grasp}; this time there are {len(candidates)} "
                               f"(0{'' if len(candidates) == 1 else f' to {len(candidates) - 1}'})")

        upto = [0]  # the next of the candidates as they stand; back to the first when the object is seen anew (below)

        def order():
            """A named candidate first, then the others, MAX_GRASPS in all (on the robot grasp=0 was once out of reach
            from there and pick gave up, while candidate 1 was not)."""
            if grasp is not None:
                yield grasp
            for _ in range(MAX_GRASPS):
                i = upto[0]
                upto[0] += 1
                if i >= len(candidates):
                    ask_graspnet()
                if i >= len(candidates):
                    return
                if i != grasp:
                    yield i

        bottom, top = float(np.percentile(det.points[:, 2], 5)), float(np.percentile(det.points[:, 2], 95))
        floor = self._pick_floor(bottom)
        # Grasps aimed where the arm's model has the object: where the camera sees it less what camera and arm model
        # disagree on, across only; how low, from the surface measured under it and the pick's floor as before. That
        # offset is read at each grasp's pregrasp off the camera's view of the gripper itself, over the object: along
        # what that look reads the hand goes down where the look has it, and across that, or with no look, by the run's
        # estimate (_camera_offset: the hand-eye calibration, the run's looks, and where what it put down came to rest),
        # which without a calibration is nothing at a run's first pick. (2-5 cm off, a finger can come down on a
        # brick-sized object; in one run a first pick closed on nothing four times at a 5 cm cube, before the
        # calibration.)
        aim = self._camera_offset()
        self._log_only(f"[pick] grasps aimed {(np.round(-aim * 100, 1) + 0.0).tolist()} cm off where the camera sees "
                       f"{object_name}, by the camera–arm offset "
                       + ("as calibrated" + (" and as this run measured it" if self._measured.along.get("camera_hand_m")
                                             else "") if "camera_hand_m" in self._measured.start else "this run measured")
                       if np.any(aim) else
                       f"[pick] grasps aimed where the camera sees {object_name}: no camera–arm offset measured yet")
        tried, done, looked = [], [], False
        unread, went_down = [], [False]

        def sequence():
            """order()'s candidates; then, when no hand went down in this pick because every look at the gripper read
            nothing with nothing measured of the camera against the arm yet, the first of them all the same."""
            for k in order():
                yield k, False
            if unread and not went_down[0]:
                yield unread[0], True

        for i, unmeasured in sequence():
            done.append(i)
            quat = candidates[i][1]
            turn = Rotation.from_quat(np.asarray(quat, dtype=float)[[1, 2, 3, 0]])
            opening, coming = turn.apply([1.0, 0.0, 0.0]), turn.apply([0.0, 0.0, 1.0])
            self._log_only(f"[pick] grasp {i} ({'across a side of its top' if i < boxed else 'Contact-GraspNet'}): the "
                           f"fingers open along {np.degrees(np.arctan2(opening[1], opening[0])):.0f} deg, coming down "
                           f"{np.degrees(np.arccos(np.clip(-coming[2], -1.0, 1.0))):.0f} deg from straight")
            position, plan, why = self._grasp_plan(candidates[i], aim, top, floor)
            if plan is None:
                self._say(f"[pick] grasp {i} could not be executed: {why[0]}")
                tried.append(f"grasp point {i}: {why[1]}")
                continue
            down, touched = False, None
            try:
                self.open_gripper()
                self._to_pregrasp(plan)
                self._keep_hand_view(object_name, i, "over", position, plan, det)
                seen = self._gripper_seen(i)
                if seen is not None and not seen and not np.any(aim) and not unmeasured:
                    # Nothing measured of the camera against the arm in this run, and this look reads nothing: the hand
                    # does not go down unmeasured while another way in may show the gripper. In two runs
                    # a first grasp with the finger at the view's edge or half hidden went down 4.5 cm
                    # off, pushed the cube 12 cm, and the pick's other grasps closed on nothing where it had lain: 152
                    # s and 184 s.
                    self._log_only(f"[pick] grasp {i}: no camera–arm offset measured yet and this look reads nothing: "
                                   f"not down unmeasured, the next way in first")
                    unread.append(i)
                    done.pop()
                    self._go_home()
                    continue
                if seen:
                    if not looked:  # one look a pick into the run's estimate: its later ones are of the same place
                        self._offset_looked(seen)
                        looked = True
                    # Calibrated, the hand goes down where the calibration and the run's samples together have it
                    # (aim), and this look is one more of those samples, not the aim by itself: the looks of one pick
                    # with the hand turned other ways read up to 2.4 cm apart at one place (in one run 5.6,
                    # 3.2, 3.3, 2.6 and 3.1 cm forward), while what they measure stays with the chassis, and the
                    # calibration lay 0.6 cm from their middle. Without one, the look is all a run has at first
                    there = aim if "camera_hand_m" in self._measured.start else hand_look.aimed_by(aim, seen)
                    # off the aim by more than one sample tells apart (SCATTER): over where this look has the hand
                    if float(np.linalg.norm(there - aim)) > SCATTER["camera_hand_m"]:
                        self._log_only(f"[pick] grasp {i}: by the look at the gripper the hand is "
                                       f"{(np.round((there - aim) * 100, 1) + 0.0).tolist()} cm off where it was aimed; "
                                       f"aimed {(np.round(-there * 100, 1) + 0.0).tolist()} cm off where the camera sees "
                                       f"{object_name}")
                        aim = there
                        position, plan, why = self._grasp_plan(candidates[i], aim, top, floor)
                        if plan is None:
                            self._say(f"[pick] grasp {i} could not be executed: {why[0]}")
                            tried.append(f"grasp point {i}: {why[1]}")
                            self._go_home()
                            continue
                        self._to_pregrasp(plan)
                        self._keep_hand_view(object_name, i, "over", position, plan, det)
                        self._gripper_seen(i)  # into the log: what the look reads from where it sent the hand
                down = went_down[0] = True
                if self._line_from_here(plan[1], plan[2], floor) is False:  # from where they stopped, as place's way down
                    again = self._plan_grasp(position, quat) if floor is None else self._plan_grasp(position, quat, floor)
                    if again is not None:
                        self._log_only(f"[pick] grasp {i}: planned again from where the arm and the torso stopped")
                        plan = again
                        self._to_pregrasp(plan)
                if floor is None:
                    self._env.move_to_pose_blocking(plan[1], plan[2])
                    self._arm_moved(position=plan[1])
                else:  # down to this object's floor (the robot side takes it down to gripper_min_z_floor)
                    self._env.move_to_pose_blocking(plan[1], plan[2], min_z=floor)
                    self._arm_moved(position=plan[1])
            except ValueError as exc:  # refused before moving: reach, limits, the table
                self._say(f"[pick] grasp {i} could not be executed: {exc}")
                tried.append(f"grasp point {i}: out of the arm's reach from here")
                # the next candidate starts from the working pose: after the joint move (perhaps leaning) the descent may
                # be what was refused, and its plan checks the way back from upright only
                self._go_home()
                continue
            except (RuntimeError, TimeoutError) as exc:  # stopped during a move: no more tries
                if _out_of_time(exc):
                    raise
                short = re.search(r"stopped ([0-9.]+) cm", str(exc)) if down and isinstance(exc, RuntimeError) else None
                if not short:
                    self._go_home()
                    raise SkillFailure(f"pick: the arm stopped on the way to grasp candidate {i}: {exc}") from None
                # The way down settled short of the grasp point (the robot side: "stopped N cm ... from the target"): the
                # hand closes there, and the gripper says whether it holds the object (once 1.5 cm
                # short, pick gave up on every candidate). How far short is what is measured, and all that is said, as
                # the training simulator's pick says it of each grasp point; nothing is known of why. Saying
                # "the hand met something N cm above the grasp point" would be wrong: of 80 straight moves of the arm
                # 36 settled 1.0-3.6 cm from their targets, 24 of them lifts in free air, and of the 19 grasps
                # closed so 16 held the object. Nor is a way down that settled farther off than some set distance an
                # error of the pick: closed on nothing, it is one grasp point's result.
                touched = float(short.group(1))
                self._log_only(f"[pick] grasp {i}: the hand stopped {touched:.1f} cm from the grasp point; closing there")
            ee = Rotation.from_quat(np.asarray(plan[2], dtype=float)[[1, 2, 3, 0]])
            taken = (ee * self._grasp_to_ee.inv()).as_quat()[[3, 0, 1, 2]]  # the grasp, the way round the hand takes it
            self._keep_hand_view(object_name, i, "at", position, plan, det)
            closed_on = self._hand_pose(position, plan)
            try:
                self.close_gripper()
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if _out_of_time(exc):
                    raise
                raise SkillFailure(f"pick: the gripper did not close at grasp candidate {i}: {exc}") from None
            lift_note = ""
            try:
                self._lift()
            except (RuntimeError, ValueError, TimeoutError) as exc:
                if _out_of_time(exc):
                    raise
                short = re.search(r"stopped ([0-9.]+) cm", str(exc))
                if short:
                    lift_note = f" (lifted {LIFT_M * 100 - float(short.group(1)):.0f} cm of {LIFT_M * 100:.0f})"
                # In one run the lift stopped 1.0 cm short of 10 cm, pick reported a failure without recording
                # the cube in the hand, and find then took that cube for one on the table. A lift a little short has
                # lifted the object; otherwise the gripper reading says whether it holds it.
                if not (short and float(short.group(1)) <= LIFT_SHORT_OK_CM):
                    if self._gripper_holds():
                        self._hold(object_name, det, bottom, closed_on, taken, aim)
                        self._pos.pop(object_name, None)
                        self._points.pop(object_name, None)
                        raise SkillFailure(f"pick: holding {object_name} with grasp {i}, but the arm could not lift it: "
                                           f"{exc}") from None
                    raise SkillFailure(f"pick: the gripper closed at grasp candidate {i}, then the arm could not lift: "
                                       f"{exc}") from None
            # Holding read from the gripper needs no view: the arm stays where it lifted the object, place goes on
            # from there and approach takes it back before the base moves. Without a reading, holding is judged by
            # the view from the working pose, out of the view of where the object was: from anywhere else the hand
            # may hide an object still on the table.
            if self._gripper_reading() is None and not self._go_home():
                raise SkillFailure(f"pick: the gripper closed at grasp candidate {i}, then the arm could not get back "
                                   "to its working pose; whether it holds the object is unknown")
            flat = np.asarray(opening[:2], dtype=float)
            top_points = det.points[det.points[:, 2] >= top - 0.01]
            across = float(np.ptp(top_points[:, :2] @ (flat / np.linalg.norm(flat)))) \
                if len(top_points) >= 5 and np.linalg.norm(flat) > 1e-6 else None
            width = self._gripper_width()
            if width is not None:
                self._log_only(f"[pick] grasp {i}: the gripper closed on " + ("nothing" if width == 0.0 else
                               f"something {width * 100:.1f} cm wide") + f" (its reading {self._gripper_reading():.1f})"
                               + ("" if across is None else f"; {object_name} is {across * 100:.1f} cm across the fingers"))
            try:
                holding = self._holding(object_name, det.position, others, across)
            except SkillFailure as exc:  # no view to judge by: keep it closed (opening at home would drop it there)
                self._hold(object_name, det, bottom, closed_on, taken, aim)
                raise SkillFailure(f"pick: the gripper closed at grasp candidate {i}, but {exc}; {object_name} is "
                                   "treated as held") from None
            if holding:
                # Taken off a target place had put it on: that placement, of those by its name on that target the one
                # it is, the others by that name seen there being the rest (_pair)
                lay_in = det.placed_in or self._placed_in(object_name, self._to_world(det.position)[:2])
                if lay_in:
                    mine = [k for k, (o, t, _) in enumerate(self._placements) if o == object_name and t == lay_in]
                    there = [self._to_world(det.position)] + [self._to_world(o) for o in others
                                                              if self._placed_in(object_name, self._to_world(o)[:2])
                                                              == lay_in]
                    taken_off = _pair(there, [self._placements[k][2] for k in mine],
                                      float(_extent(det.points)[0]) / 2).get(0)
                    if taken_off is not None:
                        gone = self._placements[mine[taken_off]][2]
                        self._landed_shapes = [(at, pts) for at, pts in self._landed_shapes if at is not gone]
                        del self._placements[mine[taken_off]]
                self._hold(object_name, det, bottom, closed_on, taken, aim)
                self._pos.pop(object_name, None)
                self._points.pop(object_name, None)
                lay = f"; it lay in {det.placed_in}, where an object was placed earlier" if det.placed_in else ""
                self._say(f"[pick] holding {object_name} with grasp {i}{lift_note}{lay}")
                return i
            self.open_gripper()
            tried.append(f"grasp point {i}: the gripper closed on something {width * 100:.0f} cm wide, not on {object_name}, "
                         f"which still lies where it was" if width else
                         f"grasp point {i}: the hand got there and closed on nothing" if touched is None else
                         f"grasp point {i}: the hand stopped {touched:.0f} cm from it")  # as the training simulator's
            self._go_home()  # the next grasp is planned from the working pose
            # Where it lies now, before the next grasp: a hand that came down beside it may have moved it (in one
            # run 12 cm; the pick's other grasps went by where it had been seen at the start).
            try:
                again = self._detections(object_name)
            except SkillFailure:  # no view to look by: the next grasp by where it was seen, as before
                continue
            fresh = self._pick_detection(object_name, again)
            if fresh is None or fresh.rough:
                raise SkillFailure(f"pick: gripper empty after grasp candidate(s) {done} ({'; '.join(tried)}; "
                                   f"{object_name} is not seen where it lay any more)")
            moved = float(np.linalg.norm(fresh.position[:2] - det.position[:2]))
            if moved > self._measured.bound("arm_end_m"):  # farther than the arm's end is off: it was moved
                self._log_only(f"[pick] {object_name} now lies {moved * 100:.1f} cm from where it lay: the next grasp "
                               f"by where it lies now")
                det = fresh
                self._remember(object_name, det)
                others = [d.position for d in again if d is not det]
                view = self._env.get_observation().get("robot0_robotview")
                candidates[:] = self._box_grasps(det)
                # ... from the first of its grasps as it lies now: the count went on over the new list, and its first
                # grasps, across the sides of its top as it lies now, were never tried
                boxed, asked[0], upto[0], grasp = len(candidates), False, 0, None
                bottom, top = float(np.percentile(det.points[:, 2], 5)), float(np.percentile(det.points[:, 2], 95))
                floor = self._pick_floor(bottom)
        self._go_home()
        detail = f" ({'; '.join(tried)}; the object {self._base_distance(det.position):.2f} m from the base)" if tried else ""
        raise SkillFailure(f"pick: gripper empty after grasp candidate(s) {done}{detail}")

    @_skill
    def place(self, target_name: str, height: float = 0.1, top: float | None = None, beyond: float = 0.0,
              sideways: float = 0.0) -> None:
        if self._held is None:
            raise SkillFailure("place: the gripper is empty; pick something up first")
        held, offset, grasp_quat = self._held
        self._plan_why = ""  # why this place's plans fail, when they do (_reach_search)
        self._remember_home()
        target = self._target_in_view(target_name)  # from where pick left the arm, unless it is in the way of the view
        if target is None:
            raise SkillFailure(f"place: {target_name} not in view; approach it first")
        if target.rough:  # as pick: nowhere to let go ("where it lets go is 6.10 m from the base")
            raise SkillFailure(f"place: {target_name} {self._located(target)}; approach it first")
        target = self._fuller(target_name, target)
        self._remember(target_name, target)
        release, centre = self._release_point(target, height, top, beyond, sideways, offset)
        asked = release[:2].copy()
        # Where the held object fits on it, the placements planned together, and the arm planned for each in turn
        # (_release_spots): the plan approach made when it found the target within reach, if this is the release it
        # checked; in joint space to above the release point, then straight down (as pick): the hand turned
        # as at the grasp, which no straight line from the pretask pose reaches
        footprints = self._footprints(grasp_quat)
        spots = self._release_spots(target, asked, footprints, target_name, z=float(release[2]))
        plan, why, floor = None, spots[0][1], None
        low = min(float(height), RELEASE_HEIGHT_M)  # let go just above it, so it does not tumble on landing
        # never at or below its top: what is let go cannot go into the target (the 8B in the simulated room asked for
        # height -0.05, every way down went into the plate, and the "no safe way" it was told sent it round the table)
        below = f" (height {float(height):.2f} m would be inside {target_name}: let go just above it)" if low <= 0.0 else ""
        low = low if low > 0.0 else RELEASE_HEIGHT_M
        lying = self._lying_over(target, target_name)
        # what approach planned from here when it found the target within reach (_release_within_reach): its plan, for
        # the release point it is for, and the points it found no way to, which are not planned for again (in one
        # run three "no plan" in approach, the fourth point planned; place planned all four again)
        kept = self._kept_release(target_name)
        for i, (spot, spot_why, skip) in enumerate(spots):
            # above the highest thing under the held object there: the target (a plate's rim, if it reaches it) or what
            # lies on it
            here = self._top_under(target, spot, footprints[0.0], lying)
            point, _ = self._release_point(target, low, here if here is not None else top, float(spot[0] - centre[0]),
                                           float(centre[1] - spot[1]), offset)
            spot_floor = self._place_floor(here if here is not None else top)
            if i == 0:
                release = point
            if kept is not None and any(np.linalg.norm(point - gone) <= 0.01 for gone in kept[2]):
                continue
            if kept is not None and np.linalg.norm(point - kept[0]) <= 0.01:
                plan = kept[1]
            if plan is None:  # with the turns of the hand with which it fits there
                plan = self._plan_release(point, grasp_quat, offset, skip=skip, floor=spot_floor)
            if plan is not None:
                release, why, floor = point, spot_why, spot_floor
                if i > 0:  # the arm could not get over the better ones
                    why = f"{why}; the arm reaches it" if why and not why.startswith(";") else \
                        f"the arm reaches it{why}"
                break
        xy = release[:2]
        moved = why if why.startswith(";") else ""
        if why and not moved:
            moved = f", moved {float(np.linalg.norm(xy - asked)):.2f} m from where asked ({why})"
        off = float(np.linalg.norm(xy - centre))
        # where on the target it lets go, for the report (on the robot releases 0.08-0.20 m to the side of a plate
        # 0.17 m across landed beside it)
        where = f", {off:.2f} m from its middle{moved}"
        shape = TargetShape.of(target.points, self._measured.bound("landing_m") / 3)
        if shape is not None:
            where += f" (it is about {shape.across():.2f} m across)"
        # Same-name objects already near the target, seen before the release with the arm not in the way of the target
        # (the landing check would take the best-scoring one, which could be one placed before).
        room = self._room_note(target_name)  # while it still holds it
        already = [d.position for d in self._detections(held)
                   if np.linalg.norm(d.position[:2] - xy) < LANDED_SEARCH_M]
        # Not the one in the hand: what lies where the arm's model has it, the reported grasp point, give or take what
        # the camera and the arm disagree by, the arm's end error and its own half size (in the simulated room
        # the cube held at the working pose was 13 cm from the hand, past HAND_RADIUS_M, and was paired with the landing)
        with contextlib.suppress(RuntimeError):
            grasp_at = self._hand_pose()[0]
            reach = self._measured.margin("camera_hand_m", "arm_end_m") + self._held_half()
            already = [a for a in already if np.linalg.norm(np.asarray(a) - grasp_at) > reach]
        half = self._held_half()  # what it holds, half its size across: one by its name seen again lies within that
        self._log_only(f"[place] before the release, {held} near it: {[np.round(a, 3).tolist() for a in already]}")
        if plan is None:
            self._no_release_here = (target_name, tuple(np.round(self._pose, 3)))  # approach will not stay for it here
            # how far and which way (on the robot the base had moved 0.55 m along the table for the cube, the
            # plate was left about 0.75 m away to the right of the left arm, and the report did not say so)
            bearing = float(np.degrees(np.arctan2(release[1], release[0])))
            way = "straight ahead" if abs(bearing) < 5 else \
                f"{abs(bearing):.0f} deg to the {'left' if bearing > 0 else 'right'}"
            arm = getattr(self._env, "arm", None)
            # which check the plan failed, said ("no safe way" alone, the policy moved the base round the table)
            checks = f"; {self._plan_why}" if getattr(self, "_plan_why", "") else ""
            raise SkillFailure(f"place: the arm cannot get over {target_name}: no safe way for the arm from here (where "
                               f"it lets go is {float(np.linalg.norm(release[:2])):.2f} m from the base, {way}"
                               f"{f'; the {arm} arm reaches for it' if arm else ''}{checks})")
        down = False  # on the way down from above the release point
        try:
            try:
                self._over_release(plan)
            except ValueError as exc:  # refused before moving; for the SDK's self-collision check, the hand turned
                # another way (on the robot two places were refused so, and the policy moved the base instead)
                other = None
                if "self-collision" in str(exc):
                    other = self._plan_release(release, grasp_quat, offset, skip=self._place_yaw(plan, grasp_quat),
                                               floor=floor)
                if other is None:
                    raise
                self._say(f"[place] {exc}; trying with the hand turned another way")
                plan = other
                self._over_release(plan)
            down = True
            # halfway between what it holds, up here, and the height it is let go at: what lies on the target stays out
            aimed, look = self._aimed(plan, xy, held, float(release[2]) - offset + PREGRASP_M / 2, floor)
            # The way down from where the arm and the torso stopped, as the robot side plans it from what it reports: the
            # plan's torso and joints were only targets (in one run the torso settled 0.035 rad off, and the robot side
            # refused the way down, "joint 5 would jump 0.46 rad"). When it does not plan from there, planned from there.
            if self._line_from_here(aimed, plan[2], floor) is False:
                again = self._plan_release(release, grasp_quat, offset, floor=floor)
                if again is not None:
                    self._log_only("[place] planned again from where the arm and the torso stopped")
                    plan = again
                    self._to_pregrasp(plan)
                    aimed, look = self._aimed(plan, xy, held, float(release[2]) - offset + PREGRASP_M / 2, floor)
            if look is not None:  # the look the descent went by, one sample per place (a second look sees the same)
                self._offset_sample(look[0], look[1], "in-hand look")
            try:
                self._down_to(aimed, plan[2], floor)
            except ValueError as exc:  # refused before the arm moved
                # The way down the look in the hand asked for is one the robot side may refuse, planning it from where
                # the arm is when the command arrives; the plan's own way down is still there, planned and checked, a
                # few centimetres to the side. In one run the look asked for 2.9 cm to the side, the robot
                # side refused it ("joint 4 would jump 0.16 rad at 100% of the path", 0.15 allowed), place gave up,
                # and the policy moved the base 10 cm and placed again, 40 s on.
                as_planned = np.asarray(plan[1], dtype=float)
                if np.allclose(aimed, as_planned):
                    raise
                self._log_only(f"[place] the robot side refused the way down the look asked for ({exc}): going down as "
                               "planned")
                aimed = as_planned
                self._down_to(aimed, plan[2], floor)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            if _out_of_time(exc):
                raise
            # nor will approach stay here for it again (the robot side refusing a descent the planner had
            # passed, approach would keep staying and place keep failing)
            self._no_release_here = (target_name, tuple(np.round(self._pose, 3)))
            if not down and not isinstance(exc, ValueError):  # stopped on its way over: back to the working pose
                self._go_home()
            short = re.search(r"stopped ([0-9.]+) cm", str(exc)) if down and isinstance(exc, RuntimeError) else None
            if short and float(short.group(1)) <= RELEASE_CONTACT_CM:
                # settled near enough to where it lets go: let go there (it is let go just above the surface)
                self._log_only(f"[place] the arm stopped {short.group(1)} cm from the release point: letting go there")
            elif short:  # on the robot, lowered beside the plate, the banana came down on the red cube
                self._lift_back()
                # what is measured, and the two things it can be, which the distance does not tell apart: the arm's
                # straight moves in free air settle up to 3.6 cm from their targets by themselves, and once
                # a banana lowered beside the plate came to rest on a cube 2.5 cm above where it was to be let go
                raise SkillFailure(f"place: coming down over {target_name}{where}, the arm stopped {short.group(1)} cm "
                                   f"from where it lets go: it settled short by itself, or {held} met something there; "
                                   f"still holding {held}") from None
            else:
                if down:
                    self._lift_back()
                raise SkillFailure(f"place: the arm cannot get over {target_name}: {exc}") from None
        try:  # where the arm's model lets go, for the landing's sample of the camera–arm offset (_offset_sample)
            released = self._hand_pose()
        except RuntimeError:
            released = None
        self.open_gripper()
        self._held = self._held_shape = None
        self._let_go = (held, self._to_world(np.array([xy[0], xy[1], float(release[2])]))[:2])
        zone = TargetShape.of(self._to_world(target.points), self._measured.bound("landing_m") / 3)
        if zone is not None:
            self._placed.append((target_name, zone))
        try:
            self._lift()
        except Exception as exc:
            if _out_of_time(exc):
                raise

        def landed_near() -> list[Detection]:  # by that name near where it was let go, and not there before (_pair)
            around = [d for d in self._detections(held) if np.linalg.norm(d.position[:2] - xy) < LANDED_SEARCH_M]
            paired = _pair([d.position for d in around], already, half)
            return [d for i, d in enumerate(around) if i not in paired]

        def lay_there() -> int:  # by that name on the target before this one was let go: as seen then, or as placed
            on_target = [a for a in already if shape is None
                         or shape.at(shape.to_edge, a[:2])[0] >= -(shape.cell + NOISE_SIGMAS * shape.noise)]
            return max(len(on_target), sum(1 for o, t, _ in self._placements if o == held and t == target_name))

        # Where it landed: with the wrist camera on, from its frame after the lift, the hand where it is;
        # else from here when the head camera sees it clear of the arm: then the arm stays, so that a pick within reach
        # goes straight on from here; otherwise from the working pose, as before.
        landed = self._landing_by_wrist(held, target_name, target, xy, already)
        # the wrist camera's landing is put where the head camera has things (through the target both saw: _wrist_shift),
        # so it carries the head camera's offset too
        source = "landing (wrist camera, as the head camera has it)" if landed is not None else "landing"
        if landed is None:
            # Where the arm's model has the arm between the camera and where it let go, the look from here shows the arm:
            # the hand goes aside first, and the landing is looked at once (in 21 of 22 places the first look,
            # a detector request and up to three closer ones, came back with nothing but the arm)
            try:
                covered = self._own_arm_over(self._view(), np.array([xy[0], xy[1], float(release[2]) - offset]))
            except SkillFailure:
                covered = False
            near = [] if covered else [d for d in landed_near() if not self._arm_hides(d)]
            if not near and self._hand_aside():  # the hand over the target hid it: out of the line of sight first
                near = [d for d in landed_near() if not self._arm_hides(d)]
            if not near:
                self._go_home()
                near = landed_near()
            if not near:  # not singled out (one against another can be one mask): how many lie on it now, and before
                before = lay_there()
                now = self._counted_on(held, target_name, target)
                if now is not None and now > before:
                    self._placements.append((held, target_name, self._to_world(np.array([xy[0], xy[1], float(release[2]) - offset]))))
                    self._say(f"[place] released {held} {low:.2f} m above {target_name}{where}{below} (the camera counts {now} "
                              f"{held}{'' if now == 1 else 's'} on it now, {before} before{self._task_as_seen(target_name, target)})")
                    return
                count = "" if now is None else f" (the camera counts {now} on {target_name}, {before} before{self._task_as_seen(target_name, target)})"
                self._say(f"[place] released {held} {low:.2f} m above {target_name}{where}; gripper empty; placement unconfirmed: "
                          f"{held} not seen where it was released{count}")
                return
            seen = min(near, key=lambda d: float(np.linalg.norm(d.position[:2] - xy)))
            landed = seen.position
            on_it, lies = self._seen_on(seen, target_name)
        else:
            seen, on_it, lies = None, None, ""
        self._landing_errors.append(float(np.linalg.norm(landed[:2] - xy)))
        self._measured.add("landing_m", self._landing_errors[-1])
        if released is not None:
            self._landing_sample(held, landed[:2], released, half, source)
        self._log_only(f"[place] {held} landed at {np.round(landed[:2], 3).tolist()}, {self._landing_errors[-1] * 100:.1f} cm from "
                       f"{np.round(xy, 3).tolist()}, where it was aimed")
        # On it or beside it. Three readings of that one thing: whether what was let go rests on the target as the VLM sees
        # the view; how many by its name the VLM counts on the target, against how many lay there before; and the depth,
        # its middle off the target's extent by more than that is known to (its grid and its own noise). The VLM's word
        # stands when its two readings agree, or when it gave only the one; when they disagree it has not said, and the
        # depth does, as when it cannot be asked. (On the robot, let go 0.04 m from the plate's middle, the
        # cube came to rest on the table against the plate's rim. "Is it resting on the plate?": yes, the answer to every
        # one of the ten landings asked till then; none counted on the plate; by depth beside it. place went by the yes and
        # listed the cube as placed, and the policy went on to the other cube. Asked again with the landing said beside, it
        # went back for this one.)
        by_depth = shape is None or shape.at(shape.to_edge, landed[:2])[0] >= -(shape.cell + NOISE_SIGMAS * shape.noise)
        before = lay_there()
        # asked only where the VLM's "on it" and the depth disagree: agreeing, they stand whatever the count says (below),
        # and its number is no more passed on then (a detector request and a question less at nearly every place)
        now = self._counted_on(held, target_name, target) if on_it is not None and on_it != by_depth else None
        counted = None if now is None else now > before  # one more of them on it than before
        on = by_depth if on_it is None or counted not in (None, on_it) else on_it
        if on_it is not None and (on_it != by_depth or counted not in (None, on_it)):
            self._log_only(f"[place] {held} on {target_name}? the camera: {'yes' if on_it else 'no'} ({lies}); it counts "
                           f"{now} on it, {before} before; by depth {'on' if by_depth else 'beside'} it: "
                           f"{'on' if on else 'beside'} it, by "
                           f"{'the camera' if counted in (None, on_it) else 'depth, the camera not agreeing with itself'}")
        camera = f" (the camera shows it {lies})" if on_it is not None else ""
        # The VLM's count checks its own "on it": agreeing, it adds nothing, and its number is not passed on (how many
        # the robot has put there the run knows itself: [placed so far]). In two trial runs, of four landings it
        # counted two wrongly, "2" for the one cube let go; the policy, told "counts 2 purple cubes on blue plate now",
        # went checking the cubes with find instead of calling done, and called done when asked again without that
        # number. Not agreeing with its "on it", the two are said side by side, as before, and the depth decides.
        if now is not None and counted != on_it:
            camera = camera[:-1] + f"; counts {now} {held}{'' if now == 1 else 's'} on {target_name} now)"
        if not on:
            raise SkillFailure(f"place: {held} landed beside {target_name}{camera}, "
                               f"{np.linalg.norm(landed[:2] - centre):.2f} m from its middle"
                               f"{f' (it is about {shape.across():.2f} m across)' if shape is not None else ''}, at "
                               f"{np.round(self._to_world(landed), 2).tolist()}; released{where}{room}")
        self._placements.append((held, target_name, self._to_world(landed)))
        if seen is not None and len(seen.points) >= MIN_POINTS:  # as it was seen where it landed (_lying_there)
            self._landed_shapes.append((self._placements[-1][2], self._to_world(seen.points)))
        if on_it is None:  # no VLM asked where it lies (or the wrist camera saw the landing): its count, when it can be asked
            now = self._counted_on(held, target_name, target)
            if now is not None:
                camera = f" (the camera counts {now} {held}{'' if now == 1 else 's'} on {target_name} now)"
        # what it has just seen resting on the target is not asked of again for the task (_each_seen_on)
        task = self._task_as_seen(target_name, target, just_seen=lies if on_it else None)
        if task:
            camera = (camera[:-1] if camera else " (the camera") + task + ")"
        self._say(f"[place] released {held} {low:.2f} m above {target_name}{where}{below}{camera}")

    def _task_as_seen(self, target_name: str, target: Detection, just_seen: str | None = None) -> str:
        """"; it sees the task done" or "; it does not see the task done yet", for place to say inside what the camera
        shows: in one run the policy, asked again where it searched on with both bricks
        placed, called done with it said there, and passed it by on a line of its own.
        As the VLM judges the task line by what it says lies on the target (name_check.init_done_check). When the run
        itself has put things on the target, that is not enough and not needed alone: the run's own record of what it
        put where has to complete the task line (name_check.init_record_check), and the camera to confirm it, by the
        VLM's words, or, when they do not say it, by each thing put there pointed at and seen resting on the target
        (_each_seen_on; `just_seen`: where the VLM has just said the last of them lies, seen on the target, not asked
        again). The VLM's words alone went wrong both ways: "two rectangular erasers: one green and one
        purple", both cubes on the plate, not done; "one
        green cube on the blue plate. There are no other items on the plate", done (the purple cube
        still on the table; the policy went on with it all the same). "" when there is no task line, or no VLM to
        ask or the target not in view and nothing put there by the run."""
        check, task = getattr(self, "done_check_fn", None), os.environ.get("ASTRIBOT_TASK", "").strip()
        if not task:
            return ""
        judge = getattr(self, "record_check_fn", None)
        recorded = judge is not None and any(t == target_name for _, t, _ in self._placements)
        record = [(thing, t) for thing, t, _ in self._placements]
        told = "; ".join(f"{thing} on {t}" for thing, t in record)
        if recorded and not judge(task, record):
            # The run has put things on it and its own record does not complete the task line: not done, whatever the
            # camera's words would say, and they are not asked for (asked first and then set
            # aside: at every place but a run's last, a picture and two questions for nothing)
            self._log_only(f"[place] by what this run put where ({told}) the task is not done yet")
            self._task_done_seen = False
            return "; it does not see the task done yet"
        seen = self._target_box(target_name, target) if check is not None else None
        done, said = (None, "") if seen is None else check(seen[0], seen[1], target_name, task)
        if seen is not None:
            self._log_only(f"[place] on {target_name}, as the VLM says: {said!r}; the task done: {done}")
        if recorded:
            # the record completes the task line: the camera has to confirm it, by its words for what lies there or by
            # each thing pointed at and seen on the target
            if done:
                self._log_only(f"[place] by what this run put where ({told}) the task is done, and the VLM's words say so")
            else:
                done = self._each_seen_on(target_name, told, just_seen)
        if done is not None:
            self._task_done_seen = bool(done)  # for find, until something is picked again (_placed_when_done)
        return "" if done is None else ("; it sees the task done" if done else "; it does not see the task done yet")

    def _each_seen_on(self, target_name: str, told: str, just_seen: str | None = None) -> bool:
        """Whether every thing the run put on `target_name` is seen resting on it now: each pointed at in the current
        view where the run put it (_pointed_at: no depth on it is needed, and no name is said to the VLM) and asked of
        as place asks of what it has just let go (name_check.init_on_check). `just_seen`: where the VLM has just said
        the last thing put there lies, seen resting on the target: that one is not asked of again. `told`: the run's
        record, for the log. In one run, both cubes on the plate, "two rectangular erasers: one green and one
        purple" to the VLM, the task line (cubes) not met by those words, and the policy checked on until the operator stopped
        the run. In another, asked through _detections, which wants depth on a thing, the green cube half out of
        the view's left edge was "not seen where it was put", and the run went the same way."""
        check = getattr(self, "on_check_fn", None)
        here = [(thing, np.asarray(q, dtype=float)) for thing, target, q in self._placements if target == target_name]
        if check is None or not here:
            return False
        lying = []
        for k, (thing, q) in enumerate(here):
            if just_seen is not None and k == len(here) - 1:  # place has just pointed at it and seen it on the target
                lying.append(f"{thing} {just_seen}")
                continue
            # Under a thing the run put on the target since (_over): it is not in view, and it is there, holding up
            # the one on it, which is asked of in its own turn. On the robot, the purple cube let go onto
            # the green one, "one purple cube resting on a green base" to the VLM, no mask by "green cube" where it
            # was put, "not said done"; the policy checked on ten calls, four of them a turn of the head each.
            covering = next((other for other, p in here[k + 1:] if self._over(p, q)), None)
            if covering is not None:
                lying.append(f"{thing} under {covering}")
                continue
            at = self._pointed_at(thing, q)
            if at is None:
                self._log_only(f"[place] by what this run put where ({told}) the task would be done, but {thing} is not "
                               f"in view where it was put on {target_name}: not said done")
                return False
            on, lies = check(at[0], at[1], target_name)
            if not on:
                self._log_only(f"[place] by what this run put where ({told}) the task would be done, but {thing} is not "
                               f"seen resting on {target_name} now ({lies or 'the camera could not be asked'}): not "
                               "said done")
                return False
            lying.append(f"{thing} {lies}")
        self._log_only(f"[place] by what this run put where ({told}) the task is done, and each is seen resting on "
                       f"{target_name} now ({'; '.join(lying)}): done, whatever the VLM calls them")
        return True

    def _pointed_at(self, thing: str, q: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """The current view and the box in it round the thing the run put at `q` (episode frame): of SAM3's masks for
        its name, the one that covers where the camera's line to `q` meets the image, or lies nearest to it, no
        farther than the mask is large (the run's own error in where it put a thing is no more than the thing's
        size: it measured the landing). None when the point is not in the image or no mask by the name lies there.
        The thing is known by where the run put it: no depth on it is asked for, nor what it looks like."""
        try:
            view = self._view()
            rgb = view["images"]["rgb"]
            k, cam = np.asarray(view["intrinsics"], dtype=float), np.asarray(view["pose_mat"], dtype=float)
            c = (self._to_base(np.asarray(q, dtype=float))[:3] - cam[:3, 3]) @ cam[:3, :3]
            if c[2] <= 0.0:
                return None
            u, v = k[0, 0] * c[0] / c[2] + k[0, 2], k[1, 1] * c[1] / c[2] + k[1, 2]
            results = self.sam3_seg_fn(rgb, text_prompt=thing)
        except (SkillFailure, RuntimeError, KeyError, TypeError, ValueError):
            return None
        best = None
        for result in results:
            if float(result["score"]) < SAM3_MIN_SCORE:
                continue
            vv, uu = np.nonzero(np.asarray(result["mask"]).astype(bool))
            if not len(vv):
                continue
            off = float(np.min(np.hypot(uu - u, vv - v)))
            size = float(max(uu.max() - uu.min(), vv.max() - vv.min(), 1))
            if off <= size and (best is None or off < best[0]):
                best = (off, (int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())))
        return None if best is None else (rgb, best[1])

    def _target_box(self, target_name: str, target: Detection) -> tuple[np.ndarray, tuple] | None:
        """The current view and the box round `target_name` in it, the one seen nearest where it was; None when it is not
        in view."""
        try:
            seen = [d for d in self._detections(target_name) if np.asarray(d.mask).any()]
            rgb = self._view()["images"]["rgb"]
        except (SkillFailure, KeyError, TypeError):
            return None
        if not seen:
            return None
        here = min(seen, key=lambda d: float(np.linalg.norm(d.position[:2] - np.asarray(target.position)[:2])))
        v, u = np.nonzero(np.asarray(here.mask).astype(bool))
        return rgb, (int(u.min()), int(v.min()), int(u.max()), int(v.max()))

    def _counted_on(self, name: str, target_name: str, target: Detection) -> int | None:
        """How many `name` lie on `target_name` as the VLM counts them in the current view (name_check.init_count_check),
        the target boxed where it is seen now, the one nearest where it was; None when it cannot be asked or the target
        is not in view."""
        count = getattr(self, "count_check_fn", None)
        seen = self._target_box(target_name, target) if count is not None else None
        if seen is None:
            return None
        n, answer = count(seen[0], seen[1], name, target_name)
        self._log_only(f"[place] {name} on {target_name}, as the VLM counts them: {answer!r}")
        return n

    @staticmethod
    def _over(upper: np.ndarray, lower: np.ndarray) -> bool:
        """Whether a thing seen at `upper` lies on one seen at `lower` (both in one frame): higher than it by at least as
        much as it lies to the side of it. Beside it on one surface, it lies its own size to the side and no higher;
        resting on it, the other's height higher and less than half of that to the side, or it would not rest there.
        No size of either is asked for."""
        rise = float(upper[2] - lower[2])
        return rise > 0.0 and float(np.linalg.norm(np.asarray(upper)[:2] - np.asarray(lower)[:2])) <= rise

    def _seen_on(self, det: Detection, target: str) -> tuple[bool | None, str]:
        """Whether what was let go (`det`, in the current view) rests on `target` as the VLM sees the view, and where it
        says it lies (name_check.init_on_check); (None, "") when there is no VLM to ask or it cannot be asked. Let go
        onto what lies on the target, it is asked of the same way: of a frame with the purple cube on the
        green one on the plate the model said yes, "on top of", and no of the cube under it, of which a sliver shows."""
        check = getattr(self, "on_check_fn", None)
        if check is None or not np.asarray(det.mask).any():
            return None, ""
        try:
            rgb = self._view()["images"]["rgb"]
        except (SkillFailure, KeyError, TypeError):
            return None, ""
        v, u = np.nonzero(np.asarray(det.mask).astype(bool))
        on_it, lies = check(rgb, (int(u.min()), int(v.min()), int(u.max()), int(v.max())), target)
        if on_it is None:
            self._log_only(f"[place] could not ask where it lies ({lies}): by depth")
            return None, ""
        return on_it, lies

    def release(self) -> None:
        self.open_gripper()
        self._held = self._held_shape = None
        self._release_plan = None

    def done(self, summary: str = "") -> None:
        print(f"{TASK_DONE_SENTINEL} {summary}")


# The documentation the policy was trained with, verbatim (see the module docstring).
for _name, _doc in _load_docs().items():
    getattr(AstribotSkillApi, _name).__doc__ = _doc
# ... and approach's signature as trained: approach also takes other_than as find does (the policy once passed it), which
# the documentation leaves out so that the prompt stays the trained one; its refusal for several objects by one name
# says so.
_trained = inspect.signature(AstribotSkillApi.approach)
AstribotSkillApi.approach.__signature__ = _trained.replace(
    parameters=[p for p in _trained.parameters.values() if p.name != "other_than"])


__all__ = ["AstribotSkillApi", "SkillFailure"]
