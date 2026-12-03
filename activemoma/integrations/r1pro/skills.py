"""Macro skills with local checks for the R1Pro on BEHAVIOR-1K.

Each skill chains R1ProControlApi primitives, then checks its own
postcondition. A failed check raises SkillFailure naming the skill and the reason. With
``replan_on_failure_only`` the agent is asked for a repair block only when that happens, and a program
that reaches its goal calls ``done()``, which ends the trial without another model call.

The physical choices are arguments: ``approach`` picks the stance, ``pick`` the grasp candidate and ``place``
the release height. These are what training tunes. Everything is perception-based, as in R1ProControlApi,
except that ``go_to`` drives by the house's room map, as a home robot with a labelled map would.
"""

from __future__ import annotations

import contextlib
import functools
import io
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch

from activemoma.integrations.base_api import TASK_DONE_SENTINEL
from activemoma.integrations.r1pro.control import R1ProControlApi
from activemoma.integrations.r1pro.stances import ring_stance, table_edge_stance
from activemoma.integrations.r1pro.utils import backproject_depth, obs_get_rgb_depth

ARM = 0  # left arm
# Base-to-object distance past which the arm cannot reach the object. The radio oracle grasps from
# about 1.03 m on turning_on_radio instance 1, so this stays above that.
REACH_M = 1.2
# After an approach, a fresh estimate this far from the approached object is another object of the same name, not a
# better view of it: an approach that stopped 7.6 m short of a wicker basket reported it within reach, having seen
# something basket-like nearby. Objects do not move while the base approaches them.
SAME_OBJECT_M = 1.0
STANCE_TOL_M = 0.2  # navigate_to_pose falls back to a point short of an unreachable goal and still succeeds
PLACED_MARGIN_M = 0.02  # slack around a target's footprint when telling objects already placed there
PLACED_OBJECT_RADIUS_M = 0.12  # around an object seen on its target after a confirmed place, kept out of searches
ROBOT_RADIUS_M = 0.32  # detections centred this close to the base are the robot itself (its base read as a "trash can"
# at 0.16 m); wider would also hide an object dropped right in front of it
HAND_RADIUS_M = 0.2  # ... or, while it holds something, this close to the gripper
TURN_STEP_RAD = 0.5  # heading change between looks when searching on the spot
# Variants of a requested stance tried, in order, when the robot cannot stand at the requested one.
STANCE_TURNS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 90.0, -90.0)
STANCE_SLIDES_M = (0.0, 0.15, -0.15, 0.3, -0.3)
# Sides of a support tried for an object on it, nearest the object first (stances.table_edge_stance).
EDGE_SIDES = 3
# Stances an approach drives to at most, in that order, when the base cannot get to one (nothing in the way of
# standing there, but no free path to it: the drive stops short).
STANCE_TRIES = 3
# SAM3 score a detection needs. In B1K views, objects in plain sight score 0.45-0.94 and false
# detections 0.13-0.17 (a chair taken for a "trash can"); objects too small to tell (cans 3 m away) score < 0.05.
SAM3_MIN_SCORE = 0.3
SAM3_SURE_SCORE = 0.7  # a search stops at a view this confident; otherwise it keeps the best view of a full circle
# SAM3 scores an object low when its colour is unusual for the name: orange cans of soda scored 0.14-0.25 as "can of
# soda" and 0.57-0.71 as "orange can of soda", blue ones 0.91. When no detection of a name is confident,
# each weak one (at least SAM3_WEAK_SCORE) is asked about again with its own colour before the name; an answer of
# at least SAM3_RECOLOUR_SCORE covering the same pixels (IoU >= SAM3_RECOLOUR_IOU) stands for it (_recolour).
SAM3_WEAK_SCORE = 0.08
SAM3_RECOLOUR_SCORE = 0.5
SAM3_RECOLOUR_IOU = 0.5
# SAM3 mixes up names that share a word: cans of soda scored up to 0.6 as a "trash can", and asked again with their
# colour ("blue trash can", _recolour) up to 0.8, so find() took cans for the trash can.
# Scores cannot settle it: on orange cans "orange can of soda" and "orange trash can" score alike, and
# sandals score higher as "sneaker" than as "sandal" (a score rule hid every sandal). Size can. An object
# handled this episode (picked, or a placement target) has a measured size. A confident detection of a name whose own
# objects have been handled and measured, that does not have their size but has the size of another handled kind
# (every sorted extent within HANDLED_SIZE_RATIO) and that SAM3 also takes for that kind, is that object (_lookalike).
# A name never handled keeps all its detections: sandals before the first sandal is picked, the trash can before the
# first placement. Full turns in the living room and kitchen of instances 26, 27, 30, 33, 34 and 39, both sizes known:
# 80 of 98 cans seen as "trash can" dropped, no real trash can (0/94) and no can of soda (0/210).
HANDLED_SIZE_RATIO = 1.6
# find(..., other_than=...) and search(..., other_than=...) pass over detections this close to the given positions, to
# find another object of the same name: the corridor has two white cubby shelves and only one is the hall tree (from
# the corridor's north half, where 17 of the 20 public test instances start, the other one scored higher), and a can
# taken for the trash can can be passed over the same way. Detections on one large piece of furniture spread over
# about a metre. A smaller object is passed over only within OTHER_THAN_SIZE_FRACTION of its own size, and at least
# OTHER_THAN_MIN_M (_passed_radius): four mousetraps lie within 0.6 m of each other on one cabinet, and 1 m around one
# passed over all of them (mousetraps instance 26).
OTHER_THAN_M = 1.0
OTHER_THAN_MIN_M = 0.15
OTHER_THAN_SIZE_FRACTION = 0.6
# The instance seen before goes first among confident detections of its name (approach and pick stay on the same can),
# but only within this distance of its last estimate; farther away the scores decide (a trash can pushed 0.7 m while
# placing left its old estimate next to a can).
MEMORY_MATCH_M = 0.3
# Torso joint 1/2 positions that lower the head camera's view in steps (find_object_torso_rotate).
TILTS = ((0.0, 0.0), (-0.3, 0.5), (-0.6, 1.0), (-0.9, 1.5))
# One step up from level (the upper torso leaning back a little), for a target seen only higher up: a tree close by,
# its trunk filling the level view (find_object_torso_rotate).
# find_object_torso_rotate folds the torso five steps deep (torso_joint2 up to 2.5 rad past where it starts) only
# for an object known to lie below LOW_TARGET_M and within NEAR_TARGET_M: a can on the floor 0.65 m from the base,
# and a mousetrap on a cabinet top (0.89 m) 0.4-0.6 m away, show only there ("out of view" 4 times in
# bench_6960fc63 instance 33 with 0.4 m; mousetraps_a8fdfa21 instance 26 fell from 1.0 to 0.17). Otherwise
# torso_joint2 stops at TILTS' last step: by a tree, whose estimate lies in its crown (1.4-3.4 m in the eggs runs),
# the deep fold left the torso at 2.26 rad for good.
LOW_TARGET_M = 1.2
NEAR_TARGET_M = 1.2
# A detection whose mask reaches this close to the bottom of the image is cut off by it (pick: _centre_in_view).
EDGE_ROWS = 3
# Joint speed of the last stretch of a grasp, from over the object down to it. The hand passes a few centimetres from
# the object there; at the general MAX_JOINT_SPEED (0.5 rad/s) a finger tipped a standing can over.
GRASP_SPEED = 0.15  # rad/s
SMALL_OBJECT_M = 0.12  # objects narrower than this (a can) are grasped over the centre of their top (see _centred)
# Top-down grasps of elongated objects (a shoe, a radio) are turned to close across the narrow side (see _aligned):
# objects whose longer horizontal side is at least ALIGN_MIN_M and ALIGN_ASPECT times the shorter one.
ALIGN_MIN_M = 0.10
ALIGN_ASPECT = 1.3
# A failed pick says how close the hand got to the grasp point when every try stopped farther than this (the reach
# aims for 8 mm): a mousetrap 0.59 m from the base was missed 7 times in a row, one 0.38 m away was held at once.
GRASP_MISS_REPORT_M = 0.015
# Grasp points are kept at least this far above the object's lowest points (_above_support): over a mousetrap 2 cm
# thick on a cabinet, a grasp at its top brought the fingertips onto the cabinet; the hand stopped 3 cm high and 3.7
# cm short and closed on nothing. A target 2.4 cm above the trap's bottom held it (mousetraps instance 26, grasp debug).
GRASP_ABOVE_BOTTOM_M = 0.024
# The planner's own navigation, the last resort of _drive, is given up when the base has not moved for
# NAV_STALL_STEPS control ticks (10 s of robot time; r1pro_b1k.py NAV_STALL_*), and in any case after NAV_MAX_STEPS.
NAV_STALL_STEPS = 300
NAV_MAX_STEPS = 6000
# The map path is driven in unchecked straight stretches; one in which the base covers less than this fraction of
# the way (blocked by something the map does not have) ends it. Driving on blindly, every later stretch's waypoints
# each waited out their 10 control ticks with the base standing still: searches of 31k steps (15 min), now ~2k.
MAP_STRETCH_MIN_PROGRESS = 0.3
# How far the base looks for a way out: from a spot the map does not connect (_follow_map_path), or from a pose the
# planner's check finds in contact (_unstick).
ESCAPE_RADII_M = (0.25, 0.5, 0.75)
# A blocked map path stretch is tried again ending this far to either side of its end (_follow_map_path): the map
# path ran 0.28 m from a round bush 1.8 m across whose collision shape the base could not pass that close, with free
# poses 0.15-0.2 m farther out (eggs instance 27).
LATERAL_SHIFTS_M = (0.15, -0.15, 0.3, -0.3)
# A base motion that starts in contact with something (the robot came to rest against a can) may still collide in its
# first CONTACT_EXIT_STEPS configurations (5 cm or 0.1 rad apart) while it leaves the contact; one that collides for
# longer goes on through the object (skills.py _clear).
CONTACT_EXIT_STEPS = 3
# Simulation steps one call of a skill may take (30 steps are 1 s of robot time): about twice the longest call that
# succeeded among 3698 logged calls, so that the limit stops calls that are stuck and not slow ones that would have
# succeeded. search gets SEARCH_STEPS_PER_SPOT for each spot of the room it searches (a spot takes ~1700 steps, at
# most ~3500 in the logs).
SKILL_STEP_LIMITS = {"go_to": 3000, "find": 3000, "pick": 5000, "approach": 8000, "place": 15000, "release": 1000}
SEARCH_STEPS_PER_SPOT = 6000
# A placement target seen this far from where it was before the release was pushed while placing (a light trash
# can shoved by the hand lowering an object below its rim): where the object lies is judged against it as it is now.
TARGET_PUSHED_M = 0.1
# The centre is estimated from the target's visible part, which changes once the arm no longer hides some of it: a
# shift up to this fraction of the target's visible width is estimate noise, not a push (a 1 m wide shelf "was pushed
# 0.16 m").
PUSH_NOISE_FRACTION = 0.2
# ... but no hand pushes a target this far: a detection that far off is another object taken for the target (a "trash
# can" 3.57 m away after a placement), and the placement stays unconfirmed.
TARGET_PUSH_MAX_M = 1.0
# Objects like the held one already in view near the target before the release (another can lying next to the trash
# can) are not where it landed: after the release, detections this close to one of them are left out (a can in
# the trash can was reported "landed beside" it, another can having been seen there).
ALREADY_SEEN_M = 0.1
# Joint speed of moves that keep the hand clear of objects: tucking the arm, tilting the view, swinging the hand over
# an object before a grasp. Moves near objects keep the env's 0.5 rad/s, and the last stretch of a grasp GRASP_SPEED.
FREE_SPEED = 1.2  # rad/s
TORSO_UPRIGHT_TOL_RAD = 0.02  # check all four joints after settling, including held joints
TORSO_UNFOLD_BACK_RAD = -1.1  # within joint1's -1.1345 rad limit; clear the folded upper body
# torso_joint2 beyond this is the forward fold the unfold recovery is for. It was 1.5; a torso stuck at 1.45 and 1.26
# rad next to a tall shelf then failed every later skill.
TORSO_FOLDED_RAD = 1.0
# How far the base backs off, straight back, when the torso cannot straighten where it is (_upright).
TORSO_BACK_OFF_M = (0.2, 0.35)


class SkillFailure(RuntimeError):  # noqa: N818 - the name the model reads in prompts and errors
    """A skill's postcondition did not hold; the message names the skill and the reason."""


def _skill(method):
    """Run a skill with its primitives' prints and warnings sent to the process log, not the program output.

    The program output is what the model reads after a failure, so it carries only the skills' own one-line
    reports (written with self._say) and the error that stopped the program, which the sandbox prints after
    the skill has returned. Fewer tokens to prefill on every replanning call.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self._out, log = sys.stdout, io.StringIO()
        self._epoch = getattr(self, "_epoch", 0) + 1  # one per skill call: the planner's world model is kept per call
        env = self._env
        if getattr(self, "_episode", None) != getattr(env, "_resets", 0):
            self._forget()
        t0, steps0 = time.perf_counter(), getattr(env, "_step_count", 0)
        # The skill's simulation-step limit (SKILL_STEP_LIMITS), enforced by the env's step(). Once it is reached
        # every further step is refused, so whatever the skill does with that error, the call ends as a
        # SkillFailure that says so and what the skill was doing (self._doing).
        limited = hasattr(env, "skill_step_limit")
        self._skill_steps0, self._doing = steps0, ""
        self._blocked_at = None  # where this call's base motion last found its way blocked (_follow_map_path)
        if limited:
            env.skill_step_limit = steps0 + SKILL_STEP_LIMITS.get(method.__name__, SEARCH_STEPS_PER_SPOT)
            env.limit_hit = None
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = method(self, *args, **kwargs)
        except Exception:
            if limited and env.limit_hit == "skill":
                raise self._out_of_steps(method.__name__) from None
            raise
        else:
            if limited and env.limit_hit == "skill":
                raise self._out_of_steps(method.__name__)
            return result
        finally:
            if limited:
                env.skill_step_limit = None
            if sys.__stdout__ is not None:
                elapsed = time.perf_counter() - t0  # wall clock, simulation included
                steps = getattr(self._env, "_step_count", 0) - steps0
                sys.__stdout__.write(f"{log.getvalue()}[{method.__name__}] took {elapsed:.1f} s, {steps} sim steps\n")
                sys.__stdout__.flush()
    return wrapper


class R1ProSkillApi(R1ProControlApi):
    """Find / approach / pick / release / done, each checking its own result."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Last successful estimate per object. Objects are static until picked, and SAM3 scores for a small,
        # distant object hover around the threshold, so skills reuse these instead of re-detecting.
        self._pos: dict[str, np.ndarray] = {}
        self._points: dict[str, np.ndarray] = {}
        self._out = sys.stdout  # the program output while a skill runs (see _skill)
        # The held object: name, height of the gripper above the object's bottom, and the grasp orientation (xyzw).
        self._held: tuple[str, float, np.ndarray] | None = None
        # Footprints of the targets objects were placed in or on; detections inside them are not offered again.
        self._placed: list[dict[str, Any]] = []
        self._sizes: dict[str, np.ndarray] = {}  # measured sizes of the objects handled this episode (_lookalike)
        self._other_than: list[np.ndarray] = []  # positions the current find/search passes over (_passed_radius)
        self._episode = getattr(self._env, "_resets", 0)
        if hasattr(self, "sam3_seg_fn"):  # every primitive detects through this; see _sam3_ranked
            self._sam3_raw, self.sam3_seg_fn = self.sam3_seg_fn, self._sam3_ranked
        self.sam3_score_threshold = max(self.sam3_score_threshold, SAM3_MIN_SCORE)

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

    # ------------------------------------------------------------------ helpers

    def _say(self, message: str) -> None:
        print(message, file=self._out)

    def _forget(self) -> None:
        """Start an episode with no object memory. The API outlives env resets (a rollout server runs many episodes
        in one process): positions, placed-object zones and a held object from the last episode are wrong in the
        next, and an old trash-can estimate next to a can made find() take the can."""
        self._episode = getattr(self._env, "_resets", 0)
        self._pos.clear()
        self._points.clear()
        self._placed.clear()
        self._sizes.clear()
        self._held = None

    def _base_distance(self, pos: np.ndarray) -> float:
        robot_pos, _, _ = self.get_robot_position()
        return float(np.linalg.norm(np.asarray(pos)[:2] - robot_pos[:2]))

    def _near_distance(self, name: str, pos: np.ndarray) -> float:
        """Base distance to the nearest of the object's points (10th percentile, against depth noise), or to its
        position when no points are known."""
        points = self._points.get(name)
        if points is None or not len(points):
            return self._base_distance(pos)
        base, _, _ = self.get_robot_position()
        return float(np.percentile(np.linalg.norm(points[:, :2] - np.asarray(base)[:2], axis=1), 10))

    def _locate(self, skill: str, name: str) -> np.ndarray:
        """Position of an object in the current view; raises SkillFailure if SAM3 does not find it."""
        try:
            pos, _, _, points, _ = self.get_object_pose(name)
        except ValueError as exc:
            raise SkillFailure(f"{skill}: {name} not detected in view ({exc})") from None
        if pos is None:
            raise SkillFailure(f"{skill}: {name} detected only with low confidence")
        self._pos[name], self._points[name] = np.asarray(pos), np.asarray(points)
        return self._pos[name]

    @contextlib.contextmanager
    def _passing_over(self, name: str, other_than: list | None):
        """While a find or search runs, detections near these positions are left out (_sam3_ranked, _passed_radius);
        an estimate of `name` there is forgotten, so neither the search nor a later approach goes back to it."""
        points = [] if other_than is None else np.atleast_2d(np.asarray(other_than, dtype=float))
        if len(points) and points.shape[1] not in (2, 3):
            raise SkillFailure(f"other_than takes positions [x, y] (or a list of them), not {other_than!r}")
        self._other_than = [p[:2] for p in points]
        known = self._points.get(name)
        reach = OTHER_THAN_M if known is None or len(known) < 10 else _passed_radius(known)
        if name in self._pos and any(np.linalg.norm(self._pos[name][:2] - p) < reach for p in self._other_than):
            self._pos.pop(name)
            self._points.pop(name, None)
        try:
            yield
        finally:
            self._other_than = []

    def _known(self, skill: str, name: str) -> np.ndarray:
        """Last estimated position of an object, detecting it now if it has not been located yet."""
        return self._pos[name] if name in self._pos else self._locate(skill, name)

    def _support_near(self, support: str, near: np.ndarray) -> None:
        """Of the support's confident detections in view, the one whose points come nearest the object (`near`)
        becomes its estimate (points cleaned as get_object_pose does). The remembered support is the one of the last
        approach: by a row of cabinets it put the stance in front of the previous one (setting_mousetraps instance
        28, dde95f39). With none in view the estimate stays as it was."""
        import open3d as o3d

        rgb, depth = obs_get_rgb_depth(self._env.get_observation())
        depth = depth.cpu().numpy()
        valid = ~np.isnan(depth)
        K, T = np.asarray(self.get_camera_intrinsics()), self.get_camera_pose()
        best = None
        for r in self.sam3_seg_fn(rgb.cpu().numpy()[..., :3], text_prompt=support):
            if r["score"] < self.sam3_score_threshold:
                continue
            pts = backproject_depth(np.asarray(r["mask"]).astype(bool) & valid, depth, K, T)
            if len(pts) < 20:
                continue
            gap = float(np.min(np.linalg.norm(pts[:, :2] - np.asarray(near)[:2], axis=1)))
            if best is None or gap < best[0]:
                best = (gap, pts)
        if best is None:
            return
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(best[1])
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if len(cloud.points) < 20:
            return
        self._pos[support] = np.asarray(cloud.get_oriented_bounding_box().center)
        self._points[support] = np.asarray(cloud.points)

    def _sam3_ranked(self, rgb: np.ndarray, text_prompt: str) -> list[dict[str, Any]]:
        """SAM3 detections for the primitives, which all take the top-scoring one and ignore those under the score
        threshold. Of the confident ones, these are dropped: the robot itself and what it holds, and objects already
        placed in or on a target (several toys of one kind, one already in the box). When several remain, the one
        nearest the object's last estimate goes first (within MEMORY_MATCH_M of it), so approach and pick stay on the
        same instance. Detections of another kind of object handled this episode are dropped too (_lookalike)."""
        results = self._recolour(rgb, text_prompt, self._sam3_raw(rgb, text_prompt=text_prompt))
        strong = [r for r in results if r["score"] >= self.sam3_score_threshold]
        if not strong:
            return results
        zones = [z for z in self._placed if z["target"] != text_prompt]
        memory = self._pos.get(text_prompt)
        base, _, _ = self.get_robot_position()
        hand = self.get_current_eef_pose(arm=ARM)[0] if self._held is not None else None
        _, depth = obs_get_rgb_depth(self._env.get_observation())  # same state as rgb: nothing stepped since
        depth = depth.cpu().numpy()
        valid = ~np.isnan(depth)
        K, T = np.asarray(self.get_camera_intrinsics()), self.get_camera_pose()
        kept, asked = [], {}
        for r in strong:
            pts = backproject_depth(np.asarray(r["mask"]).astype(bool) & valid, depth, K, T)
            if len(pts) == 0:
                continue
            c = np.median(pts, axis=0)
            if np.linalg.norm(c[:2] - np.asarray(base)[:2]) < ROBOT_RADIUS_M:
                continue
            if hand is not None and np.linalg.norm(c - hand) < HAND_RADIUS_M:
                continue
            # The object at a given position: its centre near it, or any of its points (a tree 19 m off, its points
            # sparse in the crown, kept its median 0.5 m and more from the position reported for it, and was found
            # three times over with other_than=[it], eggs3_92b51813 instance 47).
            if self._other_than and any(
                    np.linalg.norm(c[:2] - p) < _passed_radius(pts)
                    or float(np.min(np.linalg.norm(pts[:, :2] - p, axis=1))) < OTHER_THAN_MIN_M
                    for p in self._other_than):
                continue
            if any(_in_zone(z, c) for z in zones) or self._lookalike(rgb, text_prompt, r, pts, asked):
                continue
            kept.append((r, c))
        if memory is not None and len(kept) > 1:
            gaps = [float(np.linalg.norm(c[:2] - memory[:2])) for _, c in kept]
            i = int(np.argmin(gaps))
            if gaps[i] <= MEMORY_MATCH_M:
                kept[i][0]["score"] = max(r["score"] for r, _ in kept)
                kept.insert(0, kept.pop(i))  # ties go to the first, which is now the instance seen before
        weak = [r for r in results if r["score"] < self.sam3_score_threshold]
        return [r for r, _ in kept] + weak

    def _lookalike(self, rgb: np.ndarray, name: str, r: dict[str, Any], pts: np.ndarray,
                   asked: dict[str, list]) -> bool:
        """Whether a confident detection of `name` is an object of another kind handled this episode: not the size of
        the handled objects of `name` (none handled: never), the size of the other kind's (_sizes, HANDLED_SIZE_RATIO),
        and SAM3 also takes its pixels for the other kind, plainly or with their colour. `asked` caches this image's
        SAM3 answers."""
        size = _extent(pts)
        if name not in self._sizes or _same_size(size, self._sizes[name]):
            return False
        words = set(name.split())
        mask = image = None
        for other, known in self._sizes.items():
            if set(other.split()) <= words or words <= set(other.split()) or not _same_size(size, known):
                continue  # the same name, or one refining the other ("can of soda", "blue can of soda")
            if mask is None:
                mask, image = np.asarray(r["mask"]).astype(bool), np.asarray(rgb)
            colour = _colour_name(image[mask][:, :3].mean(axis=0), image.dtype)
            for prompt in (other, f"{colour} {other}"):  # the plain name first: often enough, one query fewer
                if prompt not in asked:
                    asked[prompt] = self._sam3_raw(rgb, text_prompt=prompt)
                best = max((float(o["score"]) for o in asked[prompt]
                            if _iou(np.asarray(o["mask"]).astype(bool), mask) >= SAM3_RECOLOUR_IOU), default=0.0)
                if best >= self.sam3_score_threshold:
                    print(f"[sam3] a {name} detection ({float(r['score']):.2f}) has the size of the {other} handled "
                          f"before and is seen as one ({prompt}: {best:.2f}); dropped")
                    return True
        return False

    def _recolour(self, rgb: np.ndarray, name: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """SAM3 detections of a name, with weak ones asked about again by their colour (SAM3_WEAK_SCORE): when nothing
        is confident, each of the two best weak detections gets one more query, its pixels' colour before the name
        ("orange can of soda"), and a confident answer on the same pixels is added to the results."""
        if any(r["score"] >= self.sam3_score_threshold for r in results):
            return results
        weak = sorted((r for r in results if r["score"] >= SAM3_WEAK_SCORE), key=lambda r: -float(r["score"]))[:2]
        image = np.asarray(rgb)
        out, asked = list(results), {}
        for w in weak:
            mask = np.asarray(w["mask"]).astype(bool)
            if mask.shape != image.shape[:2] or mask.sum() < 20:
                continue
            colour = _colour_name(image[mask][:, :3].mean(axis=0), image.dtype)
            if colour not in asked:
                asked[colour] = self._sam3_raw(rgb, text_prompt=f"{colour} {name}")
            match = [r for r in asked[colour] if r["score"] >= SAM3_RECOLOUR_SCORE
                     and _iou(np.asarray(r["mask"]).astype(bool), mask) >= SAM3_RECOLOUR_IOU]
            if match:
                out.append({**max(match, key=lambda r: float(r["score"])), "prompt": f"{colour} {name}"})
        return out

    def _turn(self, delta: float) -> bool:
        """Turn the base on the spot by ``delta`` radians, played as a joint trajectory, if the planner's collision
        check finds the sweep clear (_clear). Turning on the spot needs no path planning, and the planner takes ~10 s
        per step (find_object_base_rotate), or ~50 s to fail next to a wall. The base's corners reach 0.40 m
        from its centre, and unchecked turns swept cans aside (exact-state pilot: 21 of 211 find calls pushed
        something). A large turn that is blocked is tried the other way round; if the base cannot turn, it stays put
        and False is returned."""
        robot = self._env.robot
        q0 = self._current_q()
        ways = [delta] + ([delta - math.copysign(2 * math.pi, delta)] if abs(delta) > math.pi / 2 else [])
        for way in ways:
            q1 = q0.clone()
            q1[robot.base_idx[5]] += way
            traj = self._base_traj(q0, q1)
            if self._clear(traj):
                self._play(traj)
                return True
        print(f"[turn] a {math.degrees(delta):.0f} deg turn would hit something; not turning")  # server log only
        return False

    def _current_q(self) -> torch.Tensor:
        """The robot's joint configuration with the base joints in the root frame, as the planner takes them."""
        from omnigibson.action_primitives.curobo import holonomic_base_pose_in_root_frame

        robot = self._env.robot
        q = self._env.get_joint_positions().clone()
        q[robot.base_idx] = holonomic_base_pose_in_root_frame(robot)
        return q

    def _base_traj(self, q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
        """Joint configurations from q0 to q1, the base moving at most 5 cm or 0.1 rad between consecutive ones."""
        robot = self._env.robot
        dxy = float(torch.linalg.norm(q1[robot.base_idx[:2]] - q0[robot.base_idx[:2]]))
        dyaw = abs(float(q1[robot.base_idx[5]] - q0[robot.base_idx[5]]))
        steps = int(max(dxy / 0.05, dyaw / 0.1)) + 2
        return torch.stack([q0 + (q1 - q0) * s for s in torch.linspace(0, 1, steps)])

    def _play(self, traj: torch.Tensor) -> None:
        # ignore_failure: an arm holding something sags past OmniGibson's 0.005 rad joint check
        for action in self._env.controller._execute_motion_plan(traj, ignore_failure=True):
            self._env.step(action)

    def _clear(self, traj: torch.Tensor) -> bool:
        """Whether a base motion (joint configurations, as _base_traj gives) keeps the robot clear of the scene by the
        planner's collision check, as it is now (arm, held object; _carrying). The check sees cans and trash cans.
        Self-collision is left out of every base check (here, _can_stand, _drive's goals): a base motion does not change
        the upper body, and an arm stowed with a can in the hand, in self-contact by the planner's spheres, refused
        every motion of the base (go_to 3.6 m short, again and again, until the can was dropped).
        A motion that starts in contact (the robot already touching something) is allowed if it leaves the contact
        within CONTACT_EXIT_STEPS and stays clear."""
        with self._carrying():
            mg = self._env.controller._motion_generator
            self._update_obstacles(mg)
            hits = np.asarray(mg.check_collisions(traj, skip_obstacle_update=True,
                                                  self_collision_check=False).cpu(), dtype=bool)
        if not hits.any():
            return True
        if not hits[0] or hits.all():
            return False
        first_free = int(np.argmin(hits))
        return first_free <= CONTACT_EXIT_STEPS and not hits[first_free:].any()

    def _torso(self, speed: float | None = None, **angles: float) -> bool:
        """Torso joints to the given angles (torso_joint1=..., ...) in one move; no simulation ticks if they are
        there already. ``speed``: rad/s (the env's default if None). Return the controller's success flag."""
        q = self._env.robot.get_joint_positions().clone()
        for joint, angle in angles.items():
            q[self._env.torso_idx_map[joint]] = angle
        return bool(self._env._move_to_joint_positions(q, max_steps=50, speed=speed))

    def _upright(self) -> None:
        """Restore all torso joints and verify the settled pose before planning base motion.

        A deeply folded upper torso can hit furniture when the lower torso straightens first.
        After a failed direct move, unfold it once with the lower torso tilted back, then straighten (a forward fold,
        TORSO_FOLDED_RAD); otherwise, or if that fails, straighten one joint at a time from the top down; if that fails
        too, back the base off (a checked move, TORSO_BACK_OFF_M) and straighten again. Failure remains explicit; no
        collision bypass is used to recover the torso.
        """
        target = {"torso_joint1": 0.0, "torso_joint2": 0.0, "torso_joint3": 0.0, "torso_joint4": 0.0}
        indices = [self._env.torso_idx_map[name] for name in target]

        def angles():
            return self._env.get_joint_positions()[indices]

        reached = self._torso(**target)
        if reached and bool((angles().abs() <= TORSO_UPRIGHT_TOL_RAD).all()):
            return
        # Only the observed forward-folded configuration needs this recovery path.
        # Check each move's return value; an obstructed intermediate pose must not be assumed reached.
        if float(angles()[1]) > TORSO_FOLDED_RAD:
            for stage in (
                {"torso_joint1": TORSO_UNFOLD_BACK_RAD},
                {"torso_joint2": 0.0},
                target,
            ):
                reached = self._torso(**stage)
                if not reached:
                    break
            if reached and bool((angles().abs() <= TORSO_UPRIGHT_TOL_RAD).all()):
                return
        # Any other pose (a reach to the floor beside a sink left [0, -0.68, 0, 0.37], setting_mousetraps instance 26):
        # one joint at a time from the top down, so the head and upper body clear first.
        def joint_by_joint():
            for joint in ("torso_joint4", "torso_joint3", "torso_joint2", "torso_joint1"):
                if abs(float(angles()[list(target).index(joint)])) > TORSO_UPRIGHT_TOL_RAD:
                    self._torso(**{joint: 0.0})
            return bool((angles().abs() <= TORSO_UPRIGHT_TOL_RAD).all()) or (
                self._torso(**target) and bool((angles().abs() <= TORSO_UPRIGHT_TOL_RAD).all()))

        if joint_by_joint():
            return
        # Still held by the furniture in front (a torso stuck at 1.54 rad by a tall shelf): back
        # the base off, a checked move with the torso as it is, and straighten again.
        base, _, yaw = self.get_robot_position()
        for back in TORSO_BACK_OFF_M:
            pose = np.array([base[0] - back * math.cos(float(yaw)), base[1] - back * math.sin(float(yaw)), float(yaw)])
            if self._checked_move(pose):
                if joint_by_joint():
                    print(f"[posture] straightened after backing off {back:.2f} m")  # server log only
                    return
                break
        residual = [round(float(value), 3) for value in angles()]
        raise SkillFailure(f"posture: torso did not reach upright; joint angles {residual} rad")

    def _stow(self) -> None:
        """Left arm to R1 Pro's tucked pose (down at its side, the hand 0.25 m from the base centre, clear of the
        head camera's view). The pose a grasp or a release leaves behind (shoulder raised by lift_arm) is
        self-collision to the base path planner, and the untucked pose holds the hand 0.7 m out to the side, too
        wide for a corridor."""
        robot = self._env.robot
        names = list(robot.joints)
        arm = [i for i, n in enumerate(names) if n.startswith("left_arm")]
        q = self._env.get_joint_positions().clone()
        q[arm] = robot.tucked_default_joint_pos[arm]
        self._env._move_to_joint_positions(q, max_steps=200, settle_steps=10, speed=FREE_SPEED)

    @contextlib.contextmanager
    def _carrying(self):
        """Base path planning while the hand holds something. OmniGibson attaches the held object to the hand for
        planning only if it can build its mesh; otherwise (a can of soda, for one) it stays an obstacle, which the
        gripper holding it collides with, and every base plan fails. Here the planner neither attaches it nor sees
        it, and the arm, which sags under the load, gets OmniGibson's low-precision joint check (0.05 rad, not
        0.005) when a plan is executed."""
        held = self._env.controller._get_obj_in_hand() if self._held is not None else None
        if held is None:
            yield
            return
        import omnigibson.action_primitives.starter_semantic_action_primitives as primitives

        ctrl = self._env.controller
        mg = ctrl._motion_generator
        update, threshold = mg.update_obstacles, primitives.m.JOINT_POS_DIFF_THRESHOLD

        def update_obstacles(ignore_objects=None):
            if ignore_objects is None:  # OmniGibson's default leaves the floors out
                ignore_objects = [v for k, v in mg.robot.scene._init_objs.items() if "floor" in k]
            update(ignore_objects=[*ignore_objects, held])

        mg.update_obstacles, ctrl._get_obj_in_hand = update_obstacles, lambda: None
        with primitives.m.unlocked():  # OmniGibson's macros refuse updates once read
            primitives.m.JOINT_POS_DIFF_THRESHOLD = primitives.m.LOW_PRECISION_JOINT_POS_DIFF_THRESHOLD
        try:
            yield
        finally:
            del mg.update_obstacles, ctrl._get_obj_in_hand  # back to the class methods
            with primitives.m.unlocked():
                primitives.m.JOINT_POS_DIFF_THRESHOLD = threshold

    def _seen(self, name: str) -> list[np.ndarray]:
        """Positions of the object's confident detections in the current view (after _sam3_ranked's filtering)."""
        rgb, depth = obs_get_rgb_depth(self._env.get_observation())
        depth = depth.cpu().numpy()
        valid = ~np.isnan(depth)
        K, T = np.asarray(self.get_camera_intrinsics()), self.get_camera_pose()
        out = []
        for r in self.sam3_seg_fn(rgb.cpu().numpy()[..., :3], text_prompt=name):
            if r["score"] < self.sam3_score_threshold:
                continue
            pts = backproject_depth(np.asarray(r["mask"]).astype(bool) & valid, depth, K, T)
            if len(pts):
                out.append(np.median(pts, axis=0))
        return out

    def _look(self, name: str) -> float:
        """Score of the object's most confident detection in the current view (0 if none survives _sam3_ranked)."""
        rgb, _ = obs_get_rgb_depth(self._env.get_observation())
        return max((float(r["score"]) for r in self.sam3_seg_fn(rgb.cpu().numpy()[..., :3], text_prompt=name)),
                   default=0.0)

    def _base_config(self, pose: np.ndarray) -> torch.Tensor:
        """The robot's current joint configuration with the base moved to a world pose (x, y, yaw), base joints in
        the root frame as the planner's collision check takes them."""
        import omnigibson.utils.transform_utils as tu
        from omnigibson.action_primitives.curobo import holonomic_base_pose_in_root_frame

        robot, ctrl = self._env.robot, self._env.controller
        q0 = self._env.get_joint_positions().clone()
        q0[robot.base_idx] = holonomic_base_pose_in_root_frame(robot)
        pos, quat = ctrl._get_robot_pose_from_2d_pose(tuple(float(v) for v in pose))
        root_pos, root_quat = robot.root_link.get_position_orientation()
        rel_pos, rel_quat = tu.relative_pose_transform(pos, quat, root_pos, root_quat)
        q = q0.clone()
        q[robot.base_idx[:3]] = rel_pos
        q[robot.base_idx[3:]] = tu.mat2euler_intrinsic(tu.quat2mat(rel_quat))
        yaw = robot.base_idx[5]
        q[yaw] = q0[yaw] + (q[yaw] - q0[yaw] + math.pi) % (2 * math.pi) - math.pi  # turn the short way
        return q

    def _update_obstacles(self, mg) -> None:
        """The planner's world model, rebuilt once per skill call, and again when what the hand holds changes: a
        rebuild takes ~4 s. Within a call the scene changes only by what the robot picks or releases now that every
        base motion is collision-checked (_clear); rebuilding whenever the simulation had moved on would cost ~4 s for
        each checked turn of a search."""
        key = (getattr(self._env, "_resets", 0), getattr(self, "_epoch", 0), self._held[0] if self._held else None)
        if getattr(self, "_obstacles_key", None) != key:
            mg.update_obstacles()
            self._obstacles_key = key

    def _can_stand(self, stance) -> bool:
        """Whether the planner's collision check finds the robot free at a stance, as it is now (arm, held
        object)."""
        with self._carrying():
            mg = self._env.controller._motion_generator
            self._update_obstacles(mg)
            q = self._base_config(np.array([stance.x, stance.y, stance.yaw]))
            return not bool(mg.check_collisions(q[None], skip_obstacle_update=True, self_collision_check=False)[0])

    def _checked_move(self, pose: np.ndarray) -> bool:
        """Base to a world pose (x, y, yaw): turn on the spot to the pose's heading, then drive straight, each played
        only if the planner's collision check finds it clear (_clear); if not, the other order (drive, then turn), which
        is how a base resting against something leaves it. False, without moving, if neither is clear.
        Map path stretches were driven unchecked, turning and moving at once, so the base slid sideways and backwards
        into what the map does not have: cans and trash cans (exact-state pilot: a trash can knocked over in 9 of 25
        episodes, by go_to, approach or search)."""
        legs = self._move_legs(self._current_q(), pose)
        if legs is None:
            return False
        for leg in legs:
            self._play(leg)
        return True

    def _move_legs(self, q0: torch.Tensor, pose: np.ndarray) -> list | None:
        """The legs of a checked move from configuration q0 to a world pose (x, y, yaw): turn then drive, or drive
        then turn, whichever the planner's check finds clear first (_clear); None if neither is. Nothing is played,
        so q0 may be a configuration the robot is not in."""
        robot = self._env.robot
        q_end = self._base_config(pose)
        turned, moved = q0.clone(), q_end.clone()
        turned[robot.base_idx[3:]] = q_end[robot.base_idx[3:]]
        moved[robot.base_idx[3:]] = q0[robot.base_idx[3:]]
        for via in (turned, moved):
            legs = [self._base_traj(a, b) for a, b in ((q0, via), (via, q_end)) if not torch.equal(a, b)]
            if all(self._clear(leg) for leg in legs):
                return legs
        return None

    def _map_path(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        """The house map's shortest path between two points (the traversability grid, eroded by the robot's radius),
        or None if it has none."""
        path, _ = self._env.env.scene.trav_map.get_shortest_path(
            0, torch.as_tensor(np.asarray(start)[:2], dtype=torch.float32),
            torch.as_tensor(np.asarray(goal)[:2], dtype=torch.float32), entire_path=True, robot=self._env.robot)
        return None if path is None or len(path) == 0 else np.asarray(path.cpu(), dtype=float)

    def _follow_map_path(self, goal: np.ndarray) -> bool | None:
        """Drive along the house map's shortest path (the traversability grid, eroded by the robot's radius) in
        straight stretches of about 0.5 m, each collision-checked (_checked_move): the map has the furniture but not
        the cans and trash cans. In a narrow corridor cuRobo's base planner fails even between free poses; the grid
        path does not. True if the base drove the whole path, False if a stretch was blocked (the check, or
        MAP_STRETCH_MIN_PROGRESS; the base stays where it got to), None if the map has no path."""
        base, _, _ = self.get_robot_position()
        path = self._map_path(np.asarray(base)[:2], goal)
        # Once a search for a way out has failed from here, it is not repeated within the skill call: an approach
        # drives towards several stances, and each search queries the map dozens of times (radio instance 21 spent
        # ~640 s per approach on it).
        here = (tuple(np.round(np.asarray(base)[:2], 2)), getattr(self, "_epoch", 0))
        if path is None and getattr(self, "_no_way_out", None) != here:
            # The base can stand on free cells that the map, eroded by the robot's radius, does not connect to the rest
            # of the house (radio instance 21: no path even to points 1 m away, between pieces of furniture). A nearby
            # cell that has a path is reached with a checked move first (the check uses the robot's real shape).
            for radius, k in ((r, k) for r in ESCAPE_RADII_M for k in range(12)):
                angle = 2 * math.pi * k / 12
                start = np.asarray(base)[:2] + radius * np.array([math.cos(angle), math.sin(angle)])
                if self._map_path(start, goal) is None:
                    continue
                if self._checked_move(np.array([start[0], start[1], angle])):
                    print(f"[drive] left a spot the map does not connect, {radius:.2f} m")  # server log only
                    base, _, _ = self.get_robot_position()
                    path = self._map_path(np.asarray(base)[:2], goal)
                    break
            if path is None:
                self._no_way_out = here
        if path is None:
            return None
        points = [np.asarray(base)[:2]]
        for p in path[1:]:  # the path's own last points, at the goal, are left to the stretch that ends there
            if np.linalg.norm(p - points[-1]) >= 0.5 and np.linalg.norm(p - goal[:2]) >= 0.25:
                points.append(p)
        points.append(goal[:2])
        for prev, p in zip(points[:-1], points[1:], strict=True):
            last = p is points[-1]
            yaw = goal[2] if last else math.atan2(p[1] - prev[1], p[0] - prev[0])
            start = np.asarray(self.get_robot_position()[0])[:2]
            if not self._checked_move(np.array([p[0], p[1], yaw])):
                # The stretch ending beside its end (LATERAL_SHIFTS_M), not for the last one, which ends at the goal.
                shifted = None if last else self._shifted_stretch(start, p, yaw)
                if shifted is not None:
                    print(f"[drive] passed a tight stretch {float(np.linalg.norm(shifted - p)):.2f} m to the "
                          "side of the map path")  # server log only
                    p = shifted
                else:
                    # In a tight spot both orders (turn then drive, drive then turn) can sweep into something: a shoe
                    # on the floor 0.38 m away, a wall unit 0.7 m off with a sandal in the hand.
                    # One step aside, then the stretch again from there.
                    stepped = self._step_aside(p, then=np.array([p[0], p[1], yaw]))
                    if not (stepped and self._checked_move(np.array([p[0], p[1], yaw]))):
                        print(f"[drive] map path stretch to {np.round(p, 2).tolist()} would hit something the map "
                              f"does not have; {float(np.linalg.norm(goal[:2] - start)):.2f} m from the goal")
                        self._blocked_at = np.round(p, 2)
                        return False
                    print(f"[drive] stepped {stepped:.2f} m aside to pass a tight stretch")  # server log only
                    start = np.asarray(self.get_robot_position()[0])[:2]
            now = np.asarray(self.get_robot_position()[0])[:2]
            planned = float(np.linalg.norm(p - start))
            if planned > 0.15 and planned - float(np.linalg.norm(p - now)) < MAP_STRETCH_MIN_PROGRESS * planned:
                print(f"[drive] map path blocked at {np.round(now, 2).tolist()}, "
                      f"{float(np.linalg.norm(goal[:2] - now)):.2f} m from the goal")  # server log only
                self._blocked_at = np.round(p, 2)
                return False
        return True

    def _blocked_note(self) -> str:
        """"; the way is blocked near [x, y]" when this skill call's base motion found something in its way there
        that the house map does not have: a sandal on the corridor floor kept the base from the shoe rack, and only
        picking it up cleared the way (shoes_92b51813 instance 26). "" otherwise."""
        at = getattr(self, "_blocked_at", None)
        return "" if at is None else f"; the way is blocked near {np.asarray(at).tolist()}"

    def _shifted_stretch(self, start: np.ndarray, end: np.ndarray, yaw: float) -> np.ndarray | None:
        """A blocked map path stretch driven instead to a point beside its end, LATERAL_SHIFTS_M across the stretch,
        with a checked move. The point the base got to, or None (the base has not moved)."""
        end = np.asarray(end, dtype=float)
        along = end - np.asarray(start, dtype=float)[:2]
        across = np.array([-along[1], along[0]]) / (np.linalg.norm(along) + 1e-9)
        for shift in LATERAL_SHIFTS_M:
            point = end + shift * across
            if self._checked_move(np.array([point[0], point[1], yaw])):
                return point
        return None

    def _drive(self, goal: np.ndarray) -> bool:
        """Base to a world pose (x, y, yaw), or, if the robot cannot stand there, to the nearest point short of it
        on the line back to the robot where it can. Straight when the planner's collision check finds the whole
        sweep free; otherwise along the house map's shortest path; the path planner (cuRobo) only if that fails.
        Goals are checked first: cuRobo takes about a minute to fail, and navigate_to_pose fails five
        times (points short of the goal) before giving up. True if the base got to the goal or short of it."""
        from omnigibson.action_primitives.curobo import holonomic_base_pose_in_root_frame

        robot, ctrl = self._env.robot, self._env.controller
        # A failed manipulation can leave the torso bent and the arm extended.
        # Those joints travel with every proposed base pose, so self-collision
        # rejects every goal without executing a single control tick.
        self._upright()
        self._stow()
        goal = np.asarray(goal, dtype=float)
        self._unstick(goal[:2])
        base, _, _ = self.get_robot_position()
        with self._carrying():
            mg = ctrl._motion_generator
            self._update_obstacles(mg)
            q0 = self._env.get_joint_positions().clone()
            q0[robot.base_idx] = holonomic_base_pose_in_root_frame(robot)
            for short in (0.0, 0.1, 0.2, 0.35, 0.5):
                xy = goal[:2] + (np.asarray(base)[:2] - goal[:2]) * short
                pose = np.array([xy[0], xy[1], goal[2]])
                q1 = self._base_config(pose)
                if bool(mg.check_collisions(q1[None], skip_obstacle_update=True, self_collision_check=False)[0]):
                    continue  # the robot cannot stand there
                traj = self._base_traj(q0, q1)
                if self._clear(traj):
                    self._play(traj)
                    return True
                followed = self._follow_map_path(pose)
                if followed:
                    return True
                # No map path, or blocked on it: the planner, from where the base is now
                steps0 = self._env._step_count
                reached = bool(self._env._navigate_to_pose(pose, max_steps=NAV_MAX_STEPS,
                                                           stall_steps=NAV_STALL_STEPS))
                print(f"[drive] planner navigation {'reached' if reached else 'failed'} after "
                      f"{self._env._step_count - steps0} sim steps")  # server log only, not the model's
                return reached or followed is False  # blocked on the map path: short of the goal, as before
        return False

    def _unstick(self, toward: np.ndarray) -> bool:
        """If the planner's check finds the robot in contact where it stands, move it to a free pose nearby first.
        A base can end a few centimetres closer to an obstacle than planned (0.28 m from a tree trunk's collision hull);
        from there every plan fails (cuRobo: "no accessible path from where you are") and only
        moves that leave the contact within CONTACT_EXIT_STEPS pass the check. Candidates within ESCAPE_RADII_M,
        nearest first and then towards the goal, each tried with a checked move. True if the base moved."""
        base, _, yaw = self.get_robot_position()
        base = np.asarray(base, dtype=float)[:2]
        with self._carrying():
            mg = self._env.controller._motion_generator
            self._update_obstacles(mg)
            here = self._base_config(np.array([base[0], base[1], float(yaw)]))
            if not bool(mg.check_collisions(here[None], skip_obstacle_update=True, self_collision_check=False)[0]):
                return False
        moved = self._step_aside(toward)
        if moved:
            print(f"[drive] the planner had the robot in contact; moved {moved:.2f} m clear")  # server log only
        return bool(moved)

    def _step_aside(self, toward: np.ndarray, then: np.ndarray | None = None) -> float:
        """Move the base to a free pose nearby (ESCAPE_RADII_M, heading kept): nearest first, then towards `toward`,
        each tried with a checked move; with `then` (a world pose), only poses from which a checked move to it is
        clear. Returns the distance moved, 0.0 if no such pose could be reached."""
        base, _, yaw = self.get_robot_position()
        base = np.asarray(base, dtype=float)[:2]
        heading = math.atan2(toward[1] - base[1], toward[0] - base[0])
        with self._carrying():
            mg = self._env.controller._motion_generator
            self._update_obstacles(mg)
            candidates = []
            for radius in ESCAPE_RADII_M:
                for k in range(12):
                    angle = 2 * math.pi * k / 12
                    xy = base + radius * np.array([math.cos(angle), math.sin(angle)])
                    q = self._base_config(np.array([xy[0], xy[1], float(yaw)]))
                    if not bool(mg.check_collisions(q[None], skip_obstacle_update=True,
                                                    self_collision_check=False)[0]):
                        candidates.append((radius, -math.cos(angle - heading), xy))
        for radius, _, xy in sorted(candidates, key=lambda c: (c[0], c[1])):
            aside = np.array([xy[0], xy[1], float(yaw)])
            legs = self._move_legs(self._current_q(), aside)
            if legs is None or (then is not None and self._move_legs(self._base_config(aside), then) is None):
                continue
            for leg in legs:
                self._play(leg)
            return radius
        return 0.0

    def _face(self, xy: np.ndarray) -> None:
        """Turn the base on the spot to face a point. The left arm reaches a target straight ahead far better than
        one off to the side, and a stance was computed from an estimate seen from afar (the near side of an object
        is all the camera sees), which can be 0.15 m off."""
        base, _, yaw = self.get_robot_position()
        delta = math.atan2(xy[1] - base[1], xy[0] - base[0]) - float(yaw)
        delta = (delta + math.pi) % (2 * math.pi) - math.pi
        if abs(delta) > 0.05:
            self._turn(delta)

    def _tilt(self, tilt: tuple[float, float]) -> None:
        self._torso(speed=FREE_SPEED, torso_joint1=tilt[0], torso_joint2=tilt[1])

    def find_object_torso_rotate(self, object_name: str) -> bool:
        """Whether the object is in view: as it is, else with the view lowered in steps (from where the torso
        is, the lower torso back 0.3 rad and the upper torso forward 0.5 rad each, one joint after the other), else
        raised in the same steps the other way; left where the object was seen, else back where it started. A search
        that goes down five steps (torso_joint2 2.5 rad past the start) whatever the object, and stops where it
        first sees it: by a tree whose trunk filled the view it stopped folded at 2.26 rad, the reach that followed got
        nowhere, and the torso could not be straightened against the trunk (p_tree_place.py). Here an
        object known to lie low and near (LOW_TARGET_M, NEAR_TARGET_M) is looked for only down, five steps;
        any other only down to TILTS' last step, then up five steps (one was too few to see a tree from 1 m,
        eggs3_a8fdfa21 instance 47). Used by approach and place. Both joints moving at once, a trash can 0.37 m away
        was never brought into view (bench_082b0a7a instance 33).
        """
        if self.detect_object_sam3(object_name):
            return True
        idx = self._env.torso_idx_map
        q = self._env.get_joint_positions()
        start1, start2 = float(q[idx["torso_joint1"]]), float(q[idx["torso_joint2"]])
        known, deep = self._pos.get(object_name), False
        if known is not None:
            base, _, _ = self.get_robot_position()
            deep = (float(known[2]) - float(base[2]) < LOW_TARGET_M
                    and float(np.linalg.norm(np.asarray(known)[:2] - np.asarray(base)[:2])) < NEAR_TARGET_M)

        def look(joint1: float, joint2: float, steps: int = 50) -> bool:
            self._env.update_torso("torso_joint1", torch.tensor(joint1), steps)
            self._env.update_torso("torso_joint2", torch.tensor(joint2), steps)
            return self.detect_object_sam3(object_name)

        for k in range(1, 6):
            if not deep and start2 + 0.5 * k > TILTS[-1][1] + 1e-6:
                break
            if look(start1 - 0.3 * k, start2 + 0.5 * k):
                return True
        look(start1, start2, 200)
        # Up, for anything but an object known to lie low and near: from 1 m a tree is recognised only
        # with its crown in view. Looking up for a trash can 0.4 m away found a can on the floor beyond it instead, and
        # two cans were released over that can (bench_7283f264 instance 33).
        for k in range(1, 1 if deep else 6):
            if look(start1 + 0.3 * k, start2 - 0.5 * k):
                return True
        look(start1, start2, 200)
        return False

    def _search(self, name: str) -> np.ndarray | None:
        """Position of an object brought into view, or None. Ahead, the view is lowered in steps (floor objects),
        then the base turns a full circle on the spot with a level view, and, if that saw nothing, a second circle
        with the view lowered one step: a small object on the floor a few metres away can sit just below a level
        view. A confident detection (SAM3_SURE_SCORE) ends the search at once; otherwise the search keeps the most
        confident one of a circle, since the first one over the threshold is often something else (a chair seen as
        a trash can), and turns back to face it."""
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        steps = int(round(2 * math.pi / TURN_STEP_RAD))
        for circle, level in enumerate(TILTS[:2]):
            for k in range(steps):
                if k or circle:
                    self._turn(TURN_STEP_RAD)
                for tilt in TILTS if k == 0 and circle == 0 else (level,):
                    self._tilt(tilt)
                    score = self._look(name)
                    if score < self.sam3_score_threshold or (best is not None and score <= best[0]):
                        continue
                    with contextlib.suppress(SkillFailure):  # estimated now: the same view may not come back exactly
                        pos = self._locate("find", name)
                        if score >= SAM3_SURE_SCORE:
                            self._tilt(TILTS[0])
                            return pos
                        best = (score, pos, self._points[name])
            if best is not None:
                break
        self._tilt(TILTS[0])
        if best is None:
            return None
        _, pos, points = best
        self._pos[name], self._points[name] = pos, points
        self._face(pos[:2])
        with contextlib.suppress(SkillFailure):  # a fresh estimate if it is in view again
            pos = self._locate("find", name)
        return pos

    def _room(self, room: str, skill: str = "go_to") -> str:
        """The room instance a name refers to: "kitchen", "living room", "childs_room_0"... For a room type with
        several instances, the one whose centre is nearest the robot."""
        rooms = self._env.rooms()
        key = room.strip().lower().replace("'", "").replace(" ", "_")
        if key in rooms:
            return key
        matches = [r for r in rooms if r.rsplit("_", 1)[0] == key]
        if not matches:
            raise SkillFailure(f"{skill}: no room called {room!r}; the rooms are {', '.join(rooms)}")
        robot_pos, _, _ = self.get_robot_position()
        goals = {r: self._env.room_goal(r) for r in matches}
        reachable = [r for r in matches if goals[r] is not None]
        return min(reachable or matches,
                   key=lambda r: np.linalg.norm(goals[r][:2] - robot_pos[:2]) if goals[r] is not None else 0.0)

    def _set_skill_steps(self, steps: int) -> None:
        """Change the current skill's simulation-step limit to ``steps`` from its start (see _skill)."""
        if getattr(self._env, "skill_step_limit", None) is not None:
            self._env.skill_step_limit = self._skill_steps0 + int(steps)

    def _out_of_steps(self, skill: str) -> SkillFailure:
        steps = self._env.skill_step_limit - self._skill_steps0
        doing = f" while {self._doing}" if self._doing else ""
        return SkillFailure(f"{skill}: stopped at its limit of {steps} simulation steps "
                            f"({steps / 30 / 60:.1f} min of robot time){doing}")

    # ------------------------------------------------------------------ skills

    @_skill
    def go_to(self, room: str) -> tuple[float, float, float]:
        """Drive into a room of the house, to the free spot nearest its centre, using the house's room map.

        Args:
            room: The room, e.g. "kitchen", "living room" or "childs_room_0".

        Returns:
            pose: (x, y, yaw) the base was sent to.

        Raises:
            SkillFailure: no such room, no free spot in it can be reached, or the base stopped outside it.
        """
        name = self._room(room)
        goal = self._env.room_goal(name)
        if goal is None:
            raise SkillFailure(f"go_to: no free spot in {name} can be reached from here")
        robot_pos, _, _ = self.get_robot_position()
        yaw = math.atan2(goal[1] - robot_pos[1], goal[0] - robot_pos[0])
        self._doing = f"driving to {name}"
        self._drive(np.array([goal[0], goal[1], yaw]))
        robot_pos, _, _ = self.get_robot_position()
        now = self._env.room_of(robot_pos)
        if now != name:
            gap = float(np.linalg.norm(goal[:2] - robot_pos[:2]))
            raise SkillFailure(f"go_to: base stopped in {now or 'a doorway'}, {gap:.1f} m short of {name}"
                               f"{self._blocked_note()}")
        self._say(f"[go_to] in {name}")
        return float(goal[0]), float(goal[1]), yaw

    @_skill
    def search(self, object_name: str, room: str, other_than: list | None = None) -> np.ndarray:
        """Search a room for an object: drive to a few spread-out spots in it, looking around at each, until the
        object is in view, and return its position. For objects too far away for find(): somewhere in a large
        room or the garden.

        Args:
            object_name: Short description of the object, e.g. "wicker basket".
            room: The room to search, e.g. "garden" or "living room".
            other_than: Optional position [x, y], or list of positions, of objects of this name already found
                that are not the wanted one (from earlier reports): the objects there are passed over (detections
                within 1 m for large furniture, within 0.15 m for small objects, so a neighbour on the same table
                is still found), so another object of the same name is found.

        Returns:
            position: (3,) world XYZ of the object in metres. The report also gives the size of the part in view,
            which tells a look-alike of another size apart.

        Raises:
            SkillFailure: no such room, or the object was not seen from any of the spots.
        """
        name = self._room(room, "search")
        spots = self._env.room_viewpoints(name)
        if not spots:
            raise SkillFailure(f"search: no free spot in {name} can be reached from here")
        self._set_skill_steps(SEARCH_STEPS_PER_SPOT * len(spots))
        with self._passing_over(object_name, other_than):
            return self._search_spots(object_name, name, spots)

    def _search_spots(self, object_name: str, name: str, spots: list) -> np.ndarray:
        """search() past its checks: each spot in turn until the object is seen."""
        for k, xy in enumerate(spots):
            base, _, _ = self.get_robot_position()
            self._doing = f"driving to spot {k + 1} of {len(spots)} in {name}"
            self._drive(np.array([xy[0], xy[1], math.atan2(xy[1] - base[1], xy[0] - base[0])]))
            self._doing = f"looking around at spot {k + 1} of {len(spots)} in {name}"
            pos = self._search(object_name)
            if pos is not None:
                self._say(f"[search] {object_name} at {np.round(pos, 2).tolist()}{self._size_note(object_name)}, "
                          f"seen from spot {k + 1} of {len(spots)} in {name}, {self._base_distance(pos):.2f} m from "
                          "the base")
                return pos
        raise SkillFailure(f"search: {object_name} not seen from any of {len(spots)} spots in {name}")

    @_skill
    def find(self, object_name: str, other_than: list | None = None) -> np.ndarray:
        """Look ahead (lowering the view in steps), then turn on the spot, until the object is in view, and return
        its position. Small objects are found only within a few metres: drive into their room first, or search it.

        Args:
            object_name: Short description of the object, e.g. "blue can of soda".
            other_than: Optional position [x, y], or list of positions, of objects of this name already found
                that are not the wanted one (from earlier reports): the objects there are passed over (detections
                within 1 m for large furniture, within 0.15 m for small objects, so a neighbour on the same table
                is still found), so another object of the same name is found.

        Returns:
            position: (3,) world XYZ of the object in metres. The report also gives the size of the part in view,
            which tells a look-alike of another size apart.

        Raises:
            SkillFailure: the object was not seen during a full turn, or its position could not be estimated.
        """
        self._doing = f"looking around for {object_name}"
        with self._passing_over(object_name, other_than):
            pos = self._search(object_name)
        if pos is None:
            passed = " (other than the ones passed over)" if other_than is not None else ""
            raise SkillFailure(f"find: {object_name} not seen during a full turn{passed}")
        self._say(f"[find] {object_name} at {np.round(pos, 2).tolist()}{self._size_note(object_name)}, "
                  f"{self._base_distance(pos):.2f} m from the base")
        return pos

    def _size_note(self, name: str) -> str:
        """", the part in view about W m across and H m tall": the spread (5th to 95th percentile) of the object's
        points along their longer horizontal axis and in height. A look-alike of another size shows in the report:
        from afar SAM3 took a bush 1.8 m across and garden chairs for the 0.4 m wicker basket (eggs instances 26,
        27)."""
        points = self._points.get(name)
        if points is None or len(points) < 10:
            return ""
        xy = points[:, :2] - points[:, :2].mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(xy.T))
        flat = xy @ axes
        across = float(np.max(np.percentile(flat, 95, axis=0) - np.percentile(flat, 5, axis=0)))
        tall = float(np.percentile(points[:, 2], 95) - np.percentile(points[:, 2], 5))
        return f", the part in view about {across:.2f} m across and {tall:.2f} m tall"

    @_skill
    def approach(
        self,
        object_name: str,
        distance: float = 0.65,
        angle: float = 0.0,
        support: str | None = None,
        standoff: float = 0.3,
        shift: float = 0.0,
    ) -> tuple[float, float, float]:
        """Drive to a pre-grasp stance facing the object, then re-centre it in view.

        Object on the floor (support=None): stop `distance` m from it, on the line from the object
        towards the robot rotated by `angle` degrees (positive = counter-clockwise). Object on a support
        (support="table"): stop `standoff` m out from the support edge nearest the object, slid `shift` m
        along that edge. Too close and the object leaves the camera view; too far and the arm cannot reach.

        Args:
            object_name: Object to grasp next; it must be in view (call find first).
            distance: Floor objects: metres between stance and object, typically 0.5-0.9.
            angle: Floor objects: approach direction offset in degrees, typically -60 to 60.
            support: Name of the surface the object stands on, or None for the floor.
            standoff: Supported objects: metres out from the support edge, typically 0.2-0.5.
            shift: Supported objects: metres along the edge from the point nearest the object.

        Returns:
            stance: (x, y, yaw) the base was sent to.

        Raises:
            SkillFailure: the base could not get there, or afterwards the object is out of view or reach.
        """
        target = self._known("approach", object_name)
        self._upright()  # a torso left bent by a search is self-collision to the planner's checks
        self._stow()  # use the same arm posture for stance selection and driving
        if support is None:
            robot_pos, _, _ = self.get_robot_position()
            options = [ring_stance(target, robot_pos[:2], distance, angle + turn) for turn in STANCE_TURNS_DEG]
        else:
            self._support_near(support, target)
            self._known("approach", support)
            options = [table_edge_stance(self._points[support], self._points[object_name], standoff, shift + slide,
                                         side) for side in range(EDGE_SIDES) for slide in STANCE_SLIDES_M]
        # Where the robot cannot stand at all (a wall, a cabinet side), take the nearest variant that it can: the
        # same distance from another side, or the same standoff further along the edge. The report says which. A
        # variant it can stand at but not get to (no free path: the drive stops short) gives way to the next one;
        # the base keeps the last one it got towards.
        standable = [s for s in options if self._can_stand(s)] or options[:1]
        stance, reached_any = standable[0], False
        for stance in standable[:STANCE_TRIES]:
            self._doing = f"driving to the stance ({stance.describe()})"
            if not self._drive(np.array([stance.x, stance.y, stance.yaw])):
                continue
            reached_any = True
            if self._base_distance(np.array([stance.x, stance.y])) <= STANCE_TOL_M:
                break
        if not reached_any:
            raise SkillFailure(f"approach: base could not get to or towards the stance ({stance.describe()})")
        gap = self._base_distance(np.array([stance.x, stance.y]))
        where = f"at stance ({stance.describe()})" if gap <= STANCE_TOL_M else (
            f"{gap:.2f} m short of the stance ({stance.describe()}), which has no free path{self._blocked_note()}")
        if stance is not options[0]:
            where += f"; the requested stance ({options[0].describe()}) is blocked"
        self._doing = f"bringing {object_name} back into view, base {where}"
        if not self.find_object_torso_rotate(object_name):
            raise SkillFailure(f"approach: {object_name} out of view, base {where}")
        # Reach is judged by the object's nearest part (the front of a cabinet, not the middle of its back wall).
        dists = [self._near_distance(object_name, target)]
        approached = self._pos.get(object_name), self._points.get(object_name)
        with contextlib.suppress(SkillFailure):  # a second estimate from the closer view, if SAM3 is confident
            fresh = self._locate("approach", object_name)
            if np.linalg.norm(fresh[:2] - np.asarray(target)[:2]) > SAME_OBJECT_M:  # another one (SAME_OBJECT_M)
                self._pos[object_name], self._points[object_name] = approached
                if approached[0] is None:
                    self._pos.pop(object_name)
                    self._points.pop(object_name)
            else:
                dists.append(self._near_distance(object_name, fresh))
                self._face(fresh[:2])
                self.find_object_torso_rotate(object_name)  # back in view after the turn (no motion if it still is)
        dist = min(dists)  # the object has not moved; when the two estimates disagree, one of them is noise
        if dist > REACH_M:
            raise SkillFailure(f"approach: {object_name} is {dist:.2f} m from the base, beyond reach; base {where}")
        self._say(f"[approach] base {where}; {object_name} {dist:.2f} m from the base")
        return stance.x, stance.y, stance.yaw

    @_skill
    def pick(self, object_name: str, grasp: int | None = None) -> int:
        """Grasp the object with the left arm and lift it.

        Args:
            object_name: Object to pick; it should be centred in view and within reach (call approach first).
            grasp: Grasp candidate to use: 0 = top-down grasp over the middle of the object's top, 1 = top-down
                grasp at the point GraspNet chose. When GraspNet finds nothing, only candidate 0 exists. None tries
                them in order.

        Returns:
            index: The grasp candidate that is holding the object.

        Raises:
            SkillFailure: the gripper already holds an object, no grasp candidate was found, or none of the
                tried candidates holds the object. Place or explicitly release a held object before picking again.
        """
        if self.check_object_in_hand(arm=ARM):
            held = self._held[0] if self._held is not None else "an object"
            raise SkillFailure(f"pick: gripper already holds {held}; place or release it before picking again")
        self._held = None  # a lost/released object must not remain masked as if it were still in the hand
        self._centre_in_view(object_name)
        with contextlib.suppress(SkillFailure):
            self._locate("pick", object_name)  # its points, for _centred, _aligned and _above_support
        pregrasps, grasps = self.sample_grasp_pose(object_name)
        if pregrasps is None:
            raise SkillFailure(f"pick: no grasp candidates for {object_name}; centre it in view or move closer")
        pregrasps, grasps = self._centred(object_name, pregrasps, grasps)
        pregrasps, grasps = self._aligned(object_name, pregrasps, grasps)
        pregrasps, grasps = self._above_support(object_name, pregrasps, grasps)
        if grasp is not None and not 0 <= grasp < len(grasps):
            raise SkillFailure(f"pick: there is no grasp candidate {grasp}; this time there are {len(grasps)} "
                               f"(0{'' if len(grasps) == 1 else f' to {len(grasps) - 1}'})")
        order = list(range(len(grasps))) if grasp is None else [grasp]
        self._grasp_misses = []  # how far the hand stayed from each grasp point (_grasp)
        tried = []  # (candidate, how far the hand stayed from its grasp point)
        for i in order:
            self._doing = f"trying grasp candidate {i} on {object_name}"
            try:
                self._grasp(pregrasps[i], grasps[i])
            except TimeoutError:
                raise  # the trial's time limit (signal.alarm in activemoma/envs/runner.py), not a missed grasp
            except Exception as exc:  # noqa: BLE001 - IK or motion errors count as a missed grasp
                self._say(f"[pick] grasp {i} could not be executed: {exc}")
                continue
            tried.append((i, self._grasp_misses[-1]))
            if self.check_object_in_hand(arm=ARM):
                self._upright()
                self._stow()
                points = self._points.get(object_name)
                bottom = float(np.min(points[:, 2])) if points is not None and len(points) else grasps[i][0][2] - 0.05
                self._held = (object_name, float(grasps[i][0][2]) - bottom, np.asarray(grasps[i][1], dtype=float))
                if points is not None and len(points) >= 10:
                    self._sizes[object_name] = _extent(points)  # see _lookalike
                self._say(f"[pick] holding {object_name} with grasp {i}")
                return i
            self.open_gripper(arm=ARM)
        self._upright()  # the grasp attempts' IK moved the torso and arm; without this the base cannot move
        self._stow()
        # What happened at each grasp point: the hand stopped short of it (out of reach from here, or held back by
        # what the object stands on), or got there and closed on nothing. Over the far-side mousetrap, grasp point 0
        # was 37 cm out of reach and point 1, reached, lay 4.5 cm over the trap (mousetraps_92b51813 instance 26).
        detail = ""
        if tried:
            base, _, _ = self.get_robot_position()
            pos = self._pos.get(object_name)
            away = "" if pos is None else \
                f"; the object {float(np.linalg.norm(np.asarray(pos)[:2] - np.asarray(base)[:2])):.2f} m from the base"
            detail = " (" + "; ".join(
                f"grasp point {i}: the hand stopped {m * 100:.0f} cm from it" if m > GRASP_MISS_REPORT_M
                else f"grasp point {i}: the hand got there and closed on nothing" for i, m in tried) + f"{away})"
        raise SkillFailure(f"pick: gripper empty after grasp candidate(s) {order}{detail}")

    def _centre_in_view(self, name: str) -> None:
        """Before a grasp, the view lowered a step at a time (TILTS) while the object is not seen or its best
        detection touches the bottom of the image, so the grasp is computed from all of it. After an approach the
        camera looks ahead: an egg in a basket showed only its top at the image's bottom edge, the grasp points came
        out 6-10 cm above it and the fingers closed on its top; from another stance no egg was seen at all ("no grasp
        candidates"; eggs instance 47, grasp debug). An object wholly in view is left as it is."""
        joint2 = self._env.torso_idx_map["torso_joint2"]
        for tilt in TILTS[1:]:
            if float(self._env.get_joint_positions()[joint2]) >= tilt[1] - 1e-3:
                continue  # the view is this low already
            rgb, _ = obs_get_rgb_depth(self._env.get_observation())
            seen = [r for r in self.sam3_seg_fn(rgb.cpu().numpy()[..., :3], text_prompt=name)
                    if r["score"] >= self.sam3_score_threshold]
            if seen and not np.asarray(seen[0]["mask"]).astype(bool)[-EDGE_ROWS:].any():
                return
            self._tilt(tilt)

    def _above_support(self, name: str, pregrasps: list, grasps: list) -> tuple[list, list]:
        """The grasp candidates (and their pregrasps) raised, where needed, to GRASP_ABOVE_BOTTOM_M over the object's
        lowest points, which lie on what it stands on. Only flat objects are affected; a can's or an egg's grasp is
        higher already."""
        points = self._points.get(name)
        if points is None or len(points) < 20:
            return pregrasps, grasps
        lowest = float(np.percentile(points[:, 2], 2)) + GRASP_ABOVE_BOTTOM_M
        lifts = [max(0.0, lowest - float(g[0][2])) for g in grasps]

        def raised(poses):
            return [(np.asarray(q[0], dtype=float) + np.r_[0.0, 0.0, d], q[1])
                    for q, d in zip(poses, lifts, strict=True)]
        return raised(pregrasps), raised(grasps)

    def _aligned(self, name: str, pregrasps: list, grasps: list) -> tuple[list, list]:
        """For an elongated object, the top-down grasp candidates turned about the vertical so the fingers close
        across its narrow side. Both candidates come with one fixed yaw in the world; the fingers open to about
        12.7 cm, so a shoe lying along their closing direction cannot be held (every shoe pick failed that way).

        The narrow side is the minor axis of the object's points on the floor plane. Of the two yaws that close
        across it, the one nearer the robot's heading is kept, so the wrist turns less."""
        from omnigibson.utils.transform_utils import euler2quat, quat_multiply

        points = self._points.get(name)
        if points is None or len(points) < 20:
            return pregrasps, grasps
        xy = points[:, :2] - points[:, :2].mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(xy.T))  # columns: minor axis, major axis
        short, long = np.ptp(xy @ axes[:, 0]), np.ptp(xy @ axes[:, 1])
        if long < ALIGN_MIN_M or long < ALIGN_ASPECT * short:
            return pregrasps, grasps
        close = axes[:, 0]  # the fingers close along the gripper's y axis, which the top-down grasp points at -y
        yaw = math.atan2(close[0], -close[1])
        _, _, heading = self.get_robot_position()
        if abs(math.remainder(yaw - float(heading), 2 * math.pi)) > math.pi / 2:
            yaw = math.remainder(yaw + math.pi, 2 * math.pi)
        quat = quat_multiply(euler2quat(torch.tensor([0.0, 0.0, yaw])), torch.tensor([1.0, 0.0, 0.0, 0.0])).numpy()
        print(f"[pick] {name} is {long:.2f} x {short:.2f} m across; closing across its {short:.2f} m side")
        return [(p[0], quat) for p in pregrasps], [(g[0], quat) for g in grasps]

    def _centred(self, name: str, pregrasps: list, grasps: list) -> tuple[list, list]:
        """For a small object (SMALL_OBJECT_M across), the grasp candidates moved over the centre of its top, height
        and orientation kept. GraspNet's grasp points land up to ~3 cm off a can's axis, and the open fingers clear
        a can by only ~1.7 cm a side: a finger came down on the rim and tipped the can over."""
        points = self._points.get(name)
        if points is None or len(points) < 20:
            return pregrasps, grasps
        body = points[points[:, 2] > np.min(points[:, 2]) + 0.01]  # depth bleeds the floor around it into the mask
        if len(body) < 20 or float(np.max(np.ptp(body[:, :2], axis=0))) > SMALL_OBJECT_M:
            return pregrasps, grasps
        top = body[body[:, 2] > np.max(body[:, 2]) - 0.015]  # the top face: seen whole from the head camera
        if len(top) < 10:
            return pregrasps, grasps
        centre = np.median(top[:, :2], axis=0)

        def moved(pose):
            pos = np.asarray(pose[0], dtype=float).copy()
            shift = centre - pos[:2]
            pos[:2] = centre
            return (pos, pose[1]), shift

        new_grasps, shifts = zip(*(moved(g) for g in grasps), strict=True)
        new_pregrasps = [(np.asarray(pre[0], dtype=float) + np.r_[d, 0.0], pre[1])
                         for pre, d in zip(pregrasps, shifts, strict=True)]
        return list(new_pregrasps), list(new_grasps)

    def _reach(self, target: np.ndarray, quat_xyzw: np.ndarray, tries: int = 3, tol: float = 0.03,
               speed: float | None = None) -> bool:
        """Move the hand to a point (the IK target of grasp_object), correcting the aim by the measured miss, as
        grasp_object does once: the IK trades reach for staying near the rest posture and stops 5-10 cm short of
        low targets. True once within ``tol``. ``speed``: joint speed in rad/s (the env's default if None)."""
        aim = np.asarray(target, dtype=float).copy()
        for _ in range(tries):
            try:
                joints = self.solve_ik(aim, np.asarray(quat_xyzw)[[3, 0, 1, 2]], arm=ARM,
                                       offset_translation=np.array([0.0, 0.0, -0.02]))  # as grasp_object
                self._env._move_to_joint_positions(torch.as_tensor(joints), max_steps=200, settle_steps=5,
                                                   speed=speed)
            except TimeoutError:
                raise
            except Exception:  # noqa: BLE001 - IK or motion errors: this pose is out of reach
                return False
            miss = self.get_current_eef_pose(arm=ARM)[0] - target
            if np.linalg.norm(miss) < tol:
                return True
            aim = aim - miss
        return False

    def _grasp(self, pregrasp: tuple, grasp: tuple) -> None:
        """grasp_object's sequence with the reach corrected: over the object (pregrasp) first, so the hand comes
        down onto it instead of sweeping into it (which knocked cans over), then the grasp pose within 8 mm;
        close, lift."""
        self.open_gripper(arm=ARM)
        self._reach(np.asarray(pregrasp[0]), np.asarray(pregrasp[1]), tries=1, tol=0.05,  # roughly over it
                    speed=FREE_SPEED)
        # Within 8 mm: at 15 mm off (a reach the IK correction had accepted) the fingers closed just over a can's rim.
        self._reach(np.asarray(grasp[0]), np.asarray(grasp[1]), tries=4, tol=0.008, speed=GRASP_SPEED)
        self._grasp_misses.append(float(np.linalg.norm(self.get_current_eef_pose(arm=ARM)[0] - np.asarray(grasp[0]))))
        self._env._settle_robot()
        self.close_gripper(arm=ARM)
        self._env._settle_robot()
        self.lift_arm(arm=ARM)
        self.reset_torso()

    @_skill
    def place(self, target_name: str, height: float = 0.1, top: float | None = None, beyond: float = 0.0,
              sideways: float = 0.0) -> None:
        """Put the held object into or onto the target: hold it over the target with its bottom `height` m above
        the surface, open the gripper, then raise the arm.

        A report of "placement unconfirmed" means release happened but vision cannot establish where the object
        landed. The gripper is empty; inspect the scene before counting it as placed or trying to pick it up again.
        This is uncertainty, not evidence that it landed inside or outside the target.

        Args:
            target_name: Container or furniture to put the object in or on, e.g. "trash can"; it must be in view
                and within reach (call approach on it first).
            height: Gap between the object's bottom and the surface at release, typically 0.03-0.3 m. Too low and
                the object catches on the rim; too high and it can bounce out. Negative lowers the object below the
                rim of an open container before letting go.
            top: Height of the surface above the floor in metres, e.g. the seat of a bench or a shelf; by default
                the highest part of the target in view (the rim of a container, the top of a table).
            beyond: Release this many metres past the middle of the target's visible part, away from the robot;
                negative is nearer the robot. The camera sees only the near side of deep furniture.
            sideways: Release this many metres to the robot's right of the middle of the target (negative: to its
                left), e.g. to set several objects side by side on a long shelf.

        Raises:
            SkillFailure: nothing is held, the target is not seen, the arm cannot get over it, the object is
                still held after opening the gripper, or it is seen beside the target afterwards (bounced off or
                fell; the error says where it lies).
        """
        if self._held is None or not self.check_object_in_hand(arm=ARM):
            # A can slipped out on the way to the trash can; "pick something up first" did
            # not say that the picked one is lying somewhere along the way.
            dropped, self._held = (self._held[0] if self._held is not None else None), None
            if dropped is not None:
                raise SkillFailure(f"place: {dropped} is no longer in the gripper; it fell after it was picked up")
            raise SkillFailure("place: the gripper is empty; pick something up first")
        held, offset, grasp_quat = self._held
        self._doing = f"moving {held} over {target_name}"
        if not self.find_object_torso_rotate(target_name):
            raise SkillFailure(f"place: {target_name} not in view; approach it first")
        self._face(self._locate("place", target_name)[:2])
        self.find_object_torso_rotate(target_name)
        self._locate("place", target_name)
        pts = self._points[target_name]
        robot_pos, _, _ = self.get_robot_position()
        surface = float(robot_pos[2]) + top if top is not None else float(np.percentile(pts[:, 2], 95))
        body, centre, view = _target_extent(pts, robot_pos[:2])
        self._sizes[target_name] = _extent(body)  # see _lookalike
        already = self._seen(held)  # the held one is not among them: _sam3_ranked drops detections at the hand
        side = np.array([-view[1], view[0]])
        towards_robot = -view
        hand_quats = [grasp_quat, self.get_current_eef_pose(arm=ARM)[1]]
        reached = None
        for back in (0.0, 0.05, 0.1):  # where asked first, then a little nearer the robot
            for lift in (0.0, 0.05, 0.1):
                xy = centre + towards_robot * (back - beyond) - side * sideways  # side points to the left
                target = np.array([xy[0], xy[1], surface + height + offset + lift])
                for quat in hand_quats:
                    if self._reach(target, quat):
                        reached = target
                        break
                if reached is not None:
                    break
            if reached is not None:
                break
        if reached is None:
            self._upright()
            self._stow()
            # Where the release point was: open lawn showed the hand, pointing down, reaching 0.25-0.85 m ahead of the
            # base at 0.05-1 m up (p_reach_map.py), so a point outside that, or one beside furniture or a trunk the arm
            # cannot get past, is what failed (an egg by a tree, a mousetrap by a sink).
            point = centre - towards_robot * beyond - side * sideways
            out = float(np.linalg.norm(point - np.asarray(robot_pos)[:2]))
            up = surface + height - float(robot_pos[2])
            raise SkillFailure(f"place: the arm cannot get over {target_name}: the release point is {out:.2f} m from "
                               f"the base, {up:.2f} m above the floor (the arm reaches about 0.25-0.85 m out); "
                               "approach it closer or from another side, or move the point (beyond, sideways, height)")
        self.open_gripper(arm=ARM)
        self._env._settle_robot()
        # Slide the open hand back out before lifting. A finger can hook the object (a shoe by its collar); lifting
        # straight up carried it away, while sliding out leaves it resting where it was put.
        for _ in range(2):
            eef, quat = self.get_current_eef_pose(arm=ARM)
            self._reach(eef + np.r_[towards_robot * 0.1, 0.0], quat, tries=1, tol=0.05)
            if not self._env.gripper_contacts(ARM):
                break
            self.open_gripper(arm=ARM)
        else:
            raise SkillFailure(f"place: {held} is caught on the gripper; the hand is still over {target_name}")
        self.lift_arm(arm=ARM)
        # Down to the surface released over: a mousetrap set on the floor by a sink (top=0.0) lay below the sink's
        # lowest visible point, outside the mark, and was found and picked again.
        zmin = min(float(np.min(pts[:, 2])), surface) - 0.05
        try:
            self._upright()
            self._stow()
        except SkillFailure as exc:
            # Released, then the torso stuck by the sink: the target is marked all the same, or the mousetrap lying
            # by it was found next and approached on the cabinet 15 times over (mousetraps_5c34b6dd instance 26).
            if self.check_object_in_hand(arm=ARM):
                raise
            self._held = None
            self._pos.pop(held, None)
            self._points.pop(held, None)
            self._mark_target(target_name, body, reached, zmin, surface)
            raise SkillFailure(f"place: released {held} over {target_name}; then {exc}") from None
        if self.check_object_in_hand(arm=ARM):
            raise SkillFailure(f"place: {held} is still in the gripper after opening it")
        self._held = None
        self._pos.pop(held, None)  # it has moved; the next detection of this name is another instance
        self._points.pop(held, None)
        # Where did it land? With the target back in view, the object seen beside the target means it bounced off
        # or fell. No detection can also mean an occluded or missed object; it is not evidence of placement.
        # Objects placed there before are not seen: _sam3_ranked drops them.
        # "Over the target" is judged strictly: within the target's own extent around the release point (its
        # visible points above the floor, not the widened zone), so an object next to a small trash can is beside.
        # The target is located again first: one pushed while placing (TARGET_PUSHED_M) left the object standing
        # where it was, which the extent seen before the release would count as in it.
        # Two looks: at the target, and down at the floor in front of it, where a dropped object ends up and a
        # target high on a wall (a shelf above a cabinet) keeps out of view.
        # An unconfirmed placement usually succeeded (in the teacher's runs 86 of 127 objects were in the trash can), and an
        # object inside a deep container shows later from farther away; the target is marked (_mark_target) unless
        # the object is seen beside it, so the next search does not take it out again.
        self._doing = f"checking where {held} landed"
        if not self.find_object_torso_rotate(target_name):
            self._mark_target(target_name, body, reached, zmin, surface)
            self._say(f"[place] released {held}; gripper empty; placement unconfirmed: "
                      f"{target_name} is no longer in view; inspect before counting it as placed")
            return
        pushed = 0.0
        before = self._pos[target_name], self._points[target_name]
        try:
            self._locate("place", target_name)
            now_body, now_centre, _ = _target_extent(self._points[target_name], robot_pos[:2])
            pushed = float(np.linalg.norm(now_centre - centre))
        except SkillFailure as exc:
            self._mark_target(target_name, body, reached, zmin, surface)
            self._say(f"[place] released {held}; gripper empty; placement unconfirmed: "
                      f"could not re-localize {target_name} ({exc}); inspect before counting it as placed")
            return
        if pushed > TARGET_PUSH_MAX_M:
            self._pos[target_name], self._points[target_name] = before
            self._mark_target(target_name, body, reached, zmin, surface)
            self._say(f"[place] released {held}; gripper empty; placement unconfirmed: {target_name} not seen where "
                      f"it was (the detection was {pushed:.1f} m away); inspect before counting it as placed")
            return
        note = ""
        width = float(np.ptp(body[:, :2] @ side))
        if pushed > max(TARGET_PUSHED_M, PUSH_NOISE_FRACTION * width):
            body, reached = now_body, np.r_[reached[:2] + now_centre - centre, reached[2]]
            note = f"; {target_name} was pushed {pushed:.2f} m while placing"
        seen = self._seen(held)
        self._tilt(TILTS[2])
        seen += self._seen(held)
        self.reset_torso()
        seen = [p for p in seen if all(np.linalg.norm(p - a) > ALREADY_SEEN_M for a in already)]
        radius = float(np.percentile(np.linalg.norm(body[:, :2] - reached[:2], axis=1), 90))
        near = [p for p in seen if np.linalg.norm(p[:2] - reached[:2]) < radius + 0.6]
        beside = [p for p in near if np.linalg.norm(p[:2] - reached[:2]) > radius or p[2] < surface - 0.3]
        if beside and len(beside) == len(near):
            landed = min(beside, key=lambda p: float(np.linalg.norm(p[:2] - reached[:2])))
            self._pos[held] = landed
            raise SkillFailure(f"place: {held} landed beside {target_name}, at {np.round(landed, 2).tolist()}{note}")
        self._mark_target(target_name, body, reached, zmin, surface)
        if not near or beside:
            reason = "object not visible near the target" if not near else "conflicting object detections"
            self._say(f"[place] released {held}; gripper empty; placement unconfirmed: "
                      f"{reason}{note}; inspect before counting it as placed")
            return
        # The placed objects themselves too: they can come to rest past the target's visible footprint (a shoe on the
        # front of a bench under a shelf) and would otherwise be found and picked again.
        angles = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
        ring = np.stack([np.cos(angles), np.sin(angles)], axis=1) * PLACED_OBJECT_RADIUS_M
        kept: list[np.ndarray] = []
        for p in near:  # the two tilts usually see the same object twice
            if all(np.linalg.norm(p - q) > 0.05 for q in kept):
                kept.append(p)
                self._placed.append({"target": target_name, "hull": p[:2] + ring, "zmin": float(p[2]) - 0.15,
                                     "zmax": float(p[2]) + 0.15})
        self._say(f"[place] released {held} {height:.2f} m above {target_name}{note}")

    def _mark_target(self, target_name: str, body: np.ndarray, reached: np.ndarray, zmin: float,
                     surface: float) -> None:
        """Record a target an object was released over (_placed): detections over its footprint (the visible part
        and the release point, which may lie behind it), up to a little above its top, are not offered again."""
        hull = np.vstack([body[:, :2], reached[None, :2]])
        with contextlib.suppress(Exception):  # degenerate (flat or tiny) point sets keep all their points
            from scipy.spatial import ConvexHull

            hull = hull[ConvexHull(hull).vertices]
        self._placed.append({"target": target_name, "hull": hull, "zmin": zmin, "zmax": surface + 0.3})

    @_skill
    def release(self) -> None:
        """Open the left gripper."""
        self.open_gripper(arm=ARM)
        self._held = None

    def done(self, summary: str = "") -> None:
        """Declare the task finished. Call only after the program has checked the goal, e.g. pick() returned.

        Args:
            summary: One line on what was achieved.
        """
        print(f"{TASK_DONE_SENTINEL} {summary}")


def _colour_name(rgb: np.ndarray, dtype=np.uint8) -> str:
    """A plain colour word for a mean pixel colour (0-255, or 0-1 for float images)."""
    import colorsys

    scale = 255.0 if np.issubdtype(np.dtype(dtype), np.integer) else 1.0
    r, g, b = (float(v) / scale for v in np.asarray(rgb, dtype=float)[:3])
    h, s, v = colorsys.rgb_to_hsv(min(max(r, 0.0), 1.0), min(max(g, 0.0), 1.0), min(max(b, 0.0), 1.0))
    if v < 0.2:
        return "black"
    if s < 0.2:
        return "white" if v > 0.75 else "grey"
    hue = h * 360
    for limit, name in ((15, "red"), (40, "orange" if v > 0.5 else "brown"), (70, "yellow"), (170, "green"),
                        (260, "blue"), (300, "purple"), (345, "pink")):
        if hue < limit:
            return name
    return "red"


def _extent(pts: np.ndarray) -> np.ndarray:
    """An object's size from its points: the spread (5th to 95th percentile) along x, y and z, largest first."""
    return np.sort(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0))[::-1]


def _passed_radius(pts: np.ndarray) -> float:
    """How near a detection's centre must lie to a position given in other_than to count as the object there:
    OTHER_THAN_SIZE_FRACTION of its larger horizontal spread (5th to 95th percentile along its principal axes),
    between OTHER_THAN_MIN_M and OTHER_THAN_M."""
    if len(pts) < 10:
        return OTHER_THAN_M
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    flat = xy @ axes
    spread = float(np.max(np.percentile(flat, 95, axis=0) - np.percentile(flat, 5, axis=0)))
    return float(np.clip(OTHER_THAN_SIZE_FRACTION * spread, OTHER_THAN_MIN_M, OTHER_THAN_M))


def _same_size(a: np.ndarray, b: np.ndarray) -> bool:
    """Every sorted extent within HANDLED_SIZE_RATIO of the other's (extents under 2 cm count as 2 cm)."""
    a, b = np.maximum(np.asarray(a, dtype=float), 0.02), np.maximum(np.asarray(b, dtype=float), 0.02)
    return bool(np.all(np.maximum(a / b, b / a) <= HANDLED_SIZE_RATIO))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 0.0


def _target_extent(pts: np.ndarray, robot_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A placement target's own points (depth bleeds the floor around it into the mask), its centre and the unit
    direction from the robot to it. Centre: midway between the near and far ends along the line of sight (the
    median leans to the near side, all the camera sees of a deep object), median across it."""
    body = pts[pts[:, 2] > np.min(pts[:, 2]) + 0.03]
    body = body if len(body) >= 10 else pts
    view = np.median(body[:, :2], axis=0) - robot_xy
    view = view / (np.linalg.norm(view) + 1e-9)
    side = np.array([-view[1], view[0]])
    along, across = body[:, :2] @ view, body[:, :2] @ side
    centre = view * (np.percentile(along, 5) + np.percentile(along, 95)) / 2 + side * np.median(across)
    return body, centre, view


def _in_zone(zone: dict[str, Any], p: np.ndarray) -> bool:
    """Whether a point lies over a placement target's footprint (convex hull, widened by PLACED_MARGIN_M) and
    between its bottom and a little above its top."""
    if not zone["zmin"] <= p[2] <= zone["zmax"]:
        return False
    hull = zone["hull"]
    if len(hull) < 3:
        return bool(np.min(np.linalg.norm(hull - p[:2], axis=1)) <= PLACED_MARGIN_M)
    centre = hull.mean(axis=0)
    for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        edge = b - a
        normal = np.array([edge[1], -edge[0]]) / (np.linalg.norm(edge) + 1e-9)
        if np.dot(centre - a, normal) > 0:
            normal = -normal  # outward
        if np.dot(p[:2] - a, normal) > PLACED_MARGIN_M:
            return False
    return True
