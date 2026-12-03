"""Where the base stands for what the arm has to do, and the way there.

The stance is chosen for its purpose: from it the arm reaches the target (the reach map, reach.py), the head camera,
looking down at the table as in the working posture, sees it, and the base and the upper body stay clear of what the
scene map holds; among those, the one the base gets to with the least driving and turning. It replaces a stance a
fixed distance out from a table's edge seen in the current view (the edge out of view 29 times, objects out of
reach from the stance, the base too close to raise the arms). The way there goes through the scene map's free cells
(scene.SceneMap.path), in straight segments the base drives one at a time, each looked at before it is driven.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from activemoma.integrations.astribot import reach as reach_map
from activemoma.integrations.astribot.scene import SceneMap

STANCE_R = np.round(np.arange(0.35, 0.951, 0.05), 3)  # the base's centre this far from the target, horizontally
STANCE_BEARINGS = np.radians(np.arange(0, 360, 10))  # all round the target
ARM_SIDE_RAD = (0.35, 0.2, 0.05, -0.1)  # the target this far to the arm's side of straight ahead, as the base faces
VIEW_MAX_RAD = 0.6  # the target within this of straight ahead: in the head camera's view looking down at the table
# what a stance costs, in metres of driving: per radian of turning, per step of the torso's bend at the waist and of its
# legs (reach.CONFIGS), standing where nothing was seen yet (looked at on the way), and per metre off what the policy asked
# for. The legs cost most: lower only where driving and bending the waist do not do.
TURN_COST_M, LEAN_COST_M, LEGS_COST_M, UNKNOWN_COST_M, PREFER_COST = 0.3, 0.1, 0.6, 0.4, 1.0
SIDE_RAD, SIDE_NEAR_RAD = np.radians(120), np.radians(75)  # stances within this of the way from the target to the base
KEEP_M = 0.3  # the stance planned before stays unless another is cheaper by this
# StanceSearch.nearest: the target this far to the arm's side, the first of these the map's cells reach (the arm,
# its shoulder to the side of the base's centre, reaches farthest about 30 deg to its side: 0.72 m by the map with its
# margin, 0.84 m by its cells, against 0.62 and 0.77 straight ahead)
NEAREST_SIDE_RAD = (0.52, 0.35, 0.2)


def wrap(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def to_base(p: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Episode-frame xy (N, 2) into the frame of a base at pose (x, y, yaw)."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = np.atleast_2d(np.asarray(p, dtype=float)[..., :2]) - np.asarray(pose[:2], dtype=float)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


@dataclass
class Stance:
    pose: np.ndarray  # x, y, yaw, episode frame
    config: int  # index into reach.CONFIGS: the torso the arm needs there (0: as it stands)
    cost: float
    known: bool  # the base's spot has been seen
    note: str = ""


NEAREST_NOTE = "nearest"  # Stance.note of StanceSearch.nearest


@dataclass
class StanceSearch:
    best: Stance | None
    tried: int = 0
    unreachable: int = 0  # the arm reaches the target from none of the headings there
    blocked: int = 0  # reached, but the base or the upper body would be too close to something
    beyond: int = 0  # of the unreachable: free and in the arm's reach, with something between it and the target
    stand: int = 0  # where the base may stand, whatever the arm reaches from there
    shut: int = 0  # of those: with something between it and the target
    reasons: list[str] = field(default_factory=list)
    # "reach" with no stance the map promises: of the spots where the base may stand, where it stands among them, the
    # one nearest the target (the cheapest to get to among those as near), turned as for the arm's reach; the arm's
    # own IK judges there (as the simulator's approach went to its stance and judged the reach there: the map's cells
    # are 5 cm, and its margin another; in one run the IK reached a plate 0.72 m off that the map with its margin
    # did not)
    nearest: Stance | None = None


def plan_stance(scene: SceneMap, target: np.ndarray, base_pose: np.ndarray, side: str = "left",
                purpose: str = "reach", near_m: float = 0.65, prefer: dict | None = None,
                facing_from: np.ndarray | None = None, keep: Stance | None = None,
                own: np.ndarray | None = None, eye_z: float | None = None,
                arm_off: np.ndarray | None = None) -> StanceSearch:
    """The stance for `target` (episode frame xyz; for "reach" the grasp point's height counts) from the base at
    `base_pose` (x, y, yaw). purpose "reach": the arm reaches it from above (the reach map); "near": the base `near_m`
    from it, facing it (to look at it, or a support's edge). `prefer` (soft): {"shift": metres to the right of the
    straight approach, "standoff": extra metres farther out} as the policy asked. `facing_from` (episode xy, where
    the base started): stances only on that side of the target, within SIDE_RAD (SIDE_NEAR_RAD to look at it) of the
    way from it to there (in one run, half way to a table the stance went round to its far side, and the
    base turned away from it). `keep`: the stance planned before, kept while it still does and nothing is cheaper by
    KEEP_M (each new view moved the best one a little). A spot with something between it and the target is no stance
    (SceneMap.open_between, with the object's `own` points and the camera's height `eye_z`): it counts among the
    unreachable, out of the arm's reach or out of view, and as `beyond`. `arm_off` (chassis xy): how far the camera
    has things off where the arm's model has them; the reach map is asked for where the arm's model has the target,
    that much off where the camera sees it from the stance, as the arm is then sent (pick's grasps, place's release)."""
    target = np.asarray(target, dtype=float)
    arm_off = np.zeros(2) if arm_off is None else np.asarray(arm_off, dtype=float)[:2]
    base_pose = np.asarray(base_pose, dtype=float)
    sign = -1.0 if side == "right" else 1.0
    radii = STANCE_R if purpose == "reach" else np.array([near_m])
    bearings = STANCE_BEARINGS
    if facing_from is not None:  # on the side the base comes from
        towards = float(np.arctan2(facing_from[1] - target[1], facing_from[0] - target[0]))
        half = SIDE_RAD if purpose == "reach" else SIDE_NEAR_RAD
        bearings = np.array([b for b in STANCE_BEARINGS if abs(wrap(b - towards)) <= half])
    pos = np.array([target[:2] + r * np.array([np.cos(b), np.sin(b)]) for r in radii for b in bearings])
    # Where the base stands, among the others: the rings' points lie 5 cm and 10 degrees apart, and a base within reach
    # but turned off had to shuffle to the nearest of them (39 of 146 base moves were under 0.15 m, 172 s; the
    # sweep's #130, 8.5 cm to a ring point through a cell it may not cross). It stands there: free and seen
    here = len(pos) if purpose == "reach" else None
    if here is not None:
        pos = np.vstack([pos, base_pose[None, :2]])
    if keep is not None:  # the stance planned before, among the others
        pos = np.vstack([pos, keep.pose[None, :2]])
    free = scene.free_for_base(pos)
    known = scene.is_known(pos)
    if here is not None:
        free[here] = known[here] = True
    open_ = np.zeros(len(pos), bool)  # asked only where the base may stand
    open_[free] = scene.open_between(pos[free], target, own, eye_z) if free.any() else False
    approach = target[:2] - base_pose[:2]  # the straight way in, for `prefer`
    approach = approach / max(float(np.linalg.norm(approach)), 1e-9)
    right = np.array([approach[1], -approach[0]])
    prefer = prefer or {}
    search = StanceSearch(best=None)
    full_lean = reach_map.CONFIGS.index((0, len(reach_map.LEANS_RAD) - 1))
    nearest_key = None

    def as_nearest(p: np.ndarray, is_known: bool, stands_here: bool = False) -> None:
        """`p` for StanceSearch.nearest: kept if it is nearer the target than the one kept so far (by the rings'
        step), or as near and cheaper to get to (where the base stands costs a turn at most: of two as near, it stays).
        One ring nearer counts: tried with the base's own spot counted a ring nearer than it measures, twelve of the
        sweep's layouts lost their second cube, the base staying 0.79 m from it with a spot at 0.75 m to go to."""
        nonlocal nearest_key
        to_target = float(np.arctan2(target[1] - p[1], target[0] - p[0]))
        # turned so that the target lies where the map's cells (without its margin) reach farthest that way
        yaw = next((wrap(to_target - sign * off) for off in NEAREST_SIDE_RAD
                    if reach_map.configs_reaching(np.array([*(to_base(target[None], np.array(
                        [p[0], p[1], wrap(to_target - sign * off)]))[0][:2] - arm_off), target[2]]), side,
                        margin=False)),
                   wrap(to_target - sign * NEAREST_SIDE_RAD[0]))
        cost = float(np.linalg.norm(p - base_pose[:2])) + TURN_COST_M * abs(wrap(yaw - base_pose[2])) \
            + (0.0 if is_known else UNKNOWN_COST_M)
        key = (round(float(np.linalg.norm(p - target[:2])) / (STANCE_R[1] - STANCE_R[0])), cost)
        if nearest_key is None or key < nearest_key:
            nearest_key = key
            search.nearest = Stance(np.array([p[0], p[1], yaw]), full_lean, cost, is_known, NEAREST_NOTE)

    if purpose == "reach":
        # Where the base stands is a spot where it may stand: with no stance the map promises, it leaves it only for
        # one nearer the target. (In one run, holding the second cube 0.79 m from the plate, no release
        # planned from there, the nearest was a spot as far from the plate at the table's other side; the base drove
        # 1.1 m towards it, then the nearest was the spot it had left, it drove back, and the plate was beyond reach
        # as before: 56 s.) Whatever lies between it and the target: from a spot no nearer the arm gets no farther
        # (not only with the way from here open: with a cube against a wall, that way open from one spot and
        # not from the next 10 cm on, and the base went to and fro between two spots each farther than the other).
        as_nearest(base_pose[:2], True, stands_here=True)
    for k, p in enumerate(pos):
        search.tried += 1
        search.stand += int(free[k])
        search.shut += int(free[k] and not open_[k])
        to_target = float(np.arctan2(target[1] - p[1], target[0] - p[0]))
        if purpose == "reach" and free[k] and open_[k] and k != here:  # for StanceSearch.nearest (the base's own spot: above)
            as_nearest(p, bool(known[k]))
        reached = []
        for off in (ARM_SIDE_RAD if purpose == "reach" else (0.0,)):
            yaw = wrap(to_target - sign * off)
            local = to_base(target[None], np.array([p[0], p[1], yaw]))[0]
            if abs(np.arctan2(local[1], local[0])) > VIEW_MAX_RAD:
                continue
            if purpose != "reach":
                reached.append((yaw, 0))
                continue
            config = reach_map.config_needed(np.array([local[0] - arm_off[0], local[1] - arm_off[1], target[2]]), side)
            if config is not None:
                reached.append((yaw, config))
        if not reached:
            search.unreachable += 1
            continue
        if not free[k]:
            search.blocked += 1
            continue
        if not open_[k]:
            search.unreachable += 1
            search.beyond += 1
            continue
        for yaw, config in reached:
            legs, bend = reach_map.CONFIGS[config]
            cost = float(np.linalg.norm(p - base_pose[:2])) + TURN_COST_M * abs(wrap(yaw - base_pose[2])) \
                + LEAN_COST_M * bend + LEGS_COST_M * legs + (0.0 if known[k] else UNKNOWN_COST_M)
            if "shift" in prefer:  # to the right of the straight way in, as the policy asked
                cost += PREFER_COST * abs(float(np.dot(p - target[:2], right)) - float(prefer["shift"]))
            if "standoff" in prefer:  # farther out than the nearest stance
                cost += PREFER_COST * max(0.0, float(prefer["standoff"]) - (float(np.linalg.norm(p - target[:2]))
                                                                              - float(radii[0])))
            if keep is not None and k == len(pos) - 1:
                if abs(wrap(yaw - float(keep.pose[2]))) > 0.2:
                    continue  # the kept stance as it was planned: its heading too
                cost -= KEEP_M  # kept unless another is cheaper by KEEP_M
            if search.best is None or cost < search.best.cost:
                search.best = Stance(np.array([p[0], p[1], yaw]), config, cost, bool(known[k]))
    return search


def next_segment(scene: SceneMap, start: np.ndarray, goal: np.ndarray, max_step: float, stop_short: float = 0.0
                 ) -> tuple[np.ndarray, float, np.ndarray | None] | None:
    """The next straight segment of the way from `start` to `goal` (episode xy): (its end, how far along it the base
    may go now, a point to look at before going farther or None). The segment runs to the farthest point of the planned
    way the base can reach in a straight line (within max_step), ending at least `stop_short` from the goal; "may go now"
    stops where something is in the way or where it has not been seen yet, and only the latter is given to look at.
    None when the scene map has no way there."""
    way = scene.path(start, goal)
    if way is None:
        return None
    start = np.asarray(start, dtype=float)[:2]
    way[0] = start
    way[-1] = np.asarray(goal, dtype=float)[:2]
    end = way[1] if len(way) > 1 else way[0]
    for p in way[1:]:  # the farthest point in a straight line through cells the base may cross
        if float(np.linalg.norm(p - start)) > max_step:
            break
        if scene.line_free(start, p, known_only=False) + 1e-6 < float(np.linalg.norm(p - start)):
            break
        end = p
    length = float(np.linalg.norm(end - start))
    short = stop_short - float(np.linalg.norm(end - way[-1]))
    if short > 0.0 and length > 0.0:
        end = start + (end - start) * max(0.0, length - short) / length
        length = max(0.0, length - short)
    clear = min(length, scene.line_free(start, end, known_only=False))  # nothing in the way
    seen = min(clear, scene.line_free(start, end, known_only=True))
    look = None
    if seen < clear - 1e-6:  # the first unseen stretch, to look at; not what is too near something (in one run the base
        u = (end - start) / max(length, 1e-9)  # turned 90 deg to look at a stretch too near the table)
        look = start + u * min(length, seen + 0.75)
    return end, seen, look
