"""Joint-space grasp planning for the Astribot S1's arm on the 5090, with the robot side's own kinematics
(astribot/robot_side/arm_kinematics.py) and the SDK's arm model (astribot/robot_model).

From the pretask pose, the grasps straight down on a cube need the arm reconfigured by 1.3-1.85 rad, and no straight
end-effector line gets there without passing a joint limit (seen on the robot, reproduced here). So pick reaches the
pregrasp with a joint-space move (sdk_arm.move_joints) and only the descent and the lift are straight lines. This picks
the pregrasp joints: an IK solution from which the descent and the lift plan as the robot side will plan them, whose
joint path from where the arm is and back to the pretask pose passes the robot side's own checks, and which moves the
arm least. When the arm cannot reach with the torso as it is, the torso can lean the upper body forward on the way to the
pregrasp (sdk_arm.move_joints with torso): the planner then checks that whole-body joint line and the way back, with the
torso pose at every waypoint and the other arm as well.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np

ROBOT_SIDE = Path(__file__).resolve().parents[3] / "astribot" / "robot_side"
MODEL = Path(__file__).resolve().parents[3] / "astribot" / "robot_model"
IK_SEEDS = 12  # random seeds besides the current and the home joints (30 took 44 s of planning a pick)
REACH_SEEDS = 4  # random seeds for the quick check that a target can be reached at all
IK_POS_TOL_M, IK_ROT_TOL_RAD = 0.002, np.radians(0.5)
# The robot side's plan_line accepts 2 mm and 0.5 deg at the target (twice that on the way); planned lines must make
# these, so a line the robot side plans from a slightly different start still passes (a plan
# at 0.44 deg came out at 0.6 deg there). A leaning torso may settle up to TORSO_SLACK_RAD off at the waist: the descent
# must also plan with it that far either way.
LINE_POS_TOL_M, LINE_ROT_TOL_RAD, TORSO_SLACK_RAD = 0.0012, np.radians(0.3), 0.04
# Ways back to the working pose through one point, by how far the hand goes first (to its own side, back towards the base,
# up), the first from which both joint paths are clear. Out to its own side, when asked for, and straight up when the
# joint path from where it is is blocked.
OUT_WAYS_M = ((0.2, 0.1, 0.05), (0.15, 0.1, 0.05), (0.1, 0.1, 0.05), (0.1, 0.05, 0.05), (0.05, 0.05, 0.05))
UP_WAYS_M = ((0.0, 0.0, 0.08), (0.0, 0.0, 0.15))
ARM_SPAN_M = 0.605  # shoulder to wrist at most (0.596, over the whole joint range), and the IK's tolerance
# What a path keeps above what the camera saw standing (scene.SeenHeights): its margin, but for this share of the path from an
# end that is closer itself; and the arm's links, this thick about the line through their joints
RELAX_SHARE, LINK_RADIUS_M = 0.3, 0.05


def _kinematics():
    if str(ROBOT_SIDE) not in sys.path:
        sys.path.insert(0, str(ROBOT_SIDE))
    import arm_kinematics

    return arm_kinematics


MIN_JERK_PEAK = 1.875  # sdk_arm.MIN_JERK_PEAK: peak / mean speed of the min-jerk profile


def move_seconds(need_s: float, ramp_s: float) -> float:
    """How long the robot side takes for a streamed move that needs need_s at its speed limit all the way, as
    sdk_arm.Course reckons it: ramp_s (live min_move_s) for one short enough to keep under the limit on a min-jerk
    course of that length; else a rise to the limit and a fall from it that are the two halves of that course, with
    the limit kept between them."""
    return ramp_s + max(0.0, need_s - ramp_s / MIN_JERK_PEAK)


class ArmPlanner:
    def __init__(self, side: str, cfg: dict) -> None:
        ak = _kinematics()
        self.ak = ak
        self.side = side
        self.kin = ak.ArmKinematics(side, urdf=MODEL / "astribot_whole_body.urdf",
                                    limits_urdf=MODEL / f"astribot_arm_{side}.urdf")
        other = "right" if side == "left" else "left"
        self.other_kin = ak.ArmKinematics(other, urdf=MODEL / "astribot_whole_body.urdf")  # FK only
        self.home_q = np.asarray(cfg["live"]["pretask"][f"arm_{side}"], dtype=np.float64)
        self.other_q = np.asarray(cfg["live"]["pretask"][f"arm_{other}"], dtype=np.float64)  # as low as it goes while it stays
        self.torso = ak.TorsoChain(MODEL / "astribot_whole_body.urdf")
        self.min_z = float(cfg["gripper_min_z"])
        self.min_z_floor = float(cfg.get("gripper_min_z_floor", cfg["gripper_min_z"]))
        self.line_min_z = self.min_z  # a pick's own floor for its straight lines (pregrasp's min_z), as its pose commands
        self.points = np.asarray(cfg["ee_frame"]["gripper_points_in_ee"], dtype=np.float64)
        self.box = (np.asarray(cfg["workspace_min"], dtype=np.float64), np.asarray(cfg["workspace_max"], dtype=np.float64))
        self.pretask_torso = cfg["live"]["pretask"]["torso"]
        self.step, self.body = 0.02, 0.20  # sdk_arm.py JOINT_PATH_STEP_RAD, BODY_CLEARANCE_M
        self.live = cfg["live"]  # the robot side's speed limits and longest move (sdk_arm.move_pose)

    def world_t_torso(self, torso_joints=None) -> np.ndarray:
        return self.torso.endpoint(self.pretask_torso if torso_joints is None else list(torso_joints))

    def kin_of(self, side: str):
        return self.kin if side == self.side else self.other_kin

    def can_span(self, target: np.ndarray, world_t_torso: np.ndarray) -> bool:
        """Whether the wrist can get to `target` (4x4, end effector) from the shoulder at all, the cheapest way to tell
        most targets out of reach, before any IK."""
        frames = self.kin.frames(self.home_q, world_t_torso)
        wrist_in_ee = np.linalg.inv(frames[-1])[:3, :3] @ (frames[6][:3, 3] - frames[-1][:3, 3])
        return float(np.linalg.norm(target[:3, 3] + target[:3, :3] @ wrist_in_ee - frames[1][:3, 3])) <= ARM_SPAN_M

    def other_arm_low(self, world_t_torso: np.ndarray) -> bool:
        """Whether this torso takes the other arm, at its working joints, below the lowest height allowed."""
        return self.other_kin.lowest(self.other_q, world_t_torso, self.points) < self.min_z + 0.005

    def _outside_box(self, p: np.ndarray, margin: float = 0.0) -> bool:
        return bool(np.any(p < self.box[0] + margin) or np.any(p > self.box[1] - margin))

    @staticmethod
    def _over_seen(frames: list, hand: np.ndarray, heights) -> float:
        """How far the arm at these joint frames, with `hand` the points of its hand and of what that holds, is above what
        stands under it (SeenHeights): its joints from the shoulder on and two points on each link, the links' undersides
        (a link is up to 0.25 m long; what stands between its joints would not be looked at)."""
        knots = np.array([m[:3, 3] for m in frames[1:]])
        step = (knots[1:] - knots[:-1]) / 3.0
        links = np.vstack([knots, knots[:-1] + step, knots[:-1] + 2.0 * step]) - [0.0, 0.0, LINK_RADIUS_M]
        return heights.clearance(np.vstack([hand, links]))

    @staticmethod
    def _keep_along(heights, start: float, end: float):
        """How far above what stands there a path has to keep, by how far along it is (0 to 1): the margin; from an end
        closer than that (`start`, `end`: how far it is there), a centimetre less than that end, back to the margin over
        RELAX_SHARE of the path (one close end let a whole path off, and it could enter a bottle half way)."""
        margin = heights.margin
        at_start, at_end = min(margin, start - 0.01), min(margin, end - 0.01)
        return lambda s: min(margin, at_start + (margin - at_start) * s / RELAX_SHARE,
                             at_end + (margin - at_end) * (1.0 - s) / RELAX_SHARE)

    def _hand_points(self, q: np.ndarray, world_t_torso: np.ndarray, points: np.ndarray) -> tuple[list, np.ndarray]:
        frames = self.kin.frames(q, world_t_torso)
        return frames, frames[-1][:3, 3] + points @ frames[-1][:3, :3].T

    def path_problem(self, q0: np.ndarray, q1: np.ndarray, world_t_torso: np.ndarray | None,
                     points: np.ndarray | None = None, torso0=None, torso1=None, heights=None) -> str | None:
        """What sdk_arm.move_joints would refuse on the joint line from q0 to q1 (the margin of 5 mm on heights and
        workspace and 2 cm from the torso keeps the robot side's own check from failing on a rounding), or None.
        `points`: the gripper's points in the end-effector frame, by default the robot side's (more for a held object).
        With torso0 and torso1 the torso moves along the same line (world_t_torso is not used) and the other arm, at its
        pretask joints, is checked too. `heights` (scene.SeenHeights): what the camera saw standing around, to keep its
        margin above on the way, unless an end of the path is closer itself (the sag of a joint path left 2-4 cm over the
        table in one run; a fixed height over the table let a 15 cm bottle through)."""
        points = self.points if points is None else points
        t0 = None if torso0 is None else np.asarray(torso0, dtype=np.float64)
        t1 = None if torso1 is None else np.asarray(torso1, dtype=np.float64)

        def wt_at(s: float) -> np.ndarray:
            return world_t_torso if t0 is None else self.torso.endpoint(t0 + s * (t1 - t0))

        travel = max(float(np.abs(q1 - q0).max()), 0.0 if t0 is None else float(np.abs(t1 - t0).max()))
        n = max(1, int(np.ceil(travel / self.step)))
        # as sdk_arm.move_joints: no lower than gripper_min_z, or than the arm already is
        floor = self.ak.gripper_floor(self.min_z, self.min_z_floor, None, self._lowest(q0, wt_at(0.0)))
        keep = None if heights is None else self._keep_along(
            heights, self._over_seen(*self._hand_points(q0, wt_at(0.0), points), heights),
            self._over_seen(*self._hand_points(q1, wt_at(1.0), points), heights))
        for s in np.linspace(0.0, 1.0, n + 1)[1:]:
            wt = wt_at(s)
            frames = self.kin.frames(q0 + s * (q1 - q0), wt)
            ee = frames[-1]
            gripper = ee[:3, 3] + points @ ee[:3, :3].T
            if min(min(m[2, 3] for m in frames[1:]), gripper[:, 2].min()) < floor + 0.005:
                return f"passes below z = {floor:.3f} m"
            if keep is not None and self._over_seen(frames, gripper, heights) < keep(s):
                return f"passes less than {keep(s):.3f} m above what stands there"
            near = [m[:2, 3] for m in frames[-4:]] + list(gripper[:, :2])
            if min(float(np.hypot(*(p - wt[:2, 3]))) for p in near) < self.body + 0.02:
                return "passes too near the torso"
            if self._outside_box(ee[:3, 3], 0.005):
                return "leaves the workspace"
            if t0 is not None and self.other_arm_low(wt):
                return f"the other arm passes below z = {self.min_z} m"
        return None

    def line_ok(self, q0: np.ndarray, target: np.ndarray, world_t_torso: np.ndarray,
                points: np.ndarray | None = None, heights=None, why: list | None = None) -> np.ndarray | None:
        """The joints at the end of the straight end-effector line the robot side would plan from q0, or None; above
        line_min_z (a pick's floor, else gripper_min_z), or no lower than the arm already is, as sdk_arm.move_pose;
        with `heights`, as path_problem's. `why`: given, gets the reason when None (for the log)."""
        points = self.points if points is None else points
        say = why.append if why is not None else (lambda _: None)
        try:
            joints, poses = self.kin.plan_line(q0, world_t_torso, target, pos_tol=LINE_POS_TOL_M, rot_tol=LINE_ROT_TOL_RAD)
        except ValueError as exc:
            say(f"no straight line ({exc})")
            return None
        asked = None if self.line_min_z == self.min_z else self.line_min_z
        floor = self.ak.gripper_floor(self.min_z, self.min_z_floor, asked, self._lowest(q0, world_t_torso))
        keep = None if heights is None else self._keep_along(
            heights, self._over_seen(*self._hand_points(q0, world_t_torso, points), heights),
            self._over_seen(*self._hand_points(joints[-1], world_t_torso, points), heights))
        def lowest(q: np.ndarray, pose: np.ndarray) -> tuple[list, np.ndarray, float]:
            frames = self.kin.frames(q, world_t_torso)
            hand = pose[:3, 3] + points @ pose[:3, :3].T
            return frames, hand, min(min(m[2, 3] for m in frames[1:]), float(hand[:, 2].min()))

        for k, (q, pose) in enumerate(zip(joints, poses, strict=True)):
            frames, hand, low = lowest(q, pose)
            if low < floor:
                if why is not None:  # for the log, how far below at the line's lowest (20:27: 0.1 cm at the first point
                    # under, 5 cm at its end)
                    low = min([low] + [lowest(q2, p2)[2] for q2, p2 in zip(joints[k + 1:], poses[k + 1:], strict=True)])
                say(f"goes {100 * (floor - low):.1f} cm below z = {floor:.3f} m")
                return None
            if self._outside_box(pose[:3, 3]):
                say("leaves the workspace")
                return None
            if keep is not None and self._over_seen(frames, hand, heights) < keep((k + 1) / len(joints)):
                say("comes too near what stands there")
                return None
        if self.line_seconds(q0, joints, target, world_t_torso) > float(self.live.get("max_move_s", np.inf)):
            say("takes longer than max_move_s")
            return None  # the robot side refuses it as too long (after 20 s of checking it)
        return joints[-1]

    def line_seconds(self, q0: np.ndarray, joints: np.ndarray, target: np.ndarray, world_t_torso: np.ndarray) -> float:
        """How long the robot side takes for a straight line through these joints at its speed limits, as
        sdk_arm.move_pose reckons it: the slowest of the hand's travel, its turn and the largest joint step."""
        path = np.vstack([q0, joints])
        dist, angle = self.ak.pose_error(self.kin.fk(q0, world_t_torso), target)
        joint_travel = (len(path) - 1) * float(np.abs(np.diff(path, axis=0)).max()) if len(path) > 1 else 0.0
        return move_seconds(max(dist / float(self.live["max_speed_mps"]), angle / float(self.live["max_rot_speed_rps"]),
                                joint_travel / float(self.live["max_joint_speed_rps"])), float(self.live.get("min_move_s", 0.0)))

    def _lowest(self, q: np.ndarray, world_t_torso: np.ndarray, points: np.ndarray | None = None, kin=None) -> float:
        """As sdk_arm._lowest: the lowest of the arm's joint frames from the shoulder on and the gripper's points."""
        return (self.kin if kin is None else kin).lowest(q, world_t_torso, self.points if points is None else points)

    def reachable(self, target: np.ndarray, world_t_torso: np.ndarray, seeds: list[np.ndarray],
                  rng: np.random.Generator | None = None) -> bool:
        """Whether some joints put the end effector at `target` (4x4), from these seeds and REACH_SEEDS random ones: the
        quick check before planning a reach there in full (unreachable combinations of torso and hand
        orientation took most of the 44 s a pick spent planning)."""
        if not self.can_span(target, world_t_torso):
            return False
        rng = np.random.default_rng(1) if rng is None else rng
        for seed in list(seeds) + [rng.uniform(self.kin.lower, self.kin.upper) for _ in range(REACH_SEEDS)]:
            _, pos_err, rot_err = self.kin.ik(target, world_t_torso, seed)
            if pos_err <= IK_POS_TOL_M and rot_err <= IK_ROT_TOL_RAD:
                return True
        return False

    def _down_and_up(self, q: np.ndarray, grasp: np.ndarray, lift: np.ndarray, world_t_torso: np.ndarray,
                     carry: np.ndarray) -> np.ndarray | None:
        """The descent from q to grasp and the lift from where it ends, both planned with this torso pose; the lift's end
        joints, or None. With the torso settled a little off, the descent ends elsewhere, and once the lift after a
        release from there ran the wrist into its limits (0.6 deg off at the target, the robot side refused it)."""
        down = self.line_ok(q, grasp, world_t_torso, carry)
        return None if down is None else self.line_ok(down, lift, world_t_torso)

    def pregrasp_seeds(self, q_now: np.ndarray, q_home: np.ndarray, seeds: int = IK_SEEDS,
                       rng: np.random.Generator | None = None) -> list[np.ndarray]:
        """The IK seeds pregrasp starts from, in order: where the arm is, its working pose, then random ones."""
        rng = np.random.default_rng(0) if rng is None else rng
        return [q_now, q_home] + [rng.uniform(self.kin.lower, self.kin.upper) for _ in range(seeds)]

    def _carrying(self, held: np.ndarray | None) -> np.ndarray:
        """The points to keep up: the gripper's, and those of what it holds (in the end-effector frame)."""
        return self.points if held is None else np.vstack([self.points, held])

    def _setup(self, world_t_torso, pre, held, torso_now, torso, torso_home, lift):
        """What pregrasp checks with: the points to keep up, the lift, the torso poses to plan the lines with (the target
        and its slack), whether the torso straightens on the way back."""
        carry = self._carrying(held)
        lift = pre if lift is None else lift
        slack = []
        if torso is not None:
            world_t_torso = self.world_t_torso(torso)
            slack = [self.world_t_torso(self.ak.leaned(torso, d)) for d in (-TORSO_SLACK_RAD, TORSO_SLACK_RAD)]
        straighten = torso is None and torso_now is not None and torso_home is not None and \
            float(np.abs(np.asarray(torso_now, dtype=np.float64) - np.asarray(torso_home, dtype=np.float64)).max()) > 0.025
        return carry, lift, slack, straighten, world_t_torso

    def _clear_level(self, q, q_now, q_home, world_t_torso, grasp, carry, lift, slack, straighten, torso_now, torso,
                     torso_home, heights=None) -> int:
        """How the pregrasp joints q do (pregrasp's checks), the cheapest check first: 0, the joint path there from q_now
        or back to q_home is blocked, or the descent or the lift (also with the torso's slack) does not plan; 1, all
        clear, but the joint paths come too close to what stands there (`heights`); 2, clear of that too."""
        def there(seen):
            if torso is None:
                return self.path_problem(q_now, q, world_t_torso, carry, heights=seen)
            return self.path_problem(q_now, q, None, carry, torso_now, torso, heights=seen)

        if there(None):
            return 0
        down = self.line_ok(q, grasp, world_t_torso, carry)
        up = None if down is None else self.line_ok(down, lift, world_t_torso)
        if up is None or any(self._down_and_up(q, grasp, lift, wt, carry) is None for wt in slack):
            return 0

        def back(seen):
            if straighten:
                return self.path_problem(up, q_home, None, None, torso_now, torso_home, heights=seen)
            if torso is None:
                return self.path_problem(up, q_home, world_t_torso, heights=seen)
            return self.path_problem(up, q_home, None, None, torso, torso_home, heights=seen)

        if back(None):
            return 0
        return 2 if heights is None or not (there(heights) or back(heights)) else 1

    def pregrasp(self, q_now: np.ndarray, q_home: np.ndarray, world_t_torso: np.ndarray, pre: np.ndarray,
                 grasp: np.ndarray, seeds: int = IK_SEEDS, rng: np.random.Generator | None = None,
                 held: np.ndarray | None = None, torso_now=None, torso=None, torso_home=None,
                 lift: np.ndarray | None = None, min_z: float | None = None, heights=None
                 ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Joints at the pregrasp pose `pre` (4x4, end effector) from which the straight descent to `grasp` and the lift
        to `lift` (default: back to pre) plan, whose joint paths from q_now and back to q_home are clear: the one moving
        the arm least with those paths clear of what stands there (`heights`, scene.SeenHeights), and the one moving it
        least without looking at that (None where there is none). `held`: points of an object in the hand (end-effector frame), kept above the lowest
        height too on the way there and down (place); the robot side does not know of it. With `torso`, the torso moves
        there from torso_now on the way to the pregrasp, the descent and the lift are planned with it there (also with
        the waist TORSO_SLACK_RAD off either way), and the way back to q_home takes it to torso_home (world_t_torso is
        then the torso at torso_now). Without, a torso leaning away from torso_home is straightened on the way back.
        PlannerPool gives the same answers with the seeds spread over worker processes."""
        carry, lift, slack, straighten, wt = self._setup(world_t_torso, pre, held, torso_now, torso, torso_home, lift)
        best: dict[int, tuple] = {}
        found = []
        with self._line_floor(min_z):
            for seed in self.pregrasp_seeds(q_now, q_home, seeds, rng):
                q, pos_err, rot_err = self.kin.ik(pre, wt, seed)
                if pos_err > IK_POS_TOL_M or rot_err > IK_ROT_TOL_RAD or any(np.abs(q - f).max() < 0.05 for f in found):
                    continue
                found.append(q)
                cost = float(np.abs(q - q_now).max())
                if 2 in best and cost >= best[2][0]:
                    continue
                level = self._clear_level(q, q_now, q_home, wt, grasp, carry, lift, slack, straighten, torso_now, torso,
                                          torso_home, heights)
                if level and (level not in best or cost < best[level][0]):
                    best[level] = (cost, q)
        high = best.get(2)
        low = min((b for b in best.values()), key=lambda b: b[0], default=None)
        return None if high is None else high[1], None if low is None else low[1]

    def why_not(self, q_now: np.ndarray, q_home: np.ndarray, world_t_torso: np.ndarray, pre: np.ndarray,
                grasp: np.ndarray, seeds: int = IK_SEEDS, rng: np.random.Generator | None = None,
                held: np.ndarray | None = None, torso_now=None, torso=None, torso_home=None,
                lift: np.ndarray | None = None, min_z: float | None = None, heights=None) -> dict[str, int]:
        """For the log when pregrasp found no plan: the first of pregrasp's checks (_clear_level, in its order) each
        distinct IK solution at `pre` fails, counted by reason ("no safe way" again and again, and nothing told
        which check it was)."""
        carry, lift, slack, straighten, wt = self._setup(world_t_torso, pre, held, torso_now, torso, torso_home, lift)
        counts: dict[str, int] = {}
        found: list[np.ndarray] = []
        with self._line_floor(min_z):
            for seed in self.pregrasp_seeds(q_now, q_home, seeds, rng):
                q, pos_err, rot_err = self.kin.ik(pre, wt, seed)
                if pos_err > IK_POS_TOL_M or rot_err > IK_ROT_TOL_RAD or any(np.abs(q - f).max() < 0.05 for f in found):
                    continue
                found.append(q)
                if torso is None:
                    there = self.path_problem(q_now, q, wt, carry)
                else:
                    there = self.path_problem(q_now, q, None, carry, torso_now, torso)
                why: list[str] = []
                if there:
                    reason = f"the way there {there}"
                elif (down := self.line_ok(q, grasp, wt, carry, why=why)) is None:
                    reason = f"the way down {why[-1] if why else ''}"
                elif (up := self.line_ok(down, lift, wt, why=why)) is None:
                    reason = f"the lift {why[-1] if why else ''}"
                elif any(self._down_and_up(q, grasp, lift, w, carry) is None for w in slack):
                    reason = "the way down or the lift with the waist off by its slack"
                else:
                    if straighten:
                        back = self.path_problem(up, q_home, None, None, torso_now, torso_home)
                    elif torso is None:
                        back = self.path_problem(up, q_home, wt)
                    else:
                        back = self.path_problem(up, q_home, None, None, torso, torso_home)
                    reason = f"the way back {back}" if back else "clear"
                counts[reason] = counts.get(reason, 0) + 1
        return counts

    @contextlib.contextmanager
    def _line_floor(self, min_z: float | None):
        """pregrasp's straight lines (the descent, the lift) planned above a pick's own floor (its pose commands carry
        it to the robot side, which takes it down to gripper_min_z_floor); the joint paths keep gripper_min_z."""
        saved = self.line_min_z
        self.line_min_z = self.min_z if min_z is None else max(float(min_z), self.min_z_floor)
        try:
            yield
        finally:
            self.line_min_z = saved

    def seed_result(self, seed, q_now, q_home, world_t_torso, pre, grasp, held=None, torso_now=None, torso=None,
                    torso_home=None, lift=None, min_z=None, heights=None) -> tuple[np.ndarray, bool, int]:
        """One seed of pregrasp, on its own (for a worker process): the IK solution from it, whether that reaches pre,
        and how pregrasp's checks go from it (_clear_level)."""
        carry, lift, slack, straighten, wt = self._setup(world_t_torso, pre, held, torso_now, torso, torso_home, lift)
        q, pos_err, rot_err = self.kin.ik(pre, wt, seed)
        ok = pos_err <= IK_POS_TOL_M and rot_err <= IK_ROT_TOL_RAD
        with self._line_floor(min_z):
            return q, ok, self._clear_level(q, q_now, q_home, wt, grasp, carry, lift, slack, straighten, torso_now, torso,
                                            torso_home, heights) if ok else 0

    @staticmethod
    def select_pregrasp(results: list[tuple[np.ndarray, bool, int]], q_now: np.ndarray
                        ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """pregrasp's choice from every seed's seed_result, in seed order: of the IK solutions not within 0.05 rad of an
        earlier one, the one moving the arm least clear of what stands there and the one moving it least without looking
        at that (the earliest of equals)."""
        high, low, found = None, None, []
        for q, ok, level in results:
            if not ok or any(np.abs(q - f).max() < 0.05 for f in found):
                continue
            found.append(q)
            cost = float(np.abs(q - q_now).max())
            if level == 2 and (high is None or cost < high[0]):
                high = (cost, q)
            if level and (low is None or cost < low[0]):
                low = (cost, q)
        return None if high is None else high[1], None if low is None else low[1]

    def route_home(self, q_now: np.ndarray, q_home: np.ndarray, world_t_torso: np.ndarray, torso_now=None, torso_home=None,
                   held: np.ndarray | None = None, heights=None, out: bool = False,
                   only_out: bool = False, say=None) -> list[np.ndarray] | None:
        """Joint targets from q_now back to q_home (with torso_home, the torso going from torso_now to it on the last of
        them), each path clear (in one run the way home after the second release passed below
        the allowed height at 42%; the arm, being redundant, had ended the lift in another configuration than planned):
        with `out`, through a point out to the arm's own side (OUT_WAYS_M); else straight there; else through a point
        straight above the hand (UP_WAYS_M); all clear of what stands there (`heights`, scene.SeenHeights) where they can.
        None when none is clear (only_out: when no way out is). `held`: points of a held object in the end-effector frame.
        `say`: told when no way keeps clear of what stands there and the arm goes by the lowest height allowed only."""
        carry = self._carrying(held)
        side = -1.0 if self.side == "right" else 1.0  # chassis y: the left arm's side is +y

        def route_keeping(seen) -> list[np.ndarray] | None:
            def blocked_back(q):
                if torso_home is not None and torso_now is not None:
                    return self.path_problem(q, q_home, None, carry, torso_now, torso_home, heights=seen)
                return self.path_problem(q, q_home, world_t_torso, carry, heights=seen)

            def through(ways):
                for across, back, up in ways:
                    target = self.kin.fk(q_now, world_t_torso)
                    target[:3, 3] += [-back, side * across, up]
                    q, pos_err, rot_err = self.kin.ik(target, world_t_torso, q_now)
                    if pos_err <= IK_POS_TOL_M and rot_err <= IK_ROT_TOL_RAD and \
                            not self.path_problem(q_now, q, world_t_torso, carry, heights=seen) and not blocked_back(q):
                        return [q, q_home]
                return None

            route = through(OUT_WAYS_M) if out or only_out else None
            if route is not None or only_out:
                return route
            return [q_home] if blocked_back(q_now) is None else through(UP_WAYS_M)

        route = route_keeping(heights)  # clear of what stands there if it can, as a reach is planned; else as low as allowed
        if route is not None or heights is None:
            return route
        route = route_keeping(None)
        if route is not None and say is not None:
            say("[plan] no way back keeps clear of what the camera saw standing there: going by the lowest height allowed")
        return route

    def raised_arms(self, pretask: dict, lowest_z: float) -> dict | None:
        """Both arms' working joints with everything at or above lowest_z, each hand raised as it is turned; None when the
        configured joints are (or the raise cannot be solved, as for a platform high above the configured pose)."""
        world_t_torso = self.world_t_torso()
        arms, raised = {}, False
        for side in ("left", "right"):
            kin, q = self.kin_of(side), np.asarray(pretask[f"arm_{side}"], dtype=np.float64)
            low = self._lowest(q, world_t_torso, kin=kin)
            if low < lowest_z:
                target = kin.fk(q, world_t_torso)
                target[2, 3] += lowest_z - low
                q, pos_err, rot_err = kin.ik(target, world_t_torso, q)
                if pos_err > IK_POS_TOL_M or rot_err > IK_ROT_TOL_RAD:
                    return None
                raised = True
            arms[f"arm_{side}"] = [float(v) for v in q]
        return arms if raised else None

    def arms_lowest(self, arms: dict) -> float:
        """The lowest point of both arms at these joints, with the working torso."""
        world_t_torso = self.world_t_torso()
        return min(self._lowest(np.asarray(arms[f"arm_{side}"], dtype=np.float64), world_t_torso, kin=self.kin_of(side))
                   for side in ("left", "right"))

    def farthest_forward(self, joints: dict, torso) -> float:
        """How far forward of the base's centre a gripper point of either arm comes at these joints ({"left": q, "right": q})."""
        world_t_torso = self.world_t_torso(torso)
        out = -np.inf
        for side, q in joints.items():
            ee = self.kin_of(side).fk(q, world_t_torso)
            out = max(out, float((ee[:3, 3] + self.points @ ee[:3, :3].T)[:, 0].max()))
        return out


# Planning in worker processes: the seeds of every reach pregrasp tries spread over PLAN_WORKERS processes
# (ASTRIBOT_PLAN_WORKERS, 0: in this process), each with its own ArmPlanner, the same answers as one after another. In
# one process the joint-space plans took 10-33 s before a pick or a place moved (a run, replayed offline); the 5090 has
# 32 cores. Forked from a fork server, not from the backend, whose threads (the robot server) fork would copy mid-state.
PLAN_WORKERS = 16
_WORKER: ArmPlanner | None = None
_POOLS: dict = {}


def _worker_start(side: str, cfg: dict, backend: int) -> None:
    """A worker's set-up: its own arm planner; Ctrl+C left to the backend (sixteen tracebacks otherwise);
    and a watch that ends the worker once the backend process (pid `backend`) or the fork server it came from is gone.
    An ended backend's workers otherwise wait on forever (a killed benchmark left all sixteen running; the
    fork server in turn stays up until its last worker has ended)."""
    import os
    import signal
    import threading
    import time

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = os.getppid()

    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:  # the number reused by another user's process
            return False
        return True

    def watch() -> None:
        while os.getppid() == parent and alive(backend):
            time.sleep(1.0)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()
    global _WORKER
    _WORKER = ArmPlanner(side, cfg)


def _worker_seed(call: dict) -> tuple[np.ndarray, bool, int]:
    return _WORKER.seed_result(**call)


def _worker_reachable(args: tuple) -> bool:
    return _WORKER.reachable(*args)


def _worker_ready() -> bool:
    return _WORKER is not None


class PlannerPool:
    def __init__(self, side: str, cfg: dict, workers: int) -> None:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        # A fork server: one clean process (no threads) that imports this module once, then forks the workers, which
        # share its memory (each spawned worker imported the whole package again, about 0.9 GB and the
        # "not installed" warnings each; forking the backend itself would copy its threads mid-state)
        import os

        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload([__name__])
        self.workers = workers
        self.executor = ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_worker_start,
                                            initargs=(side, cfg, os.getpid()))

    def warm(self) -> None:
        """Start every worker now (each loads the arm model, about 2 s), without waiting for them."""
        for _ in range(self.workers):
            self.executor.submit(_worker_ready)

    def reachable_many(self, checks: list[tuple]) -> list[bool]:
        """ArmPlanner.reachable for each of `checks` (its arguments), at once."""
        return [job.result() for job in [self.executor.submit(_worker_reachable, args) for args in checks]]

    def submit_pregrasp(self, planner: ArmPlanner, call: dict) -> list:
        """ArmPlanner.pregrasp with these keyword arguments, started: one job per seed (collect gives the answer)."""
        return [self.executor.submit(_worker_seed, {**call, "seed": seed})
                for seed in planner.pregrasp_seeds(call["q_now"], call["q_home"])]

    @staticmethod
    def collect(planner: ArmPlanner, jobs: list, q_now: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        return planner.select_pregrasp([job.result() for job in jobs], q_now)

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


def planner_pool(side: str, cfg: dict) -> PlannerPool | None:
    """The worker pool for this arm, started on first use; None when planning stays in this process."""
    import os

    workers = int(os.environ.get("ASTRIBOT_PLAN_WORKERS", PLAN_WORKERS))
    if workers <= 0:
        return None
    if (side, workers) not in _POOLS:
        try:
            _POOLS[(side, workers)] = PlannerPool(side, cfg, workers)
        except TimeoutError:  # the trial's time limit
            raise
        except Exception as exc:  # planning goes on in this process
            print(f"[plan] no planning workers ({type(exc).__name__}: {exc}); planning in this process")
            _POOLS[(side, workers)] = None
    return _POOLS[(side, workers)]


def drop_pool(side: str) -> None:
    """Stop and forget the workers for this arm (after one failed); the next plans run in this process."""
    for key in [k for k in _POOLS if k[0] == side]:
        if _POOLS[key] is not None:
            _POOLS[key].close()
        _POOLS[key] = None
