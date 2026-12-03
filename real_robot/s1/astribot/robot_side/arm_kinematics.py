"""Astribot S1 arm kinematics from the vendor URDF: FK from the torso endpoint, bounded IK, straight-line paths.

The SDK's get_inverse_kinematics takes one incremental step per call and reports success regardless, so it
cannot tell whether a target is reachable. This module solves IK within the joint limits and plans a joint
path whose end effector follows a straight line, so a command is rejected before the arm moves when no
continuous path exists. The limits are the intersection of the SDK's per-arm model (astribot_arm_<side>.urdf)
and the running controller's, shrunk by limit_margin. The whole-body URDF, which gives the chain geometry,
has narrower limits for most joints (j6 +-0.6 instead of +-0.76) but allows j1/j3 beyond the controller's
1.517 rad.

Frames: world_T_torso is the torso endpoint pose (/astribot_torso/endpoint_current_states, link
astribot_torso_end_effector); the end effector is the SDK endpoint, link_7 moved by effector_to_tool_pose.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

URDF = Path("/home/astribot/Documents/astribot_sdk_aarch64/astribot_config/robot_config/astribot_s1/model/astribot_whole_body.urdf")
EFFECTOR_TO_TOOL = (0.0, -0.15, 0.0)  # astribot_arm_<side>.yaml effector_to_tool_pose (translation only)
TORSO_WELD = (0.0, 0.0, 0.097)  # astribot_torso.yaml weld_to_base_pose: the URDF root astribot_torso_base in the world
ROT_WEIGHT = 0.1  # meters per radian in the IK residual
# ik: damped least-squares steps first, the bounded solver only when they do not converge (the bounded solver
# alone used up to 200 evaluations per waypoint, 0.7 s per straight line on the 5090 and up to 19 s on the Orin, where
# the robot side checks every line before moving). Converged: far inside every tolerance a caller uses (2 mm, 0.5 deg).
IK_DLS_STEPS, IK_DLS_DAMPING, IK_DONE_M, IK_DONE_RAD = 30, 1e-3, 1e-5, 1e-4
# Arm joint position limits of the running controller ([lower], [upper], rad), read from
# /yaml_to_rosparam_loader/get_parameters (astribot_arm_<side>.joint_lower_position / joint_upper_position);
# sdk_arm.py reads them again before moving and refuses if the planner's range is not inside them.
CONTROLLER_LIMITS = {
    "left": ([-3.087, -1.517, -3.08, 0.0, -2.37, -0.78, -1.55], [1.517, 0.55, 1.517, 2.55, 2.37, 0.78, 1.55]),
    "right": ([-1.517, -1.517, -1.517, 0.0, -2.37, -0.78, -1.55], [3.087, 0.55, 3.08, 2.55, 2.37, 0.78, 1.55]),
}
# Torso joint position limits ([lower], [upper], rad): the running controller's (read from the same service,
# astribot_torso.joint_lower_position / joint_upper_position: [0, -2.35, 0, -1.58] .. [1.5, 0, 2.4, 1.58]) intersected
# with the SDK's torso model (astribot_torso.urdf: [-0.04, -2.3, -0.4, -1.2] .. [1.3, 0.06, 2.3, 1.2]). Joints 1-3 pitch
# (hip-knee-waist; the upper body is upright when they sum to 0, as in every SDK example), joint 4 turns the upper body.
TORSO_LIMITS = ([0.0, -2.3, 0.0, -1.2], [1.3, 0.0, 2.3, 1.2])
TORSO_LIMIT_MARGIN_RAD, TORSO_UPRIGHT_RAD = 0.05, 0.05
# The upper body bends forward at joint 3 (the waist), the legs (joints 1, 2) as they are.
LEAN_JOINT = 2
# The base drives only with every torso joint within TORSO_DRIVE_TOL_RAD of where it was after start-up or the last posture
# move, and the hand within ARM_DRIVE_TOL_M of where the arm was then (since then the arm stays out over the
# table after a pick until the 5090 side takes it back, and a base move with it out would sweep the hand and what it holds
# across the table). As the client found it counts only with the hand within START_DRIVE_REACH_M of the torso's axis.
TORSO_DRIVE_TOL_RAD, ARM_DRIVE_TOL_M, START_DRIVE_REACH_M = 0.08, 0.12, 0.55


def leaned(torso, lean: float) -> np.ndarray:
    """The torso joints with the upper body bent `lean` rad further forward at the waist."""
    t = np.array(torso, dtype=np.float64)
    t[LEAN_JOINT] += lean
    return t


def legs_bent(torso, bend: float) -> np.ndarray:
    """The torso joints with the legs bent `bend` further and the upper body as it was: lower by the thigh and the shin
    (0.39 m, 0.38 m), the hip over the ankle: joint 1 by +bend, joint 2 by -2 bend, joint 3 by +bend."""
    return np.asarray(torso, dtype=np.float64) + np.array([bend, -2.0 * bend, bend, 0.0])


def torso_target_problem(torso, pretask, bounds: dict) -> str | None:
    """Why a torso target for a reach (sdk_arm.move_joints; the client's dry run too) is refused, or None. It must keep
    TORSO_LIMIT_MARGIN_RAD inside TORSO_LIMITS. From the working torso (the live pretask's) only the legs may bend (joint 1
    by up to bounds["max_legs_rad"], joint 2 by twice that the other way, as arm_kinematics.legs_bent) and the upper body
    lean, from upright to max_pitch_rad forward (joints 1-3 summed); joint 2 against joint 1 and joint 4 within
    bounds["fixed_tol_rad"] (the live "torso_lean" bounds)."""
    t, pre = np.asarray(torso, dtype=np.float64), np.asarray(pretask, dtype=np.float64)
    if t.shape != (4,) or not np.all(np.isfinite(t)):
        return "torso must be 4 finite numbers"
    lower = np.asarray(TORSO_LIMITS[0]) + TORSO_LIMIT_MARGIN_RAD
    upper = np.asarray(TORSO_LIMITS[1]) - TORSO_LIMIT_MARGIN_RAD
    shown = np.round(t, 3).tolist()
    if np.any(t < lower) or np.any(t > upper):
        return (f"torso {shown} is outside the controller's and the SDK model's limits less {TORSO_LIMIT_MARGIN_RAD} rad "
                f"({np.round(lower, 3).tolist()} .. {np.round(upper, 3).tolist()})")
    legs = float(t[0] - pre[0])
    off = float(np.abs((t - legs_bent(pre, legs))[[1, 3]]).max())
    if off > bounds["fixed_tol_rad"]:
        return f"torso {shown} moves joints 2 or 4 by {off:.2f} rad more than the legs bending or the upper body leaning do"
    if not -bounds["fixed_tol_rad"] <= legs <= bounds["max_legs_rad"]:
        return (f"torso {shown} bends the legs {legs:+.2f} rad from the working torso; allowed "
                f"-{bounds['fixed_tol_rad']} .. +{bounds['max_legs_rad']}")
    pitch = float(t[:3].sum())
    if not -TORSO_UPRIGHT_RAD <= pitch <= bounds["max_pitch_rad"]:
        return (f"torso {shown} would lean the upper body {np.degrees(pitch):.0f} deg; allowed: upright to "
                f"{np.degrees(bounds['max_pitch_rad']):.0f} deg forward")
    return None


def arm_drive_problem(hand, drive_hand, side: str = "left") -> str | None:
    """Why the base may not drive with the hand here, the arm having been sent to `drive_hand` for driving, or None
    (ARM_DRIVE_TOL_M; sdk_arm.move_base, the small simulated world too)."""
    off = float(np.linalg.norm(np.asarray(hand) - np.asarray(drive_hand)))
    if off <= ARM_DRIVE_TOL_M:
        return None
    return (f"the {side} hand is {off:.2f} m from where the working posture puts it (at most {ARM_DRIVE_TOL_M} m for "
            "driving); bring the arm back before driving")


def head_target_problem(pan, head_range: dict | None, tilt=None) -> str | None:
    """Why a head target is refused, or None (the "head" command: astribot_client's dry run checks the pan,
    sdk_arm.point_head the pan with the tilt it keeps). Both must lie within the live "head_range", which keeps well
    inside the vendor's head limits (S1 V1.1 body parameter guide: pan -1.6..1.6, tilt -1.0..1.0 rad; the SDK's model:
    pan +-1.57, tilt +-1.22)."""
    if head_range is None:
        return "no live head_range in the config: head commands are off"
    values = [pan] if tilt is None else [pan, tilt]
    try:
        h = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        h = None
    if h is None or h.shape != (len(values),) or not np.all(np.isfinite(h)):
        return "the head's pan (and tilt) must be finite numbers"
    lower = np.asarray(head_range["lower"], dtype=np.float64)[:len(values)]
    upper = np.asarray(head_range["upper"], dtype=np.float64)[:len(values)]
    if np.any(h < lower) or np.any(h > upper):
        what = "pan" if tilt is None else "[pan, tilt]"
        return f"head {what} {np.round(h, 3).tolist()} is outside {lower.tolist()} .. {upper.tolist()} rad"
    return None


# Carrying: a base move asked as a carry move may go with the arm out of its working pose, within CARRY_MAX_STEP_M and
# CARRY_MAX_TURN_RAD, with the arm's and the gripper's lowest point at least CARRY_ABOVE_MIN_Z_M above gripper_min_z
# (about 9 cm above a 0.72 m table, over what stands on it).
CARRY_MAX_STEP_M, CARRY_MAX_TURN_RAD, CARRY_ABOVE_MIN_Z_M = 0.5, 0.35, 0.06


def carry_move_problem(move) -> str | None:
    """Why a base move is too long to go with the arm out, or None."""
    dx, dy, dyaw = (float(v) for v in move)
    if float(np.hypot(dx, dy)) > CARRY_MAX_STEP_M or abs(dyaw) > CARRY_MAX_TURN_RAD:
        return (f"a base move with the arm out goes at most {CARRY_MAX_STEP_M} m and {CARRY_MAX_TURN_RAD} rad; "
                f"{[round(dx, 3), round(dy, 3), round(dyaw, 3)]} is more")
    return None


def gripper_floor(default: float, hard_floor: float, asked=None, now_lowest: float | None = None) -> float:
    """The lowest the arm and the gripper may go in one move: gripper_min_z, or the move's own min_z (the backend's: the surface under the object
    it picks, plus a margin) but never below gripper_min_z_floor; and a move going no lower than the arm already is (the
    lift after such a grasp, the way home from there) is never refused for it."""
    floor = float(default) if asked is None else max(float(asked), float(hard_floor))
    if now_lowest is not None:
        floor = max(min(floor, float(now_lowest) - 0.002), float(hard_floor))
    return floor


def floor_problem(asked) -> str | None:
    """Why a command's min_z is refused, or None (absent is fine)."""
    if asked is None:
        return None
    try:
        value = float(asked)
    except (TypeError, ValueError):
        return "min_z must be a number"
    return None if np.isfinite(value) else "min_z must be a finite number"


def transform(xyz, rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    mat[:3, 3] = xyz
    return mat


def pose_to_mat(pose) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] -> 4x4."""
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    mat[:3, 3] = pose[:3]
    return mat


def mat_to_pose(mat: np.ndarray) -> list[float]:
    return [*mat[:3, 3].tolist(), *Rotation.from_matrix(mat[:3, :3]).as_quat().tolist()]


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Position (m) and rotation (rad) difference between two 4x4 poses."""
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def log_so3(mat: np.ndarray) -> np.ndarray:
    theta = np.arccos(np.clip((np.trace(mat) - 1.0) / 2.0, -1.0, 1.0))
    vee = np.array([mat[2, 1] - mat[1, 2], mat[0, 2] - mat[2, 0], mat[1, 0] - mat[0, 1]])
    if theta < 1e-6:
        return 0.5 * vee
    if theta > np.pi - 1e-3:
        return Rotation.from_matrix(mat).as_rotvec()
    return theta / (2.0 * np.sin(theta)) * vee


def left_jacobian_inv(phi: np.ndarray) -> np.ndarray:
    theta, k = np.linalg.norm(phi), skew(phi)
    if theta < 1e-6:
        return np.eye(3) - 0.5 * k
    return np.eye(3) - 0.5 * k + (1.0 / theta ** 2 - (1.0 + np.cos(theta)) / (2.0 * theta * np.sin(theta))) * (k @ k)


class TorsoChain:
    """The torso's joint chain from the URDF, read once, for the torso endpoint at every waypoint of a move that also
    moves the torso."""

    def __init__(self, urdf: Path = URDF) -> None:
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], "astribot_torso_end_effector"
        while link in by_child:
            chain.append(by_child[link])
            link = by_child[link].find("parent").get("link")
        self.steps: list[tuple[np.ndarray, bool]] = []
        for joint in reversed(chain):
            origin = joint.find("origin")
            revolute = joint.get("type") == "revolute"
            if revolute and [float(v) for v in joint.find("axis").get("xyz").split()] != [0.0, 0.0, 1.0]:
                raise ValueError(f"{joint.get('name')}: only z joint axes are handled")
            self.steps.append((transform([float(v) for v in origin.get("xyz").split()],
                                         [float(v) for v in origin.get("rpy").split()]), revolute))

    def endpoint(self, q_torso) -> np.ndarray:
        mat, q = transform(TORSO_WELD), iter(q_torso)
        for fixed, revolute in self.steps:
            mat = mat @ fixed
            if revolute:
                mat = mat @ transform((0.0, 0.0, 0.0), (0.0, 0.0, float(next(q))))
        return mat


def torso_endpoint(q_torso, urdf: Path = URDF) -> np.ndarray:
    """World pose of the torso endpoint (link astribot_torso_end_effector) for the four torso joints.

    Matches /astribot_torso/endpoint_current_states to 0.4 mm, so a planned posture such
    as the live pretask can be checked before the torso moves.
    """
    return TorsoChain(urdf).endpoint(q_torso)


class ArmKinematics:
    def __init__(self, side: str, urdf: Path = URDF, limit_margin: float = 0.03, limits_urdf: Path | None = None,
                 controller_limits: dict | None = CONTROLLER_LIMITS) -> None:
        """urdf: whole-body model for the chain; limits_urdf: per-arm model for the limits (default: the
        astribot_arm_<side>.urdf next to urdf, else urdf itself); controller_limits: None to skip them."""
        root = ET.parse(urdf).getroot()
        limits_urdf = limits_urdf or urdf.with_name(f"astribot_arm_{side}.urdf")
        limit_root = ET.parse(limits_urdf).getroot() if limits_urdf.exists() else root
        limit_by_name = {j.get("name"): j.find("limit") for j in limit_root.findall("joint")}
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], f"astribot_arm_{side}_tool_link"
        while link != "astribot_torso_end_effector":
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        chain.reverse()
        # Each step: fixed origin transform, then (for revolute joints) a rotation about local z.
        self.steps: list[tuple[np.ndarray, bool]] = []
        lower, upper, self.names = [], [], []
        for joint in chain:
            origin = joint.find("origin")
            fixed = transform([float(v) for v in origin.get("xyz").split()], [float(v) for v in origin.get("rpy").split()])
            revolute = joint.get("type") == "revolute"
            if revolute:
                if [float(v) for v in joint.find("axis").get("xyz").split()] != [0.0, 0.0, 1.0]:
                    raise ValueError(f"{joint.get('name')}: only z joint axes are handled")
                limit = limit_by_name[joint.get("name")]
                lower.append(float(limit.get("lower")))
                upper.append(float(limit.get("upper")))
                self.names.append(joint.get("name"))
            self.steps.append((fixed, revolute))
        self.steps.append((transform(EFFECTOR_TO_TOOL), False))
        self.lower, self.upper = np.array(lower), np.array(upper)
        if controller_limits is not None:
            self.lower = np.maximum(self.lower, controller_limits[side][0])
            self.upper = np.minimum(self.upper, controller_limits[side][1])
        self.lower, self.upper = self.lower + limit_margin, self.upper - limit_margin
        if len(self.names) != 7 or np.any(self.lower >= self.upper):
            raise ValueError("expected seven arm joints with a non-empty range inside the limits")

    def frames(self, q, world_t_torso: np.ndarray) -> list[np.ndarray]:
        """World poses of every joint frame along the chain, ending with the end effector."""
        mats, mat, i = [], world_t_torso.copy(), 0
        for fixed, revolute in self.steps:
            mat = mat @ fixed
            if revolute:
                c, s = np.cos(q[i]), np.sin(q[i])
                rot = np.eye(4)
                rot[:2, :2] = [[c, -s], [s, c]]
                mat = mat @ rot
                i += 1
            mats.append(mat)
        return mats

    def fk(self, q, world_t_torso: np.ndarray) -> np.ndarray:
        return self.frames(q, world_t_torso)[-1]

    def lowest(self, q, world_t_torso: np.ndarray, points: np.ndarray) -> float:
        """The lowest of the arm's joint frames from the shoulder on and these points in the end-effector frame (the
        gripper's, with what it holds)."""
        frames = self.frames(q, world_t_torso)
        ee = frames[-1]
        return min(min(float(m[2, 3]) for m in frames[1:]), float((ee[:3, 3] + points @ ee[:3, :3].T)[:, 2].min()))

    def ik(self, target: np.ndarray, world_t_torso: np.ndarray, seed, bounded: bool = True,
           tol: tuple[float, float] | None = None) -> tuple[np.ndarray, float, float]:
        """Joint solution within limits closest (locally) to seed; returns q and the remaining errors. bounded=False:
        only the damped least-squares steps (for the reach map's many unreachable targets). `tol` (m, rad): how close
        the caller needs it; damped least squares that end within that need no bounded solver after them (in one run
        a 24 cm line with the torso bent went to the bounded solver at 24 of its 25 waypoints, a joint held
        at its limit keeping the steps from IK_DONE_M; 1.7 s on the 5090, 33 s on the Orin, and the backend gave up)."""
        r_target_t = target[:3, :3].T
        revolute = [i for i, (_, is_revolute) in enumerate(self.steps) if is_revolute]

        def residual(q):
            mat = self.fk(q, world_t_torso)
            return np.concatenate([mat[:3, 3] - target[:3, 3], ROT_WEIGHT * log_so3(r_target_t @ mat[:3, :3])])

        def jacobian(q):
            mats = self.frames(q, world_t_torso)
            end = mats[-1]
            phi = log_so3(r_target_t @ end[:3, :3])
            rot = ROT_WEIGHT * left_jacobian_inv(phi) @ r_target_t
            jac = np.zeros((6, len(revolute)))
            for col, i in enumerate(revolute):
                axis, origin = mats[i][:3, 2], mats[i][:3, 3]
                jac[:3, col] = np.cross(axis, end[:3, 3] - origin)
                jac[3:, col] = rot @ axis
            return jac

        q = np.clip(np.asarray(seed, dtype=np.float64), self.lower, self.upper)
        for _ in range(IK_DLS_STEPS):  # damped least squares from the seed, within the limits
            r = residual(q)
            if np.linalg.norm(r[:3]) < IK_DONE_M and np.linalg.norm(r[3:]) < ROT_WEIGHT * IK_DONE_RAD:
                break
            jac = jacobian(q)
            q = np.clip(q - jac.T @ np.linalg.solve(jac @ jac.T + IK_DLS_DAMPING ** 2 * np.eye(6), r), self.lower, self.upper)
        else:  # not converged (e.g. a joint held at its limit): the bounded solver from there, unless close enough
            r = residual(q)
            close = tol is not None and np.linalg.norm(r[:3]) <= tol[0] and np.linalg.norm(r[3:]) <= ROT_WEIGHT * tol[1]
            if bounded and not close:
                q = least_squares(residual, q, jac=jacobian, bounds=(self.lower, self.upper), xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200).x
        pos_err, rot_err = pose_error(self.fk(q, world_t_torso), target)
        return q, pos_err, rot_err

    def plan_line(self, q_start, world_t_torso: np.ndarray, target: np.ndarray, step_m: float = 0.01,
                  step_rad: float = np.radians(3.0), max_joint_step: float = 0.15,
                  pos_tol: float = 0.002, rot_tol: float = np.radians(0.5)) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Joint waypoints that move the end effector in a straight line (slerp for rotation) to target.

        Solves each waypoint from the previous one, so the path stays on one IK branch; raises ValueError
        when a waypoint has no solution within the joint limits or the joints would jump. The tolerances
        apply to the target; waypoints on the way may deviate up to twice as much.
        """
        start = self.fk(q_start, world_t_torso)
        dist, angle = pose_error(start, target)
        n = max(1, int(np.ceil(max(dist / step_m, angle / step_rad))))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([start[:3, :3], target[:3, :3]])))
        q, joints, poses = np.asarray(q_start, dtype=np.float64), [], []
        for k in range(1, n + 1):
            s = k / n
            pose = np.eye(4)
            pose[:3, :3] = slerp(s).as_matrix()
            pose[:3, 3] = (1 - s) * start[:3, 3] + s * target[:3, 3]
            scale = 1.0 if k == n else 2.0
            q_next, pos_err, rot_err = self.ik(pose, world_t_torso, q, tol=(scale * pos_tol, scale * rot_tol))
            if pos_err > scale * pos_tol or rot_err > scale * rot_tol:
                at_limit = [i + 1 for i in range(len(q_next)) if min(q_next[i] - self.lower[i], self.upper[i] - q_next[i]) < 1e-3]
                raise ValueError(f"not reachable within the joint limits at {round(100 * s)}% of the path "
                                 f"(residual {pos_err * 100:.1f} cm, {np.degrees(rot_err):.1f} deg; joints at a limit: {at_limit})")
            jump = np.abs(q_next - q).max()
            if jump > max_joint_step:
                raise ValueError(f"joint {int(np.abs(q_next - q).argmax()) + 1} would jump {jump:.2f} rad at {round(100 * s)}% of the path")
            q = q_next
            joints.append(q)
            poses.append(pose)
        return joints, poses
