"""Execute end-effector, gripper and base commands on one Astribot arm and the chassis through the SDK.

This is the only robot-side code that moves the robot. A pose command is planned with arm_kinematics as a
straight end-effector line within the URDF joint limits, every waypoint is checked against the gripper
height limit, and the joint path is streamed with set_joints_position at 250 Hz on a course (Course: a min-jerk rise to the
speed limit, the limit kept, a min-jerk fall) whose peak speeds stay under the limits in activemoma_astribot.json "live". If the arm falls behind the command, control
rights are lost or the caller aborts, the arm is told to hold where it is. Gripper, head and pretask commands
use the SDK's blocking joint move (head commands for looking around too, within live head_range).
A base command (navigation) turns the chassis on the spot and then translates it,
streamed the same way under the "live" base limits, and holds the chassis where it is on the same failures. Falling behind means the arm or base ran into something (the base into a
table's foot), so it also locks all motion: every later command fails until the client is restarted.

Control rights: creating the SDK object takes them. This refuses unless the web UI is the current holder,
and checks again when the SDK asks for confirmation, so a colleague's SDK program is never pre-empted
taking the rights back in the web UI makes the SDK release them
and stop the robot, and the next command then fails. Before that, the planner's joint range is checked
against the running controller's limits.
"""

from __future__ import annotations

import builtins
import math
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from arm_kinematics import (CARRY_ABOVE_MIN_Z_M, START_DRIVE_REACH_M, TORSO_DRIVE_TOL_RAD, TORSO_LIMITS, ArmKinematics,
                            TorsoChain, arm_drive_problem, carry_move_problem, gripper_floor, head_target_problem, pose_error,
                            pose_to_mat, torso_endpoint, torso_target_problem)

HERE = Path(__file__).resolve().parent
CONTROL_RIGHTS = "/astribot/control_rights"
CONTROLLER_PARAMETERS = "/yaml_to_rosparam_loader/get_parameters"
PRETASK_PARTS = ("torso", "head", "arm_left", "arm_right", "effector_left", "effector_right")
RATE_HZ = 250.0
MIN_JERK_PEAK = 1.875  # peak / mean speed of the min-jerk profile
# Joint-space moves: waypoints this far apart in joint space; the wrist, the hand and every gripper point
# keep BODY_CLEARANCE_M from the torso's vertical axis (at the pretask pose they are 0.31-0.39 m from it). Within
# JOINT_REACH_TOL_RAD of the target the move ends at once; otherwise it ends after live settle_s where the arm settled,
# said with the error (a fault only past live max_tracking_rad).
JOINT_PATH_STEP_RAD, BODY_CLEARANCE_M, JOINT_REACH_TOL_RAD = 0.02, 0.20, 0.02
# Head moves for looking around (point_head): the head ends within HEAD_REACH_TOL_RAD of its target, waited
# for at most HEAD_SETTLE_S after the SDK's blocking move (the next camera frame takes its pose from the measured head).
# The head stops short of what the SDK is told: 0.040-0.043 rad after each of eight measured pretask moves,
# the arms 0.003-0.005, so the tilt is kept from the SDK's desired head position, never the measured one.
HEAD_REACH_TOL_RAD, HEAD_SETTLE_S = 0.06, 1.5
# ...and with the torso, to reach past a table edge the base cannot pass: the torso target passes
# arm_kinematics.torso_target_problem, it ends at once within TORSO_REACH_TOL_RAD of it (else as the arm above, a fault
# only past live torso_lean max_tracking_rad), and the SDK's own self-collision check of the move (as in its
# move_to_home) clears it keeping SELF_COLLISION_M.
TORSO_REACH_TOL_RAD, SELF_COLLISION_M = 0.04, 0.03
# self_clear (asked by the backend while it plans, nothing moves): the move's time the SDK's check is asked with
CLEAR_ASK_S = 5.0
# The posture move takes as long as its farthest joint needs at these speeds, at most the posture's duration_s, at least
# POSTURE_MIN_S (the torso's as with the lowered torso's 8 s, which was 0.23 rad/s at its fastest).
POSTURE_TORSO_SPEED_RPS, POSTURE_MIN_S = 0.25, 2.5


def control_rights_holders(node) -> list[str]:
    holders = []
    for name, namespace in node.get_node_names_and_namespaces():
        try:
            services = node.get_service_names_and_types_by_node(name, namespace)
        except Exception:  # node vanished during the scan
            continue
        if any(service == CONTROL_RIGHTS for service, _ in services):
            holders.append(f"{namespace.rstrip('/')}/{name}")
    return holders


def takeable(holders: list[str]) -> bool:
    """Control rights may be taken when the web UI is the only holder, or when no holder shows up: once, after
    the web UI took the rights back from us, `ros2 node info /web_astribot_2405` listed the control-rights service while
    a fresh rclpy node saw the service but no node serving it, even after 20 s. Another user's SDK program would run on
    this Orin, and check_robot_free.sh, run before taking over, rules that out."""
    return all(holder.startswith("/web_astribot") for holder in holders)


def robot_free(allowed: tuple[str, ...] = ()) -> tuple[bool, str]:
    """check_robot_free.sh's verdict and report. `allowed`: users (their /home/astribot directories) whose programs
    the person starting the client said do not use the robot;
    any other user's program still makes it busy."""
    free = subprocess.run([str(HERE / "check_robot_free.sh")], capture_output=True, text=True)
    report = free.stdout.strip()
    if free.returncode == 0:
        return True, report
    owners = set(re.findall(r"^busy: pid \d+ in (\S+),", report, re.M))
    return bool(owners) and owners <= set(allowed), report


def robot_moving(state, wait_s: float = 1.0, tol: float = 0.01) -> str:
    """The parts whose joints (rad) or chassis position (m) changed by more than tol over wait_s, or "": someone may be
    driving the robot from the web UI, a joystick or another computer, which leaves no process here."""
    parts = ("torso", "head", "arm_left", "arm_right", "chassis")
    before = {part: state.get(f"js_{part}") for part in parts}
    time.sleep(wait_s)
    moved = []
    for part in parts:
        after = state.get(f"js_{part}")
        if before[part] is not None and after is not None:
            diff = np.abs(np.asarray(after.position, dtype=np.float64) - np.asarray(before[part].position, dtype=np.float64))
            if part == "chassis" and len(diff) > 2:
                diff[2] = turn_between(after.position[2], before[part].position[2])
            change = float(diff.max())
            if change > tol:
                moved.append(f"{part} by {change:.3f}")
    return ", ".join(moved)


def controller_limits(node, part: str, dof: int, timeout_s: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Joint position limits of a part (e.g. astribot_arm_left) in the running controller, from its read-only parameter
    service."""
    from rcl_interfaces.srv import GetParameters

    client = node.create_client(GetParameters, CONTROLLER_PARAMETERS)
    try:
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise RuntimeError(f"{CONTROLLER_PARAMETERS} is not available; cannot check the controller's joint limits")
        future = client.call_async(GetParameters.Request(
            names=[f"{part}.joint_lower_position", f"{part}.joint_upper_position"]))
        deadline = time.time() + timeout_s
        while not future.done() and time.time() < deadline:  # completed by the RobotState executor thread
            time.sleep(0.05)
        values = [list(v.double_array_value if v.type == 8 else v.integer_array_value)
                  for v in (future.result().values if future.done() and future.result() is not None else [])]
        if len(values) != 2 or any(len(v) != dof for v in values):
            raise RuntimeError(f"the controller did not return the {part} joint limits")
        return np.asarray(values[0], dtype=np.float64), np.asarray(values[1], dtype=np.float64)
    finally:
        node.destroy_client(client)


def turn_between(a: float, b: float) -> float:
    """Size of the turn from yaw b to yaw a, whether or not the chassis state wraps yaw at +-pi."""
    return abs(math.remainder(a - b, math.tau))


def min_jerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)


class Course:
    """How far along a streamed move the command is at each moment: at(t) from 0 at its start to 1 at its end.

    need_s: how long the move takes at its speed limit all the way (the travel of each thing that has a limit over
    that limit; the largest). ramp_s: live min_move_s, the shortest time a move may take.

    A move short enough to keep under its limit on a min-jerk course of ramp_s takes that course.
    A longer one on the same course stretched would have a mean speed of 1 / MIN_JERK_PEAK,
    53% of its limit, however long it was (so the base's legs averaged 0.13 m/s under a limit of 0.25,
    and base and arm moves were half of a run's time). It rises to its limit as the shortest move that reaches
    the limit does (the first half of that move's course), keeps the limit, and comes to rest as that move does (the
    second half). Speed and acceleration stay continuous; the peak speed is the limit, as before; no move asks more
    acceleration than a move of ramp_s at the limit already did. What goes is the time spent below the limit: a move
    takes need_s + (1 - 1 / MIN_JERK_PEAK) * ramp_s instead of MIN_JERK_PEAK * need_s. The lag behind the command is
    the SDK filter's delay times the speed (config "source"), so its largest value stays where the limit puts it."""

    def __init__(self, need_s: float, ramp_s: float):
        self.need, self.ramp = max(float(need_s), 0.0), max(float(ramp_s), 0.0)
        self.cruise = max(0.0, self.need - self.ramp / MIN_JERK_PEAK)  # at the limit, between the rise and the fall
        self.duration = self.ramp + self.cruise

    def at(self, t: float) -> float:
        if t >= self.duration:
            return 1.0
        if self.cruise <= 0.0:
            return min_jerk(t / self.ramp)
        if self.ramp <= 0.0:
            return max(t, 0.0) / self.need
        share = self.ramp / MIN_JERK_PEAK / self.need  # of the way: the rise and the fall together
        if t <= self.ramp / 2:
            return share * min_jerk(t / self.ramp)
        if t <= self.ramp / 2 + self.cruise:
            return share / 2 + (t - self.ramp / 2) / self.need
        return 1.0 - share + share * min_jerk((t - self.cruise) / self.ramp)


# The SDK's filter moves on only as commands come: once a move's commands stop, the robot stays where the filter had
# it, behind the end of the move by what it lagged then (the first run on Course: a base reported moved
# 46-49 mm short of each leg and stayed there, lines ended on their 10 mm tolerance or 11-12 mm off it and failed,
# joint moves settled 0.06 rad off; with the stretched min-jerk course the lag had run out with the course's long
# tail, the base 1 mm short, lines 6 mm, and a base turn left 3.1-3.4 deg off, past its tolerance, failed one move in
# ten). So a move's last command is kept up (SdkArm._keep_up) until the robot no longer closes on the move's end, and
# only then is it within its tolerances or not. Still closing: over SETTLE_READINGS readings, SETTLE_STEP_S apart (the
# fewest that give a rate, and one more), some error closes fast enough to gain one of its tolerance within the time
# the move may take to settle (live settle_s, base_settle_s). A robot held up (a descent that met the object, a lift
# that stopped short, the base against a table's foot) stops closing at once and is not waited for.
SETTLE_READINGS, SETTLE_STEP_S = 3, 0.05


class Halted(RuntimeError):
    """The robot takes no more motion commands until a person acts on it: motion locked after the arm, the torso or the
    base fell behind a command (the client has to be restarted), the control rights taken back, an emergency stop or a
    fault. The client reports it as such ("halted" in its status), and the backend ends the run with this reason instead
    of handing the policy one failed call after another (in six of the runs so far the policy went on for up
    to ten calls after it, each refused the same way)."""

    halts = True  # read by astribot_client without importing this module (it needs the SDK)


class _Settling:
    """Whether the robot still closes on the end of a move whose last command is being kept up (SETTLE_READINGS)."""

    def __init__(self, tols: tuple[float, ...], allowed_s: float) -> None:
        self.tols, self.allowed = tuple(float(t) for t in tols), float(allowed_s)
        self.readings: list[tuple[float, tuple[float, ...]]] = []

    def closing(self, errors: tuple[float, ...]) -> bool:
        self.readings = (self.readings + [(time.perf_counter(), tuple(errors))])[-SETTLE_READINGS:]
        if len(self.readings) < SETTLE_READINGS or not all(math.isfinite(e) for e in errors):
            return True
        (t0, first), (t1, last) = self.readings[0], self.readings[-1]
        dt = max(t1 - t0, 1e-6)
        return any((a - e) / dt * self.allowed >= tol for a, e, tol in zip(first, last, self.tols))


class _MoveStats:
    """Where a streamed move's time went, for its result line (a pick or a place could spend half its time
    between the moves themselves): checks and planning before it, the settling after, the largest lag behind the
    commands, and the longest gap between two commands (250 Hz is 4 ms; the SDK warned that the calls came unevenly)."""

    def __init__(self, before_s: float) -> None:
        self.before_s, self.lag, self.torso_lag, self.gap = before_s, 0.0, 0.0, 0.0
        self.turn_lag = None
        self.last = self.settle_from = None

    def sent(self, lag: float | None, turn_lag: float | None = None) -> None:
        now = time.perf_counter()
        if self.last is not None:
            self.gap = max(self.gap, now - self.last)
        self.last = now
        if lag is not None:
            self.lag = max(self.lag, lag)
        if turn_lag is not None:
            self.turn_lag = max(self.turn_lag or 0.0, turn_lag)

    def torso(self, lag: float | None) -> None:
        if lag is not None:
            self.torso_lag = max(self.torso_lag, lag)

    def streamed(self) -> None:
        self.settle_from = time.perf_counter()

    def summary(self, unit: str) -> str:
        settled = 0.0 if self.settle_from is None else time.perf_counter() - self.settle_from
        lag = f"lag up to {self.lag:.3f} {unit}"
        if self.turn_lag is not None:
            lag += f", {self.turn_lag:.3f} rad"
        if self.torso_lag:
            lag += f", torso {self.torso_lag:.3f} rad"
        return (f"checked in {self.before_s:.2f} s, settled in {settled:.1f} s, {lag}, command gaps up to "
                f"{1000 * self.gap:.0f} ms")


class SdkArm:
    def __init__(self, side: str, cfg: dict, state, allow_others: tuple[str, ...] = (), take_control: bool = False) -> None:
        """state: the client's RobotState (latest joint and endpoint messages from ROS 2). take_control: with no holder
        of the control rights visible, take them without asking: the person at the robot confirmed beforehand that
        nobody else uses it."""
        self.side, self.state, self.live = side, state, cfg["live"]
        self.gripper_points = np.asarray(cfg["ee_frame"]["gripper_points_in_ee"], dtype=np.float64)
        self.gripper_min_z = float(cfg["gripper_min_z"])
        # a pose command may ask for a lower floor, down to this (arm_kinematics.gripper_floor)
        self.gripper_min_z_floor = float(cfg.get("gripper_min_z_floor", cfg["gripper_min_z"]))
        self.workspace = (np.asarray(cfg["workspace_min"], dtype=np.float64), np.asarray(cfg["workspace_max"], dtype=np.float64))
        self.kin = ArmKinematics(side)
        self.other = "right" if side == "left" else "left"
        self.other_kin = ArmKinematics(self.other)
        self.torso_chain = TorsoChain()
        self.abort = threading.Event()
        self.locked: str | None = None  # why motion is locked: the arm or base fell behind a command

        free, report = robot_free(allow_others)
        print(report)
        if not free:
            raise RuntimeError("another user's experiment is running (check_robot_free.sh); not taking control")
        holders = control_rights_holders(state.node)
        if not takeable(holders):
            raise RuntimeError(f"control rights are held by {holders}; only taking them over from the web UI")
        moving = robot_moving(state)
        if moving:
            raise RuntimeError(f"the robot is moving ({moving}); someone may be using it, not taking control")
        if not holders:
            # ROS discovery can miss the holder, so a colleague's program could be pre-empted: ask the
            # person at the robot. Without a terminal (EOF) the answer is no.
            print("No control-rights holder is visible (ROS discovery may have missed the web UI or someone's program).")
            if take_control:
                print("taking control: the person at the robot confirmed that nobody else is using it (--take-control)")
            else:
                try:
                    answer = input("Type yes if nobody else is using the robot: ")
                except EOFError:
                    answer = ""
                if answer.strip().lower() != "yes":
                    raise RuntimeError("no control-rights holder visible and taking control was not confirmed")
        lower, upper = controller_limits(state.node, f"astribot_arm_{side}", 7)
        if np.any(self.kin.lower < lower - 1e-9) or np.any(self.kin.upper > upper + 1e-9):
            raise RuntimeError(f"the planner's {side} arm range is not inside the controller's ({lower.tolist()} .. "
                               f"{upper.tolist()}); update CONTROLLER_LIMITS in arm_kinematics.py")
        lower, upper = controller_limits(state.node, "astribot_torso", 4)
        if np.any(np.asarray(TORSO_LIMITS[0]) < lower - 1e-9) or np.any(np.asarray(TORSO_LIMITS[1]) > upper + 1e-9):
            raise RuntimeError(f"the torso range for reaching is not inside the controller's ({lower.tolist()} .. "
                               f"{upper.tolist()}); update TORSO_LIMITS in arm_kinematics.py")

        from astribot_sdk.core.astribot_api.astribot_client import Astribot

        def takeover(*args) -> str:
            # The SDK asks on stdin before taking control from the current holder. Answer yes only if that is still
            # the web UI (or no holder shows up) and nobody else's experiment has started since the checks above, so an
            # SDK program started meanwhile is not pre-empted.
            return "yes" if takeable(control_rights_holders(state.node)) and robot_free(allow_others)[0] else "no"

        real_input = builtins.input
        builtins.input = takeover
        try:
            self.sdk = Astribot(freq=RATE_HZ, node_name="activemoma_live")
        finally:
            builtins.input = real_input
        if not self.sdk.get_control_rights_status():
            self.close()
            raise RuntimeError("the SDK did not get control rights (declined: the holder changed during start-up?)")
        self.arm_name = getattr(self.sdk, f"arm_{side}_name")
        self.gripper_name = getattr(self.sdk, f"effector_{side}_name")
        self.drive_arm = (self.live.get("pretask") or {}).get(f"arm_{side}")  # and the hand where these joints put it
        self.drive_torso = self._torso_joints()  # the base drives only with the torso as it is now (or after a posture move)
        source = holders[0] if holders else "the web UI (no holder visible)"
        print(f"live: holding control rights of the robot (taken from {source}); commanding {self.arm_name}")

    # ----- helpers --------------------------------------------------------------------------------
    def _joints(self) -> np.ndarray | None:
        msg = self.state.get(f"js_arm_{self.side}")
        return None if msg is None else np.asarray(msg.position, dtype=np.float64)

    def _torso_joints(self) -> np.ndarray | None:
        msg = self.state.get("js_torso")
        return None if msg is None or len(msg.position) != 4 else np.asarray(msg.position, dtype=np.float64)

    def _world_t_torso(self) -> np.ndarray:
        msg = self.state.get("ee_torso")
        if msg is None:
            raise RuntimeError("no torso endpoint state")
        p, o = msg.pose.position, msg.pose.orientation
        return pose_to_mat([p.x, p.y, p.z, o.x, o.y, o.z, o.w])

    @staticmethod
    def _keep_up(command, seconds: float) -> None:
        """A move's last command sent on at RATE_HZ for `seconds` (command(): send it once, with the move's own check
        that the robot follows): the SDK's filter moves on only as commands come (SETTLE_READINGS)."""
        start, tick = time.perf_counter(), 0
        while True:
            command()
            tick += 1
            if tick / RATE_HZ >= seconds:
                return
            time.sleep(max(0.0, start + tick / RATE_HZ - time.perf_counter()))

    def _hold(self, torso: bool = False) -> None:
        """Command the measured joint positions so the arm (with `torso`, also the torso) stops where it is."""
        q, t = self._joints(), self._torso_joints() if torso else None
        if q is not None and self.sdk.get_control_rights_status():
            if t is None:
                self.sdk.set_joints_position([self.arm_name], [q.tolist()], control_way="filter", use_wbc=False, add_default_torso=True)
            else:
                self.sdk.set_joints_position([self.sdk.torso_name, self.arm_name], [t.tolist(), q.tolist()], control_way="filter",
                                             use_wbc=False, add_default_torso=False)

    def _check(self) -> None:
        if self.locked:
            raise Halted(f"motion is locked since {self.locked}; check the robot, then restart the client")
        if not self.sdk.get_control_rights_status():
            raise Halted("lost the control rights (taken back in the web UI?); the SDK has stopped the robot")
        if self._robot_stopped():
            raise Halted("the robot is stopped (e-stop or a fault) and ignores commands; check it, then restart "
                               "the client, which restarts it when taking control")
        if self.abort.is_set():
            raise RuntimeError("aborted (Ctrl+C, or the backend connection dropped)")

    def _torso_target(self, torso) -> np.ndarray:
        """A torso target for move_joints, refused unless it passes arm_kinematics.torso_target_problem."""
        problem = torso_target_problem(torso, self.live["pretask"]["torso"], self.live["torso_lean"])
        if problem:
            raise ValueError(problem)
        return np.asarray(torso, dtype=np.float64)

    def _self_collision_clear(self, goals: dict[str, np.ndarray], duration: float) -> bool:
        """Whether the SDK's self-collision check clears a joint move, as its move_to_home asks before moving: its
        check_to_joint_position returns True when the whole move keeps safe_distance, False when it does not (in the
        compiled check and in move_to_home, which takes False for "will collide"). Like
        move_to_home it is given the whole body (on the robot, with the torso and one arm only it raised KeyError
        astribot_arm_right): `goals` by part name, every other part at its desired position. Anything but True counts
        as not clear; an SDK without the check refuses."""
        core = getattr(getattr(self.sdk, "astribot_interface", None), "_AstribotInterface__astribot_class", None)
        if core is None or not hasattr(core, "check_to_joint_position"):
            raise ValueError("the SDK's self-collision check is not available: not moving the torso")
        names = [getattr(self.sdk, f"{part}_name") for part in ("torso", "arm_left", "effector_left", "arm_right",
                                                                "effector_right", "head")]  # move_to_home's order
        try:
            desired = self.sdk.get_desired_joints_position(names)
            commands = [np.asarray(goals[name], dtype=np.float64).tolist() if name in goals else list(desired[k])
                        for k, name in enumerate(names)]
            result = core.check_to_joint_position({"name_list": names, "command_list": commands,
                                                   "duration": float(duration), "safe_distance": SELF_COLLISION_M})
        except Exception as exc:
            raise ValueError(f"the SDK's self-collision check failed ({type(exc).__name__}: {exc}): not moving the torso") from None
        return result is True

    def self_clear(self, poses: list[dict]) -> str:
        """Asked, nothing moves: whether the SDK's self-collision check (the one move_joints asks before a move with the
        torso) clears a joint move from where the robot is to each of `poses` ({"joints": 7, "torso": 4 or None}; every
        other part where it is). Raises ValueError("NOTCLEAR i,j,...") naming those it does not clear.
        For the backend's planner: the SDK's body model is the only one that tells which arm poses it
        will let the arm into and out of. Five runs that day: a grasp or a release planned with the upper arm in
        against the body; the straight lines down and up are not put to this check, so the arm got there, and every
        move with the torso to or from there was then refused. Asked directly, those poses were not cleared at any distance, and the
        106 targets reached over two days all were."""
        bad = []
        for i, pose in enumerate(poses):
            goals = {self.arm_name: np.asarray(pose["joints"], dtype=np.float64)}
            if pose.get("torso") is not None:
                goals[self.sdk.torso_name] = np.asarray(pose["torso"], dtype=np.float64)
            if not self._self_collision_clear(goals, CLEAR_ASK_S):
                bad.append(i)
        if bad:
            raise ValueError("NOTCLEAR " + ",".join(str(i) for i in bad))
        return f"the SDK's self-collision check clears all {len(poses)} joint target(s) (it keeps {SELF_COLLISION_M} m)"

    def _robot_stopped(self) -> bool:
        """The SDK's own check before each move: on a stopped robot its moves return without moving and without an
        error, so a gripper or posture command would report done."""
        core = getattr(getattr(self.sdk, "astribot_interface", None), "_AstribotInterface__astribot_class", None)
        try:
            return bool(core is not None and core.is_stopped())
        except Exception:
            return False

    def _arm_out_for_driving(self) -> str | None:
        """Why the arm is too far out of its working pose for the base to drive (ARM_DRIVE_TOL_M), or None; also when
        that cannot be told (refused before moving, not a failure during it)."""
        q = self._joints()
        if q is None:
            return f"no {self.side} arm joint state from the robot: not driving"
        if self.drive_arm is None:
            return "no live pretask arm pose in the config to tell whether the arm is out: not driving"
        try:
            world_t_torso = self._world_t_torso()
        except RuntimeError as exc:  # no torso endpoint state
            return f"{exc}: not driving"
        return arm_drive_problem(self.kin.fk(q, world_t_torso)[:3, 3],
                                 self.kin.fk(np.asarray(self.drive_arm, dtype=np.float64), world_t_torso)[:3, 3], self.side)

    @property
    def start_posture(self) -> dict | None:
        """The posture the client found the robot in, which a trial ends in. The base may drive with the arm there, with
        its hand within START_DRIVE_REACH_M of the torso's axis, until a posture move sends it elsewhere."""
        return getattr(self, "_start_posture", None)

    @start_posture.setter
    def start_posture(self, posture: dict | None) -> None:
        self._start_posture = posture
        q = (posture or {}).get(f"arm_{self.side}")
        if q is not None:
            world_t_torso = self._world_t_torso()
            hand = self.kin.fk(np.asarray(q, dtype=np.float64), world_t_torso)[:3, 3]
            if np.linalg.norm(hand[:2] - world_t_torso[:2, 3]) <= START_DRIVE_REACH_M:
                self.drive_arm = list(q)

    def _chassis(self) -> np.ndarray | None:
        msg = self.state.get("js_chassis")
        return None if msg is None else np.asarray(msg.position, dtype=np.float64)

    def _hold_base(self) -> None:
        """Command the measured chassis position so the base stops where it is; the yaw next to the last command's, so a
        wrapped reading does not ask for a full turn."""
        p = self._chassis()
        if p is not None and self.sdk.get_control_rights_status():
            last = float(self.sdk.get_desired_joints_position([self.sdk.chassis_name])[0][2])
            held = [float(p[0]), float(p[1]), last + math.remainder(float(p[2]) - last, math.tau)]
            self.sdk.set_joints_position([self.sdk.chassis_name], [held])

    # ----- commands -------------------------------------------------------------------------------
    def _lowest(self, q, world_t_torso) -> float:
        """The lowest of the arm's joint frames from the shoulder on and the gripper's points, at joints q."""
        return self.kin.lowest(q, world_t_torso, self.gripper_points)

    def move_pose(self, pose, min_z=None) -> str:
        """Move the end effector to pose [x, y, z, qx, qy, qz, qw] (world frame) along a straight line, the arm and the
        gripper above gripper_min_z, or above the command's `min_z` (arm_kinematics.gripper_floor)."""
        self._check()
        began = time.perf_counter()
        if self._joints() is None:
            raise RuntimeError("no arm joint state from the robot: cannot check that the arm follows")
        world_t_torso = self._world_t_torso()
        q_start = np.asarray(self.sdk.get_desired_joints_position([self.arm_name])[0], dtype=np.float64)
        floor = gripper_floor(self.gripper_min_z, self.gripper_min_z_floor, min_z, self._lowest(q_start, world_t_torso))
        target = pose_to_mat(pose)
        joints, poses = self.kin.plan_line(q_start, world_t_torso, target)
        for k, waypoint in enumerate(poses):
            for mat in self.kin.frames(joints[k], world_t_torso)[1:]:  # joint frames from the shoulder on
                if mat[2, 3] < floor:
                    raise ValueError(f"an arm joint would pass below z = {floor:.3f} m on the way")
            lowest = (waypoint[:3, 3] + self.gripper_points @ waypoint[:3, :3].T)[:, 2].min()
            if lowest < floor:
                raise ValueError(f"the gripper would pass below z = {floor:.3f} m on the way (lowest {lowest:.3f} m)")
        path = np.vstack([q_start, joints])
        dist, angle = pose_error(self.kin.fk(q_start, world_t_torso), target)
        # The waypoints are spread evenly over the move, so the largest step between two sets the peak joint speed, not
        # the total travel (one 0.15 rad step on a 30 cm line ran a joint at 0.75 rad/s, limit 0.3).
        joint_travel = (len(path) - 1) * float(np.abs(np.diff(path, axis=0)).max())
        course = Course(max(dist / self.live["max_speed_mps"], angle / self.live["max_rot_speed_rps"],
                            joint_travel / self.live["max_joint_speed_rps"]), self.live["min_move_s"])
        duration = course.duration
        if duration > self.live["max_move_s"]:
            raise ValueError(f"the move would take {duration:.0f} s at the speed limits, more than {self.live['max_move_s']} s; use a closer target")

        knots = np.linspace(0.0, 1.0, len(path))
        stats = _MoveStats(time.perf_counter() - began)

        def command(s: float) -> None:  # the arm sent to where the line is at s of its way, and checked to follow
            q_cmd = np.array([np.interp(s, knots, path[:, j]) for j in range(path.shape[1])])
            self._check()
            self.sdk.set_joints_position([self.arm_name], [q_cmd.tolist()], control_way="filter", use_wbc=False, add_default_torso=True)
            q_now = self._joints()
            stats.sent(None if q_now is None else float(np.abs(q_now - q_cmd).max()))
            if q_now is not None and np.abs(q_now - q_cmd).max() > self.live["max_tracking_rad"]:
                j = int(np.abs(q_now - q_cmd).argmax())
                self.locked = f"arm joint {j + 1} fell {abs(q_now[j] - q_cmd[j]):.2f} rad behind the command at {100 * s:.0f}% of a move"
                raise Halted(f"{self.locked}; motion is locked until the client is restarted")

        start, tick = time.perf_counter(), 0
        while True:
            t = time.perf_counter() - start
            try:
                command(course.at(t))
            except Exception:
                self._hold()
                raise
            if t >= duration:
                break
            tick += 1
            time.sleep(max(0.0, start + tick / RATE_HZ - time.perf_counter()))

        deadline = time.time() + self.live["settle_s"]
        stats.streamed()
        tols = (self.live["reach_tol_m"], self.live["reach_tol_rad"])
        settling = _Settling(tols, self.live["settle_s"])
        try:
            while True:
                q_now = self._joints()
                reached = self.kin.fk(q_now, self._world_t_torso()) if q_now is not None else None
                pos_err, rot_err = pose_error(reached, target) if reached is not None else (np.inf, np.inf)
                if not settling.closing((pos_err, rot_err)) or time.time() > deadline:
                    if pos_err <= tols[0] and rot_err <= tols[1]:
                        return (f"reached in {duration:.1f} s (error {pos_err * 1000:.0f} mm, {np.degrees(rot_err):.1f} deg; "
                                f"{stats.summary('rad')})")
                    raise RuntimeError(f"stopped {pos_err * 100:.1f} cm, {np.degrees(rot_err):.1f} deg from the target")
                self._keep_up(lambda: command(1.0), SETTLE_STEP_S)
        except BaseException:  # stop pushing towards a target it does not reach, e.g. pressing on the object
            self._hold()
            raise

    def move_joints(self, target, torso=None) -> str:
        """Move the arm to joint positions along a straight line in joint space (from the pretask pose, the
        grasps straight down on a cube need the arm reconfigured by 1.3-1.85 rad, which no straight end-effector line
        reaches without passing a joint limit). Every waypoint is checked as in move_pose (arm joints and gripper above
        gripper_min_z), keeps the wrist, hand and gripper BODY_CLEARANCE_M from the torso's vertical axis and the end
        effector inside the workspace box. Streamed on a min-jerk profile under max_joint_speed_rps, with move_pose's
        lag check, lock and holds.

        With `torso` (4 joint positions) the torso moves along the same line: the S1's shoulders sit above the base's
        centre, so leaning the upper body forward is how the arm reaches past a table edge the base cannot pass. The
        target must pass _torso_target; every waypoint is checked with the torso pose there (the URDF's torso chain,
        which must match the reported torso endpoint), the other arm too; the SDK's self-collision check must clear the
        move; torso joints stay under live torso_lean max_speed_rps and at most its max_tracking_rad behind."""
        self._check()
        began = time.perf_counter()
        if self._joints() is None:
            raise RuntimeError("no arm joint state from the robot: cannot check that the arm follows")
        q_goal = np.asarray(target, dtype=np.float64)
        if q_goal.shape != (7,) or not np.all(np.isfinite(q_goal)):
            raise ValueError("joints must be 7 finite numbers")
        if np.any(q_goal < self.kin.lower) or np.any(q_goal > self.kin.upper):
            raise ValueError("the target joints are outside the planner's joint range")
        t_goal = None if torso is None else self._torso_target(torso)
        world_t_torso = self._world_t_torso()
        q_start = np.asarray(self.sdk.get_desired_joints_position([self.arm_name])[0], dtype=np.float64)
        t_start = q_other = None
        if t_goal is not None:
            t_now, other = self._torso_joints(), self.state.get(f"js_arm_{self.other}")
            if t_now is None or other is None or len(other.position) != 7:
                raise RuntimeError(f"no torso or {self.other} arm joint state from the robot: not moving the torso")
            dist, angle = pose_error(self.torso_chain.endpoint(t_now), world_t_torso)
            if dist > 0.01 or angle > np.radians(1.0):
                raise RuntimeError(f"the torso model is {dist * 100:.1f} cm, {np.degrees(angle):.1f} deg from the torso endpoint "
                                   "the robot reports: not moving the torso")
            t_start = np.asarray(self.sdk.get_desired_joints_position([self.sdk.torso_name])[0], dtype=np.float64)
            q_other = np.asarray(other.position, dtype=np.float64)
        travel = float(np.abs(q_goal - q_start).max())
        torso_travel = 0.0 if t_goal is None else float(np.abs(t_goal - t_start).max())
        steps = max(1, int(np.ceil(max(travel, torso_travel) / JOINT_PATH_STEP_RAD)))
        lo, hi = self.workspace
        # no lower than gripper_min_z, or than the arm already is (the way back from a grasp on a low object)
        floor = gripper_floor(self.gripper_min_z, self.gripper_min_z_floor, None, self._lowest(q_start, world_t_torso))
        for k, s in enumerate(np.linspace(0.0, 1.0, steps + 1)[1:], start=1):
            wt = world_t_torso if t_goal is None else self.torso_chain.endpoint(t_start + s * (t_goal - t_start))
            frames = self.kin.frames(q_start + s * (q_goal - q_start), wt)
            ee = frames[-1]
            gripper = ee[:3, 3] + self.gripper_points @ ee[:3, :3].T
            where = f"{round(100 * k / steps)}% of the joint path"
            if min(mat[2, 3] for mat in frames[1:]) < floor or gripper[:, 2].min() < floor:
                raise ValueError(f"the arm would pass below z = {floor:.3f} m at {where}")
            near = [mat[:2, 3] for mat in frames[-4:]] + list(gripper[:, :2])
            if min(float(np.hypot(*(p - wt[:2, 3]))) for p in near) < BODY_CLEARANCE_M:
                raise ValueError(f"the hand would pass within {BODY_CLEARANCE_M} m of the torso at {where}")
            if np.any(ee[:3, 3] < lo) or np.any(ee[:3, 3] > hi):
                raise ValueError(f"the hand would leave the workspace {lo.tolist()} .. {hi.tolist()} at {where}")
            if t_goal is not None:
                frames = self.other_kin.frames(q_other, wt)
                ee = frames[-1]
                if min(min(mat[2, 3] for mat in frames[1:]),
                       (ee[:3, 3] + self.gripper_points @ ee[:3, :3].T)[:, 2].min()) < self.gripper_min_z:
                    raise ValueError(f"the {self.other} arm would pass below z = {self.gripper_min_z} m at {where}")
        course = Course(max(travel / self.live["max_joint_speed_rps"],
                            0.0 if t_goal is None else torso_travel / self.live["torso_lean"]["max_speed_rps"]),
                        self.live["min_move_s"])
        duration = course.duration
        if duration > self.live["max_move_s"]:
            raise ValueError(f"the move would take {duration:.0f} s at the speed limits, more than {self.live['max_move_s']} s")
        if t_goal is not None and not self._self_collision_clear({self.sdk.torso_name: t_goal, self.arm_name: q_goal}, duration):
            raise ValueError(f"the SDK's self-collision check does not clear the move (it keeps {SELF_COLLISION_M} m)")
        stats = _MoveStats(time.perf_counter() - began)

        def command(s: float) -> None:  # arm (and torso) sent to where the move is at s of its way, checked to follow
            q_cmd = q_start + s * (q_goal - q_start)
            self._check()
            if t_goal is None:
                self.sdk.set_joints_position([self.arm_name], [q_cmd.tolist()], control_way="filter", use_wbc=False, add_default_torso=True)
            else:
                t_cmd = t_start + s * (t_goal - t_start)
                self.sdk.set_joints_position([self.sdk.torso_name, self.arm_name], [t_cmd.tolist(), q_cmd.tolist()],
                                             control_way="filter", use_wbc=False, add_default_torso=False)
                t_now = self._torso_joints()
                stats.torso(None if t_now is None else float(np.abs(t_now - t_cmd).max()))
                if t_now is not None and np.abs(t_now - t_cmd).max() > self.live["torso_lean"]["max_tracking_rad"]:
                    j = int(np.abs(t_now - t_cmd).argmax())
                    self.locked = f"torso joint {j + 1} fell {abs(t_now[j] - t_cmd[j]):.2f} rad behind the command at {100 * s:.0f}% of a move"
                    raise Halted(f"{self.locked}; motion is locked until the client is restarted")
            q_now = self._joints()
            stats.sent(None if q_now is None else float(np.abs(q_now - q_cmd).max()))
            if q_now is not None and np.abs(q_now - q_cmd).max() > self.live["max_tracking_rad"]:
                j = int(np.abs(q_now - q_cmd).argmax())
                self.locked = f"arm joint {j + 1} fell {abs(q_now[j] - q_cmd[j]):.2f} rad behind the command at {100 * s:.0f}% of a move"
                raise Halted(f"{self.locked}; motion is locked until the client is restarted")

        start, tick = time.perf_counter(), 0
        while True:
            t = time.perf_counter() - start
            try:
                command(course.at(t))
            except BaseException:
                self._hold(torso=t_goal is not None)
                raise
            if t >= duration:
                break
            tick += 1
            time.sleep(max(0.0, start + tick / RATE_HZ - time.perf_counter()))
        deadline = time.time() + self.live["settle_s"]
        stats.streamed()
        settling = _Settling((JOINT_REACH_TOL_RAD, TORSO_REACH_TOL_RAD), self.live["settle_s"])
        try:
            while True:
                q_now, t_now = self._joints(), self._torso_joints()
                err = np.inf if q_now is None else float(np.abs(q_now - q_goal).max())
                torso_err = 0.0 if t_goal is None else np.inf if t_now is None else float(np.abs(t_now - t_goal).max())
                if not settling.closing((err, torso_err)) or time.time() > deadline:
                    if err <= JOINT_REACH_TOL_RAD and torso_err <= TORSO_REACH_TOL_RAD:
                        torso_note = "" if t_goal is None else f", torso {torso_err:.3f} rad"
                        return f"joints reached in {duration:.1f} s (largest error {err:.3f} rad{torso_note}; {stats.summary('rad')})"
                    torso_note = "" if t_goal is None else f", the torso {torso_err:.3f} rad"
                    # Settled off the target: a fault only past what the tracking check allows in motion; within it,
                    # where the arm stopped is measured and said (with what it means at the hand, by the arm model), and
                    # the backend, which knows what the next step needs, goes by that. (the waist bent
                    # 0.6 rad, holding the block, the arm settled 0.031 rad off and the place was refused at 0.02;
                    # JOINT_REACH_TOL_RAD and TORSO_REACH_TOL_RAD say "reached", they do not refuse.)
                    torso_lim = self.live["torso_lean"]["max_tracking_rad"]
                    if err > self.live["max_tracking_rad"] or (t_goal is not None and torso_err > torso_lim):
                        raise RuntimeError(f"stopped {err:.3f} rad from the target joints{torso_note}")
                    aim = self.kin.fk(q_goal, world_t_torso if t_goal is None else self.torso_chain.endpoint(t_goal))
                    hand = float(np.linalg.norm(self.kin.fk(q_now, self._world_t_torso())[:3, 3] - aim[:3, 3]))
                    return (f"joints settled {err:.3f} rad from the target{torso_note} (the hand {100 * hand:.1f} cm off by "
                            f"the arm model) in {duration:.1f} s; {stats.summary('rad')}")
                self._keep_up(lambda: command(1.0), SETTLE_STEP_S)
        except BaseException:
            self._hold(torso=t_goal is not None)
            raise

    def _carry_problem(self, move) -> str | None:
        """Why the base cannot move with the arm out as it is (arm_kinematics.carry_move_problem, and the arm's lowest
        point at least CARRY_ABOVE_MIN_Z_M above gripper_min_z), or None."""
        problem = carry_move_problem(move)
        if problem:
            return problem
        q = self._joints()
        if q is None:
            return f"no {self.side} arm joint state from the robot: not driving"
        try:
            low = self._lowest(np.asarray(q, dtype=np.float64), self._world_t_torso())
        except RuntimeError as exc:  # no torso endpoint state
            return f"{exc}: not driving"
        need = self.gripper_min_z + CARRY_ABOVE_MIN_Z_M
        if low < need:
            return (f"the arm is out with its lowest point at z = {low:.3f} m; a base move with the arm out needs it at "
                    f"{need:.3f} m or higher")
        return None

    def move_base(self, move, carry: bool = False) -> str:
        """Drive the base by move = [dx, dy, dyaw] in its own frame (x forward, y left, yaw counter-clockwise; metres,
        radians): turn on the spot first, then translate by (dx, dy) as seen before the turn.

        The chassis position is streamed with set_joints_position at 250 Hz as in the SDK's joystick examples
        (202/203), whose position increments are taken in the chassis frame, so after the turn the same displacement
        is (dx, dy) rotated by -dyaw. Each segment follows a Course under the "live" base speed limits. If the
        chassis falls behind, control rights are lost or the caller aborts, the base is told to hold where it is. Only
        the chassis is commanded; torso, head and arms keep their desired positions. Refused with the torso away from
        drive_torso (TORSO_DRIVE_TOL_RAD) or the arm out of its working pose (ARM_DRIVE_TOL_M), unless asked as a carry
        move that _carry_problem passes.
        """
        self._check()
        dx, dy, dyaw = (float(v) for v in move)
        torso, drive = self._torso_joints(), getattr(self, "drive_torso", None)
        if torso is None or drive is None:
            raise ValueError("no torso joint state from the robot (or none recorded for driving): not driving")
        if np.abs(torso - drive).max() > TORSO_DRIVE_TOL_RAD:  # e.g. a reach left the upper body leaning
            raise ValueError(f"the torso is {np.abs(torso - drive).max():.2f} rad from where it was for driving "
                             f"{np.round(drive, 3).tolist()}; straighten it before driving")
        problem = self._arm_out_for_driving()
        if problem and carry:  # a short move with the arm out and up (holding something over the table)
            problem = self._carry_problem((dx, dy, dyaw))
        if problem:
            raise ValueError(problem)
        if math.hypot(dx, dy) > self.live["max_base_step_m"] or abs(dyaw) > self.live["max_base_turn_rad"]:
            raise ValueError(f"base move {[round(dx, 3), round(dy, 3), round(dyaw, 3)]} exceeds {self.live['max_base_step_m']} m "
                             f"or {self.live['max_base_turn_rad']} rad")
        if self._chassis() is None:
            raise RuntimeError("no chassis state from the robot: cannot check that the base follows")
        chassis = self.sdk.chassis_name
        stats = _MoveStats(0.0)
        start = np.asarray(self.sdk.get_desired_joints_position([chassis])[0], dtype=np.float64)
        c, s = math.cos(dyaw), math.sin(dyaw)
        segments = [np.array([0.0, 0.0, dyaw]), np.array([c * dx + s * dy, -s * dx + c * dy, 0.0])]
        total = 0.0

        def command(cmd: np.ndarray, along: float) -> None:  # the chassis sent to cmd, and checked to follow
            self._check()
            self.sdk.set_joints_position([chassis], [cmd.tolist()])
            now = self._chassis()
            if now is not None:
                lag_m, lag_rad = math.hypot(now[0] - cmd[0], now[1] - cmd[1]), turn_between(now[2], cmd[2])
                stats.sent(lag_m, lag_rad)
                if lag_m > self.live["base_tracking_m"] or lag_rad > self.live["base_tracking_rad"]:
                    self.locked = (f"the base fell {lag_m:.2f} m, {lag_rad:.2f} rad behind the command at "
                                   f"{100 * along:.0f}% of a move")
                    raise Halted(f"{self.locked}; motion is locked until the client is restarted")

        for seg in segments:
            dist, turn = math.hypot(seg[0], seg[1]), abs(seg[2])
            if dist < 1e-4 and turn < 1e-4:
                continue
            course = Course(max(dist / self.live["base_speed_mps"], turn / self.live["base_rot_speed_rps"]),
                            self.live["min_move_s"])
            duration = course.duration
            t0, tick = time.perf_counter(), 0
            while True:
                t = time.perf_counter() - t0
                along = course.at(t)
                try:
                    command(start + along * seg, along)
                except BaseException:  # also Ctrl+C: hold the base before leaving
                    self._hold_base()
                    raise
                if t >= duration:
                    break
                tick += 1
                time.sleep(max(0.0, t0 + tick / RATE_HZ - time.perf_counter()))
            start = start + seg
            total += duration
        deadline = time.time() + self.live["base_settle_s"]
        stats.streamed()
        tols = (self.live["base_reach_tol_m"], self.live["base_reach_tol_rad"])
        settling = _Settling(tols, self.live["base_settle_s"])
        try:
            while True:
                now = self._chassis()
                pos_err, rot_err = (np.inf, np.inf) if now is None else (math.hypot(now[0] - start[0], now[1] - start[1]),
                                                                         turn_between(now[2], start[2]))
                if not settling.closing((pos_err, rot_err)) or time.time() > deadline:
                    if pos_err <= tols[0] and rot_err <= tols[1]:
                        return (f"base moved by {[round(dx, 3), round(dy, 3), round(dyaw, 3)]} in {total:.1f} s "
                                f"(error {pos_err * 1000:.0f} mm, {np.degrees(rot_err):.1f} deg; {stats.summary('m')})")
                    raise RuntimeError(f"the base stopped {pos_err * 100:.1f} cm, {np.degrees(rot_err):.1f} deg from the target")
                self._keep_up(lambda: command(start, 1.0), SETTLE_STEP_S)
        except BaseException:  # stop pushing towards a target it does not reach, e.g. against a table's foot
            self._hold_base()
            raise

    def set_head(self, joints) -> str:
        """Point the head (camera) with a blocking joint move, e.g. down at the table."""
        self._check()
        self.sdk.move_joints_position([self.sdk.head_name], [[float(v) for v in joints]], duration=float(self.live["head_s"]),
                                      use_wbc=False, add_default_torso=False)
        self._check()  # the SDK returns without an error when the robot stopped or control went during the move
        return f"head joints {[round(float(v), 3) for v in joints]}"

    def point_head(self, pan, tilt=None) -> str:
        """Turn the head to this pan (left positive) for a look around (the "head" command: find and search
        look left and right when the object is not in view), the tilt kept where the SDK has it (its desired head
        position: the measured one sits about 0.04 rad short, and sending that back would move the tilt each time), or
        to `tilt` (down positive) when given.
        Only the head moves, in one blocking SDK joint move, within live head_range (arm_kinematics.head_target_problem),
        at most head_max_speed_rps at the peak and taking at least head_min_s; then the head must be within
        HEAD_REACH_TOL_RAD of the target within HEAD_SETTLE_S. The head turns above the arms and the torso, clear of both
        whatever their pose."""
        self._check()
        msg = self.state.get("js_head")
        if msg is None or len(msg.position) != 2:
            raise RuntimeError("no head joint state from the robot: cannot check that the head follows")
        desired = np.asarray(self.sdk.get_desired_joints_position([self.sdk.head_name])[0], dtype=np.float64)
        if desired.shape != (2,) or not np.all(np.isfinite(desired)):
            raise RuntimeError("no desired head position from the SDK: not turning the head")
        tilt = float(desired[1]) if tilt is None else float(tilt)
        problem = head_target_problem(pan, self.live.get("head_range"), tilt=tilt)
        if problem:
            raise ValueError(problem)
        target = np.array([float(pan), tilt])
        travel = float(np.abs(target - desired).max())
        duration = max(float(self.live["head_min_s"]), MIN_JERK_PEAK * travel / float(self.live["head_max_speed_rps"]))
        self.sdk.move_joints_position([self.sdk.head_name], [target.tolist()], duration=duration, use_wbc=False,
                                      add_default_torso=False)
        self._check()  # the SDK returns without an error when the robot stopped or control went during the move
        deadline = settle_from = time.time()
        deadline += HEAD_SETTLE_S
        while True:
            msg = self.state.get("js_head")
            err = np.inf if msg is None else float(np.abs(np.asarray(msg.position, dtype=np.float64) - target).max())
            if err <= HEAD_REACH_TOL_RAD:
                return (f"head at {np.round(target, 3).tolist()} in {duration:.1f} s (error {err:.3f} rad, settled in "
                        f"{time.time() - settle_from:.1f} s)")
            if time.time() > deadline:
                raise RuntimeError(f"the head stopped {err:.3f} rad from {np.round(target, 3).tolist()}")
            self._check()
            time.sleep(0.05)

    def _posture_seconds(self, pretask: dict) -> float:
        """How long a posture move takes: what its farthest joint needs (POSTURE_TORSO_SPEED_RPS, the live speed limits),
        POSTURE_MIN_S at least, the posture's duration_s at most or when a joint state is missing."""
        speeds = {"torso": POSTURE_TORSO_SPEED_RPS, "head": float(self.live["head_max_speed_rps"]),
                  "arm_left": float(self.live["max_joint_speed_rps"]), "arm_right": float(self.live["max_joint_speed_rps"])}
        longest = float(pretask["duration_s"])
        needed = 0.0
        for part, speed in speeds.items():
            msg = self.state.get(f"js_{part}")
            if msg is None or part not in pretask:
                return longest
            needed = max(needed, MIN_JERK_PEAK * float(np.abs(np.asarray(msg.position) - pretask[part]).max()) / speed)
        return min(longest, max(POSTURE_MIN_S, needed))

    def set_pretask(self, pretask: dict, grippers: bool = True) -> str:
        """Move torso, head, both arms and (with grippers) the grippers to a fixed start posture in one blocking SDK
        joint move. The backend's posture command leaves the grippers as they are, so a held object stays held
       .

        The same six-part move_joints_position call as other S1 adapters. The target posture is
        checked first (arm joints inside the planner's range, every arm joint and gripper point above
        gripper_min_z, using torso_endpoint for the new torso pose); the joint-space path itself is not checked
        against the table, so start with the arms clear of it. Afterwards every torso, head and arm joint must be
        within pretask["tol"] rad of its target.
        """
        self._check()
        world_t_torso = torso_endpoint(pretask["torso"])
        for side in ("left", "right"):
            kin = self.kin if side == self.side else ArmKinematics(side)
            q = np.asarray(pretask[f"arm_{side}"], dtype=np.float64)
            if np.any(q < kin.lower) or np.any(q > kin.upper):
                raise ValueError(f"pretask arm_{side} is outside the planner's joint range")
            lowest = kin.lowest(q, world_t_torso, self.gripper_points)
            if lowest < self.gripper_min_z:
                raise ValueError(f"the pretask would put the {side} arm at z = {lowest:.3f} m, below {self.gripper_min_z} m")
        parts = PRETASK_PARTS if grippers else PRETASK_PARTS[:4]
        self.sdk.move_joints_position([getattr(self.sdk, f"{part}_name") for part in parts],
                                      [[float(v) for v in pretask[part]] for part in parts],
                                      duration=self._posture_seconds(pretask))
        self._check()  # the SDK returns without an error when the robot stopped or control went during the move
        time.sleep(0.5)  # fresh joint states after the blocking move
        errors = {}
        for part in PRETASK_PARTS[:4]:
            msg = self.state.get(f"js_{part}")
            errors[part] = np.inf if msg is None else float(np.abs(np.asarray(msg.position) - pretask[part]).max())
        summary = ", ".join(f"{part} {error:.3f}" for part, error in errors.items())
        if max(errors.values()) > float(pretask["tol"]):
            raise RuntimeError(f"the pretask posture was not reached (max joint error, rad: {summary})")
        self.drive_torso = self._torso_joints()
        self.drive_arm = list(pretask[f"arm_{self.side}"])  # as raised for a platform, or as the robot started
        return f"pretask posture reached (max joint error, rad: {summary})"

    def set_gripper(self, fraction_open: float) -> str:
        """0.0 closed, 1.0 open (the control API's convention); the SDK uses 0 open .. 100 closed."""
        self._check()
        command = 100.0 * (1.0 - float(np.clip(fraction_open, 0.0, 1.0)))
        self.sdk.set_effector_max_force([self.gripper_name], [float(self.live["gripper_force_n"])])  # the SDK resets it per grasp
        self.sdk.move_joints_position([self.gripper_name], [[command]], duration=float(self.live["gripper_s"]),
                                      use_wbc=False, add_default_torso=False)
        self._check()  # the SDK returns without an error when the robot stopped or control went during the move
        msg = self.state.get(f"js_gripper_{self.side}")
        return f"gripper at {command:.0f}/100 closed" + ("" if msg is None else f" (joint {msg.position[0]:.3f})")

    def close(self) -> None:
        """Release the control rights; the SDK stops the robot when it gives them up."""
        try:
            self.sdk.astribot_interface.shutdown()
        except Exception as exc:  # exiting anyway
            print(f"releasing control rights: {type(exc).__name__}: {exc}")
