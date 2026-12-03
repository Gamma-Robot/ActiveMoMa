#!/usr/bin/env python3
"""Robot side of ActiveMoMa on the Orin: stream observations to the backend and handle its commands.

By default this is a dry run: commands are validated and logged, never sent to the robot. With --live
they are executed through the Astribot SDK (sdk_arm.py: straight-line moves within the joint limits, at
the speed limits in activemoma_astribot.json "live"); this takes the control rights from the web UI and keeps the posture
the robot has, unless --start-posture pretask first moves torso, head, both arms and grippers to the "live" pretask
posture (or only the head, without one), or --start-posture look only raises the head to look ahead (a run
starts away from the table and has to see it).

Commands: "pose" and "gripper" for the arm; "base" (move [dx, dy, dyaw] in the chassis frame,
turn first, sdk_arm.move_base) and "posture" (name "pretask": the "live" pretask posture); "joints" (7
arm joint positions, reached along a straight line in joint space, sdk_arm.move_joints), optionally with "torso" (4 torso
joint positions reached along the same line, to lean the upper body over a table); "head" (a pan within
live head_range, the tilt kept, sdk_arm.point_head: find and search look left and right, approach turns the head towards
a remembered object out of view). The observations carry the head joints too. They can
also carry frames of a wrist camera ("wrist_camera"; activemoma_astribot.json wrist_camera, off for now, or --wrist-camera),
each in an observation of its own: place can look with it at where it let go, which the hand hides from the head camera.

Usage (Orin): source env.sh && python astribot_client.py --backend 192.0.2.30:9000
       live:  source env.sh && source sdk_env.sh && python astribot_client.py --live --start-posture look
"""

import argparse
import asyncio
import json
import signal
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import msgpack
import numpy as np
import rclpy
from astribot_camera.msg import CameraImage
from astribot_msgs.msg import RobotCartesianState, RobotJointState
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data

from arm_kinematics import carry_move_problem, floor_problem, gripper_floor, head_target_problem, torso_target_problem
from sensor_msgs.msg import CompressedImage

from probe_observation import PARENT_ENDPOINT, pose_to_mat

CLEAR_MOST = 64  # joint targets in one "clear" command (the backend asks about a plan's candidates at once)

HERE = Path(__file__).resolve().parent
CALIB = Path("/etc/config/sensor_calib.json")
REPLY_TIMEOUT_S = 2.0  # the backend answers each observation at once


async def within(awaitable, seconds: float):
    """The awaitable's result if it comes within `seconds`, else asyncio.TimeoutError, as asyncio.wait_for; and a
    cancellation of the caller always ends the caller. Up to Python 3.11 wait_for returns the result and drops a
    cancellation that reaches the caller in the turn of the loop in which the awaitable completes: a Ctrl+C at the moment
    a reply arrived was lost, and the client ran on, a move with it (the Orin runs Python 3.10)."""
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)  # leaves on a cancellation, whatever the task has done
        if not done and task.cancel():
            await asyncio.wait({task})  # it no longer runs when this returns, as wait_for sees to
            if task.cancelled():
                raise asyncio.TimeoutError()
        return task.result()
    except asyncio.CancelledError:
        if not task.cancel() and not task.cancelled():
            task.exception()  # looked at, so that the loop does not report it as never retrieved
        raise
COMPONENTS = ["arm_left", "arm_right", "gripper_left", "gripper_right"]
ENDPOINTS = ["head", "torso", "arm_left", "arm_right"]
WRIST = "wrist_"  # key prefix of the wrist camera's messages in RobotState
WRIST_PERIOD_S = 2.0  # seconds between wrist camera frames, besides the one after each command


def camera_topics(camera: str, prefix: str = "") -> list:
    """(type, topic, key) of a camera's colour, depth and depth-meta topics; the three carry the same stamp."""
    base = f"/astribot_camera/{camera}"
    return [(CompressedImage, f"{base}/color_compress/compressed", prefix + "color"),
            (CompressedImage, f"{base}/depth_compress", prefix + "depth"),
            (CameraImage, f"{base}/depth_image", prefix + "depth_meta")]


class RobotState:
    """Latest ROS 2 messages, filled by a background executor thread."""

    def __init__(self, camera: str, wrist: str | None = None) -> None:
        self.latest, self.lock = {}, threading.Lock()
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("activemoma_client")

        def keep(key):
            def callback(msg):
                with self.lock:
                    self.latest[key] = msg
            return callback

        subscriptions = camera_topics(camera) + (camera_topics(wrist, WRIST) if wrist else [])
        subscriptions += [(RobotJointState, f"/astribot_{c}/joint_space_states", "js_" + c)
                          for c in COMPONENTS + ["torso", "head", "chassis"]]
        subscriptions += [(RobotCartesianState, f"/astribot_{e}/endpoint_current_states", "ee_" + e) for e in ENDPOINTS]
        for msg_type, topic, key in subscriptions:
            self.node.create_subscription(msg_type, topic, keep(key), qos_profile_sensor_data)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self) -> None:
        try:
            self.executor.spin()
        except ExternalShutdownException:  # the SDK shuts rclpy down when it releases the control rights
            pass

    def get(self, key: str):
        with self.lock:
            return self.latest.get(key)

    def close(self) -> None:
        """Stop spinning before exit; killing the spin thread at interpreter exit aborts the process."""
        self.executor.shutdown()
        self.thread.join(timeout=2.0)
        self.node.destroy_node()
        rclpy.try_shutdown()


def build_state(robot: RobotState) -> dict:
    state = {}
    for component in COMPONENTS:
        msg = robot.get("js_" + component)
        if msg is not None:
            state[component] = list(msg.position)
    msg = robot.get("js_torso")  # the backend's arm model needs where the torso is
    if msg is not None:
        state["torso"] = list(msg.position)
    msg = robot.get("js_head")  # where the head points, for looking around
    if msg is not None:
        state["head"] = list(msg.position)
    msg = robot.get("js_chassis")  # how far the base really went, also when a move stopped short
    if msg is not None:
        state["chassis"] = list(msg.position)
    for arm in ("left", "right"):
        msg = robot.get(f"ee_arm_{arm}")
        if msg is not None:
            p, o = msg.pose.position, msg.pose.orientation
            state[f"ee_{arm}"] = [p.x, p.y, p.z, o.x, o.y, o.z, o.w]
    return state


def stamp_of(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def build_camera(robot: RobotState, camera: str, endpoint: str, parent_t_camera, k_color, last_stamp, after=None,
                 prefix: str = ""):
    """The newest frame, if it is new and (with after) taken at or after that time; None otherwise. prefix: the keys
    of the camera's messages in robot (WRIST for the wrist camera).

    Depth must come from the same frame as colour (the three camera topics carry the same stamp, 23 Hz, as measured
    on the robot; the wrist camera's depth within 0.2 ms of its colour) and the pose of the link carrying the
    camera must be current, so a stalled stream cannot pair a new image with old depth or an old camera pose.
    Stamps are system time, about 65 ms before the frame arrives here (the wrist camera's about 50 ms)."""
    color, depth, meta, parent = (robot.get(k) for k in (prefix + "color", prefix + "depth", prefix + "depth_meta",
                                                         "ee_" + endpoint))
    if color is None or depth is None or meta is None or parent is None or depth.format != "raw":
        return None
    stamp = stamp_of(color.header)
    if stamp == last_stamp or (after is not None and stamp < after):
        return None
    if abs(stamp_of(depth.header) - stamp) > 0.01 or abs(stamp_of(meta.image.header) - stamp) > 0.01:
        return None
    if abs(time.time() - stamp_of(parent.header)) > 0.5:
        return None
    depth_mm = np.frombuffer(depth.data, np.uint16).reshape(meta.image.height, meta.image.width)
    ok, png = cv2.imencode(".png", depth_mm)
    if not ok:
        return None
    world_t_parent = pose_to_mat(parent.pose)
    world_t_camera = world_t_parent @ parent_t_camera
    # world_T_parent too: with world_T_camera, what a later fit of the wrist camera's mounting needs
    return {"name": camera, "stamp": stamp, "jpeg": bytes(color.data), "depth_png": png.tobytes(),
            "K_color": k_color.tolist(), "world_T_camera": world_t_camera.tolist(),
            "world_T_parent": world_t_parent.tolist()}


def camera_model(calib: dict, camera: str) -> tuple[str, np.ndarray, np.ndarray]:
    """(endpoint carrying the camera, parent_T_camera, colour K) from sensor_calib.json's entry for `camera`."""
    entry = calib[camera]
    return (PARENT_ENDPOINT[entry["extrinsics"]["parent_frame"]],
            np.asarray(entry["extrinsics"]["matrix"], dtype=np.float64).reshape(4, 4),
            np.asarray(entry["intrinsics"]["color"]["matrix"], dtype=np.float64).reshape(3, 3))


def quat_to_mat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def validate(cmd: dict, robot: RobotState, cfg: dict, max_step: float) -> str | None:
    """Return why a command is rejected, or None if it passes the robot-side checks."""
    arm, kind = cmd.get("arm"), cmd.get("kind")
    if arm not in ("left", "right"):
        return f"unknown arm {arm!r}"
    gripper = cmd.get("gripper")
    if gripper is not None and not 0.0 <= float(gripper) <= 1.0:
        return f"gripper {gripper} outside 0..1"
    if kind == "gripper":
        return None
    if kind == "base":
        move = np.asarray(cmd.get("move"), dtype=np.float64)
        if move.shape != (3,) or not np.all(np.isfinite(move)):
            return "move must be 3 finite numbers [dx, dy, dyaw]"
        live = cfg["live"]
        if float(np.hypot(move[0], move[1])) > live["max_base_step_m"] or abs(move[2]) > live["max_base_turn_rad"]:
            return f"base move {np.round(move, 3).tolist()} exceeds {live['max_base_step_m']} m or {live['max_base_turn_rad']} rad"
        if cmd.get("carry") not in (None, True, False):
            return "carry must be true or false"
        return carry_move_problem(move) if cmd.get("carry") else None
    if kind == "posture":
        if cmd.get("name") not in ("pretask", "start") or not cfg["live"].get("pretask"):
            return f"unknown posture {cmd.get('name')!r} (\"pretask\" or \"start\")"
        arms = cmd.get("arms")
        if arms is not None:  # both arms' working joints, raised for a platform; set_pretask checks them further
            for side in ("arm_left", "arm_right"):
                q = np.asarray(arms.get(side) if isinstance(arms, dict) else None, dtype=np.float64)
                if q.shape != (7,) or not np.all(np.isfinite(q)):
                    return f"posture arms: {side} must be 7 finite numbers"
        return None
    if kind == "head":  # the same bounds as sdk_arm.point_head (which also checks the tilt it keeps)
        return head_target_problem(cmd.get("pan"), cfg["live"].get("head_range"), tilt=cmd.get("tilt"))
    if kind == "joints":  # checked along the whole path by sdk_arm.move_joints
        joints = np.asarray(cmd.get("joints"), dtype=np.float64)
        if joints.shape != (7,) or not np.all(np.isfinite(joints)):
            return "joints must be 7 finite numbers"
        if cmd.get("torso") is not None:  # the same bounds as sdk_arm.move_joints, so a dry run refuses what live would
            return torso_target_problem(cmd["torso"], cfg["live"]["pretask"]["torso"], cfg["live"]["torso_lean"])
        return None
    if kind == "clear":  # asks sdk_arm.self_clear about joint targets; nothing moves
        poses = cmd.get("poses")
        if not isinstance(poses, list) or not 1 <= len(poses) <= CLEAR_MOST:
            return f"poses must be a list of 1 to {CLEAR_MOST} joint targets"
        for pose in poses:
            joints = np.asarray(pose.get("joints") if isinstance(pose, dict) else None, dtype=np.float64)
            if joints.shape != (7,) or not np.all(np.isfinite(joints)):
                return "each of the poses needs 7 finite joints"
            if pose.get("torso") is not None:
                torso = np.asarray(pose["torso"], dtype=np.float64)
                if torso.shape != (4,) or not np.all(np.isfinite(torso)):
                    return "a pose's torso must be 4 finite numbers"
        return None
    if kind != "pose":
        return f"unknown command kind {kind!r}"
    pose = np.asarray(cmd.get("pose"), dtype=np.float64)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        return "pose must be 7 finite numbers [x, y, z, qx, qy, qz, qw]"
    if abs(np.linalg.norm(pose[3:]) - 1.0) > 0.05:
        return "quaternion is not normalised"
    lo, hi = np.asarray(cfg["workspace_min"]), np.asarray(cfg["workspace_max"])
    if np.any(pose[:3] < lo) or np.any(pose[:3] > hi):
        return f"position {np.round(pose[:3], 3).tolist()} outside workspace {lo.tolist()} .. {hi.tolist()}"
    problem = floor_problem(cmd.get("min_z"))
    if problem:
        return problem
    points = np.asarray(cfg["ee_frame"]["gripper_points_in_ee"], dtype=np.float64)
    lowest = (pose[:3] + points @ quat_to_mat(*(pose[3:] / np.linalg.norm(pose[3:]))).T)[:, 2].min()
    current = robot.get(f"ee_arm_{arm}")
    now_lowest = None
    if current is not None:
        o, p = current.pose.orientation, current.pose.position
        now_lowest = float(([p.x, p.y, p.z] + points @ quat_to_mat(o.x, o.y, o.z, o.w).T)[:, 2].min())
    floor = gripper_floor(cfg["gripper_min_z"], cfg.get("gripper_min_z_floor", cfg["gripper_min_z"]), cmd.get("min_z"),
                          now_lowest)
    if lowest < floor:
        return f"gripper would reach down to z = {lowest:.3f} m, below the allowed {floor:.3f} m"
    if current is not None:
        step = float(np.linalg.norm(pose[:3] - [p.x, p.y, p.z]))
        if step > max_step:
            return f"step of {step:.2f} m from the current end-effector position exceeds {max_step} m"
    return None


WAIT_NOTE_S = 60.0  # while no backend answers, a reminder at most this often (the operator: the retry lines every 2 s
# were noise; the tunnel accepts a connection with no backend behind it and drops it at once)


def _describe(cmd: dict, cfg: dict) -> str:
    kind = cmd.get("kind")
    if kind == "base":
        dx, dy, dyaw = (float(v) for v in (cmd.get("move") or (0.0, 0.0, 0.0)))
        turn = f"turn {np.degrees(dyaw):+.0f} deg, then " if abs(dyaw) > 1e-3 else ""
        return f"base: {turn}{dx:+.2f} m ahead, {dy:+.2f} m left"
    if kind == "pose":
        p = cmd.get("pose") or [0.0, 0.0, 0.0]
        return f"arm in a straight line to [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]"
    if kind == "joints":
        torso = cmd.get("torso")
        if torso is None:
            return "arm joint move"
        first, second, third, _ = torso  # the four joints, or "malformed"
        pretask = cfg["live"]["pretask"]["torso"]
        return (f"arm joint move with the torso (upper body {first + second + third - sum(pretask[:3]):+.2f} rad forward, "
                f"legs {first - pretask[0]:+.2f} rad from the working posture)")
    if kind == "gripper":
        return "gripper " + ("open" if float(cmd.get("gripper") or 0.0) >= 0.5 else "close")
    if kind == "clear":
        return f"self-collision check of {len(cmd.get('poses') or [])} joint target(s), asked only: nothing moves"
    if kind == "posture":
        return f"posture {cmd.get('name')}"
    if kind == "head":
        tilt = "" if cmd.get("tilt") is None else f", tilt {float(cmd.get('tilt')):+.2f} rad (down +)"
        return f"head: pan {float(cmd.get('pan')):+.2f} rad (left +){tilt}"
    return f"command {kind}" if kind else "command"


def describe(cmd: dict, cfg: dict) -> str:
    """One console line for what a command asks (the command log keeps all of it); never raises, as it also describes
    commands validate refused (a malformed one ended the client)."""
    try:
        return _describe(cmd, cfg)
    except Exception:
        return f"command {cmd.get('kind')!r} (malformed)"


def start_posture(robot: RobotState, cfg: dict) -> dict | None:
    """The joints of torso, head and both arms as the client starts (after --start-posture), as a posture the "start"
    command returns to at the end of a trial; None if a part's
    state is missing."""
    parts = {}
    for part, size in (("torso", 4), ("head", 2), ("arm_left", 7), ("arm_right", 7)):
        msg = robot.get(f"js_{part}")
        if msg is None or len(msg.position) != size:
            return None
        parts[part] = [float(v) for v in msg.position]
    pretask = cfg["live"]["pretask"]
    return {**parts, "duration_s": pretask["duration_s"], "tol": pretask["tol"]}


def execute(arm, cmd: dict) -> str:
    if cmd["arm"] != arm.side:
        raise ValueError(f"the client controls the {arm.side} arm, not {cmd['arm']}")
    if cmd["kind"] == "gripper":
        return arm.set_gripper(float(cmd["gripper"]))
    if cmd["kind"] == "base":
        move = [float(v) for v in cmd["move"]]
        return arm.move_base(move, carry=True) if cmd.get("carry") else arm.move_base(move)
    if cmd["kind"] == "posture":
        if cmd.get("name") == "start":
            if getattr(arm, "start_posture", None) is None:
                raise ValueError("no start posture was recorded when the client started")
            return arm.set_pretask(arm.start_posture, grippers=False)
        pretask = arm.live["pretask"]
        arms = cmd.get("arms")  # only these two: the torso, the head and the duration stay as configured
        if arms:
            pretask = {**pretask, "arm_left": arms["arm_left"], "arm_right": arms["arm_right"]}
        return arm.set_pretask(pretask, grippers=False)
    if cmd["kind"] == "joints":
        torso = cmd.get("torso")
        return arm.move_joints([float(v) for v in cmd["joints"]], None if torso is None else [float(v) for v in torso])
    if cmd["kind"] == "head":
        return arm.point_head(float(cmd["pan"]), None if cmd.get("tilt") is None else float(cmd["tilt"]))
    if cmd["kind"] == "clear":
        return arm.self_clear(cmd["poses"])
    return arm.move_pose([float(v) for v in cmd["pose"]], min_z=cmd.get("min_z"))


async def run(args) -> None:
    cfg = json.loads(Path(args.config).read_text())
    calib = json.loads(CALIB.read_text())["camera"]
    endpoint, parent_t_camera, k_color = camera_model(calib, args.camera)
    # the wrist camera, when activemoma_astribot.json enables it or --wrist-camera names it, and it has a
    # calibration; off by default: the MoMa policy was trained without one
    wrist_cfg = cfg.get("wrist_camera") or {}
    wrist_name = getattr(args, "wrist_camera", None) or (wrist_cfg.get("name") if wrist_cfg.get("enabled") else None) \
        or "none"
    wrist = None  # (name, endpoint, parent_T_camera, colour K)
    if wrist_name != "none":
        if wrist_name in calib:
            wrist = (wrist_name, *camera_model(calib, wrist_name))
        else:
            print(f"no calibration for the wrist camera {wrist_name} in {CALIB}: sending the head camera's frames only")
    wrist_period = float(getattr(args, "wrist_period", None) or WRIST_PERIOD_S)
    robot = RobotState(args.camera, wrist[0]) if wrist else RobotState(args.camera)
    arm = None
    if args.live:
        from sdk_arm import SdkArm  # imports the Astribot SDK, which needs sdk_env.sh

        time.sleep(1.0)  # let the subscriptions and the ROS graph fill in
        try:
            allowed = tuple(getattr(args, "allow_others", None) or ())
            extra = {"take_control": True} if getattr(args, "take_control", False) else {}
            arm = SdkArm(cfg["arm"], cfg, robot, allowed, **extra) if allowed or extra else SdkArm(cfg["arm"], cfg, robot)
            if args.start_posture == "none":
                print("keeping the current posture (--start-posture none)")
            elif args.start_posture == "look":
                print(arm.set_head(cfg["live"]["head_look"]))  # only the head: looks ahead to see a far table
            elif cfg["live"].get("pretask"):
                print(arm.set_pretask(cfg["live"]["pretask"]))
            elif cfg["live"].get("head_joints"):
                print(arm.set_head(cfg["live"]["head_joints"]))
            arm.start_posture = start_posture(robot, cfg)
            print("start posture recorded for the end of a trial" if arm.start_posture else
                  "no start posture: some joint states are missing")
        except BaseException:
            if arm is not None:
                arm.close()  # releases the control rights; the SDK stops the robot
            robot.close()
            raise
    log_dir = HERE / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"commands_{time.strftime('%Y%m%d')}.jsonl"
    host, port = args.backend.rsplit(":", 1)
    done_seq, status, error, refused = 0, "idle", "", False
    halted = False  # the last command ended with the robot taking no more of them (sdk_arm.Halted)
    # The backend session done_seq counts in: a restarted backend numbers its commands from 1 again,
    # and a command still running belongs to the old one, so the old numbers must not confirm the new commands.
    session = None
    running, skipped = None, 0  # (seq, cmd, future, session) of the command in the worker thread; newest seq meanwhile
    # The backend waits for a frame taken after each command before it looks again: send the first one
    # taken after the command finished at once, instead of up to --image-period later. Until it comes, no older frame
    # goes out under the new done_seq (a fallback after 1 s would do that when the camera stalls).
    frame_due, due_after = False, 0.0
    wrist_due = False  # the same for the wrist camera: its first frame taken after the last command is still to go
    worker = ThreadPoolExecutor(max_workers=1)
    counts = {"commands": 0}  # commands finished in the current backend session, for its closing line
    waiting_since = last_note = None  # while no backend answers: since when, and when it was last said

    def finish(seq: int, cmd: dict, problem: str | None, result: str, refuse: bool = False, report: bool = True,
               started: float | None = None, halt: bool = False) -> None:
        """Log a finished command and, with report, report it; refuse: it was refused before moving the robot. The log
        has when it started and ended (epoch seconds, to tell the robot side's time from the backend's)."""
        nonlocal done_seq, status, error, refused, halted, frame_due, due_after, wrist_due
        if report:
            status, error, done_seq, refused = ("error", problem, seq, refuse) if problem else ("done", "", seq, False)
            halted = bool(problem) and halt
            frame_due, due_after, wrist_due = True, time.time(), wrist is not None
        entry = {"time": time.strftime("%H:%M:%S"), "mode": "live" if arm else "dry_run", "seq": seq, "kind": cmd.get("kind"),
                 "arm": cmd.get("arm"), "pose": cmd.get("pose"), "gripper": cmd.get("gripper"),
                 "move": cmd.get("move"), "name": cmd.get("name"), "joints": cmd.get("joints"), "torso": cmd.get("torso"),
                 "pan": cmd.get("pan"), "min_z": cmd.get("min_z"), "carry": cmd.get("carry"),
                 "result": f"rejected: {problem}" if problem else result,
                 "t_start": round(time.time() if started is None else started, 2), "t_end": round(time.time(), 2)}
        with log_path.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        counts["commands"] += 1
        outcome = (f"REFUSED: {problem}" if refuse else f"FAILED: {problem}") if problem else result
        print(f"{entry['time']} #{seq} {describe(cmd, cfg)}: {outcome}", flush=True)

    print(f"LIVE: commands move the {arm.side} arm; log {log_path}" if arm else f"dry run: commands are logged to {log_path}, never executed")
    # Ctrl+C and kill: end the loop below, so the finally holds a running move and hands back the control rights.
    # rclpy's own SIGINT handler (from rclpy.init) kept them from reaching this loop at all: the client
    # ignored Ctrl+C, live and dry run alike, and had to be killed. Installed last, after the SDK's set-up.
    main_task = asyncio.current_task()
    for signum in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(signum, main_task.cancel)
    try:
        while True:
            writer, answered = None, None  # answered: (session, since) once a backend replies on this connection
            try:
                reader, writer = await asyncio.open_connection(host, int(port))
                last_image, last_stamp, first_reply = 0.0, None, True
                last_wrist, last_wrist_stamp = 0.0, None
                while True:
                    if running is not None and running[2].done():
                        seq, cmd, future, ran_in, started = running
                        running, exc = None, future.exception()
                        # a ValueError is sdk_arm refusing before it moves (limits, planning, the table)
                        finish(seq, cmd, f"{type(exc).__name__}: {exc}" if exc else None, None if exc else future.result(),
                               isinstance(exc, ValueError), report=ran_in == session, started=started,
                               halt=bool(getattr(exc, "halts", False)))
                        if skipped > done_seq:
                            finish(skipped, {}, f"command {skipped} arrived while command {seq} was running; not executed",
                                   "", True)
                    obs = {"time": time.time(), "mode": "live" if arm else "dry_run", "session": session,
                           "done_seq": done_seq, "status": "busy" if running else status,
                           "error": "" if running else error, "refused": False if running else refused,
                           "halted": False if running else halted,
                           "state": build_state(robot)}
                    if frame_due or time.time() - last_image >= args.image_period:
                        camera = build_camera(robot, args.camera, endpoint, parent_t_camera, k_color, last_stamp,
                                              due_after if frame_due else None)
                        if camera is not None:
                            obs["camera"], last_image, last_stamp, frame_due = camera, time.time(), camera["stamp"], False
                    # the wrist camera's frames in observations of their own, so that no observation is larger than
                    # before (each has to reach the backend within REPLY_TIMEOUT_S); after a command, the first one
                    # taken after it, as for the head camera
                    if wrist is not None and "camera" not in obs and (
                            wrist_due or time.time() - last_wrist >= wrist_period):
                        frame = build_camera(robot, wrist[0], wrist[1], wrist[2], wrist[3], last_wrist_stamp,
                                             due_after if wrist_due else None, prefix=WRIST)
                        if frame is not None:
                            obs["wrist_camera"], last_wrist, last_wrist_stamp = frame, time.time(), frame["stamp"]
                            wrist_due = False
                    payload = msgpack.packb(obs, use_bin_type=True)
                    writer.write(struct.pack("!I", len(payload)) + payload)
                    # the backend answers at once; silence means it or the tunnel is gone (a half-open
                    # tunnel would block here and the hold below would never come)
                    await within(writer.drain(), REPLY_TIMEOUT_S)
                    (length,) = struct.unpack("!I", await within(reader.readexactly(4), REPLY_TIMEOUT_S))
                    cmd = msgpack.unpackb(await within(reader.readexactly(length), REPLY_TIMEOUT_S), raw=False) or {}
                    seq = int(cmd.get("seq") or 0)
                    if answered is None:  # a backend is there, not only the tunnel
                        answered, waiting_since, counts["commands"] = (cmd.get("session"), time.time()), None, 0
                        print(f"{time.strftime('%H:%M:%S')} backend session {str(cmd.get('session'))[:8]} connected", flush=True)
                    if cmd.get("session") != session:  # another backend, counting from 1
                        session, done_seq, status, error, refused, skipped = cmd.get("session"), 0, "idle", "", False, 0
                        halted = False
                        first_reply = True
                    if running is not None:
                        if seq > (running[0] if running[3] == session else 0):
                            skipped = max(skipped, seq)
                    elif first_reply and seq != done_seq:
                        # Issued while this client was away, or by a restarted backend: never run a command late. Not
                        # reported as refused: an earlier client process may have run part of it.
                        if seq > 0:
                            finish(seq, cmd, f"command {seq} was issued before the robot side connected; not executed",
                                   "")
                        else:
                            done_seq, status, error, refused, halted = 0, "idle", "", False, False
                    elif seq > done_seq:
                        problem = validate(cmd, robot, cfg, args.max_step)
                        if problem or arm is None:
                            finish(seq, cmd, problem, "dry run, not executed", True)
                        else:
                            print(f"{time.strftime('%H:%M:%S')} #{seq} {describe(cmd, cfg)} ...", flush=True)
                            arm.abort.clear()
                            running = (seq, cmd, worker.submit(execute, arm, cmd), session, time.time())
                    first_reply = False
                    await asyncio.sleep(args.period)
            except (ConnectionError, OSError, asyncio.IncompleteReadError, asyncio.TimeoutError) as exc:
                if writer is not None:
                    writer.close()
                if arm is not None and running is not None:
                    # Nobody follows the move any more (the decision loop was stopped or died): hold where it is
                    #. A blocking posture, head or gripper move still finishes.
                    arm.abort.set()
                    print(f"backend connection lost during command {running[0]}: holding")
                now = time.time()
                if answered is not None:
                    print(f"{time.strftime('%H:%M:%S')} backend session {str(answered[0])[:8]} ended after "
                          f"{(now - answered[1]) / 60:.1f} min, {counts['commands']} commands; waiting for the next one",
                          flush=True)
                    waiting_since = last_note = now
                elif waiting_since is None:
                    print(f"{time.strftime('%H:%M:%S')} waiting for a backend at {args.backend} (start a run on the 5090)",
                          flush=True)
                    waiting_since = last_note = now
                elif now - last_note >= WAIT_NOTE_S:
                    print(f"{time.strftime('%H:%M:%S')} still waiting for a backend ({(now - waiting_since) / 60:.0f} min)",
                          flush=True)
                    last_note = now
                await asyncio.sleep(2.0)
    finally:
        try:
            if arm is not None:
                arm.abort.set()  # a running move holds the arm where it is and returns
                if running is not None:
                    try:
                        running[2].exception(timeout=5.0)
                    except BaseException:  # still running after 5 s, or Ctrl+C again: release the control rights anyway
                        pass
        finally:
            if arm is not None:
                arm.close()
            worker.shutdown(wait=False)
            robot.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="192.0.2.30:9000")
    parser.add_argument("--camera", default="head_rgbd")
    parser.add_argument("--config", default=str(HERE / "activemoma_astribot.json"))
    parser.add_argument("--period", type=float, default=0.1, help="seconds between observations")
    parser.add_argument("--image-period", type=float, default=1.0, help="seconds between camera frames")
    parser.add_argument("--wrist-camera", default=None,
                        help="the wrist camera to send frames of besides the head camera's (default: activemoma_astribot.json "
                             "wrist_camera.name when wrist_camera.enabled, else none: no wrist camera)")
    parser.add_argument("--wrist-period", type=float, default=WRIST_PERIOD_S,
                        help="seconds between wrist camera frames, besides the one after each command")
    parser.add_argument("--max-step", type=float, default=0.3, help="largest end-effector move per command, meters")
    parser.add_argument("--live", action="store_true", help="execute commands on the robot (takes the control rights from the web UI)")
    # Default none: restarting after a lock at the table without the flag would sweep torso
    # and both arms to the pretask posture in joint space next to the table, and open the grippers.
    parser.add_argument("--start-posture", choices=["pretask", "none", "look"], default="none",
                        help="with --live: keep the current posture (default), move to the pretask posture first (arms "
                             "in joint space, grippers open: only clear of everything), or only raise the head to look "
                             "ahead (live.head_look; from the pretask torso, to see a far table)")
    parser.add_argument("--take-control", action="store_true",
                        help="with --live: when no holder of the control rights is visible, take them without asking "
                             "(the person at the robot has confirmed that nobody else is using it)")
    parser.add_argument("--allow-others", nargs="*", default=[], metavar="USER",
                        help="with --live: these users' programs on the Orin (check_robot_free.sh) do not count as using "
                             "the robot, e.g. --allow-others USER while USER runs tests; the control rights are still taken "
                             "only from the web UI")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("stopped")


if __name__ == "__main__":
    main()
