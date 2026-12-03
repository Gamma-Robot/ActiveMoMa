"""Astribot S1 real-robot low level for ActiveMoMa.

The robot side (astribot/robot_side/astribot_client.py, run on the Orin) connects to the msgpack server,
streams observations and receives the latest command. Unlike the Franka path, a command is an
end-effector pose for one arm that the Astribot SDK executes with the vendor IK and limits; the client
reports completion through `done_seq` in its observations.

Settings come from astribot/activemoma_astribot.json (override the path with ASTRIBOT_ACTIVEMOMA_CONFIG), because
low-level envs are built by name without extra arguments.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from activemoma.envs.base import BaseEnv
from activemoma.envs.simulators.franka_real import start_msgpack_server_in_background
from activemoma.utils.msgpack_server_client_utils import MsgpackNumpyServer, recv_framed, send_framed
from activemoma.utils.video_utils import resize_with_pad

CONFIG_PATH = Path(os.environ.get(
    "ASTRIBOT_ACTIVEMOMA_CONFIG", Path(__file__).resolve().parents[3] / "astribot" / "activemoma_astribot.json"))


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text())


# The hand-eye calibration of the head camera against the left arm's model, read on the 5090's side only:
# the robot side sends what the camera sees and goes where it is sent, and activemoma_astribot.json stays as it is
CAMERA_TO_ARM_PATH = Path(os.environ.get(
    "ASTRIBOT_CAMERA_TO_ARM", Path(__file__).resolve().parents[3] / "astribot" / "calib" / "head_camera_to_arm.json"))


def load_camera_to_arm() -> dict[str, Any] | None:
    """The calibration file's content, None without the file (the tools then measure the offset in each run alone)."""
    try:
        return json.loads(CAMERA_TO_ARM_PATH.read_text())
    except FileNotFoundError:
        return None


def _get(d: Any, key: str) -> Any:
    """The server decodes msgpack with raw=True, so string keys and values arrive as bytes."""
    if not isinstance(d, dict):
        return None
    value = d.get(key.encode(), d.get(key))
    return value.decode() if isinstance(value, bytes) and key in ("status", "error", "mode", "name", "session") else value


class CommandRefused(ValueError):  # noqa: N818 - says what happened, like SkillFailure
    """The robot side refused a command before moving: its checks, limits or planner (the robot did not move)."""


# How the robot side (astribot/robot_side/sdk_arm.py) words the errors after which it takes no more motion commands until
# a person acts on the robot. The robot side also says it apart from the wording ("halted" in the status);
# the wording is read too, for robot sides that do not (tests/test_astribot_robot_side.py holds the two together).
HALT_WORDINGS = ("motion is locked", "lost the control rights", "the robot is stopped")


def halts(error: str | None) -> bool:
    """Whether a robot side's error says that the robot takes no more motion commands (HALT_WORDINGS)."""
    return any(wording in (error or "") for wording in HALT_WORDINGS)


_RAYS: dict[bytes, np.ndarray] = {}


def _depth_rays(shape: tuple[int, int], k_depth: np.ndarray, dist_depth: np.ndarray) -> np.ndarray:
    """Undistorted normalised (x, y) of every depth pixel, computed once per camera model."""
    key = repr(shape).encode() + k_depth.tobytes() + dist_depth.tobytes()
    if key not in _RAYS:
        v, u = np.mgrid[0:shape[0], 0:shape[1]]
        pix = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64)[:, None, :]
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)
        _RAYS[key] = cv2.undistortPointsIter(pix, k_depth, dist_depth, None, None, criteria)[:, 0].reshape(*shape, 2)
    return _RAYS[key]


def register_depth(depth_m: np.ndarray, k_depth: np.ndarray, k_color: np.ndarray,
                   color_t_depth: np.ndarray, out_hw: tuple[int, int],
                   dist_depth: np.ndarray | None = None, dist_color: np.ndarray | None = None) -> np.ndarray:
    """Reproject a depth image (meters) into the colour camera; z-buffered, NaN where unknown.

    dist_depth / dist_color are OpenCV distortion coefficients of the two cameras (None: pinhole).
    The colour image has about twice the depth resolution, so each point is splatted to a 3x3 patch.
    """
    v, u = np.nonzero(np.isfinite(depth_m) & (depth_m > 0))
    z = depth_m[v, u]
    if dist_depth is None:
        x, y = (u - k_depth[0, 2]) / k_depth[0, 0], (v - k_depth[1, 2]) / k_depth[1, 1]
    else:
        x, y = _depth_rays(depth_m.shape, k_depth, dist_depth)[v, u].T
    pts = np.stack([x * z, y * z, z], axis=1)
    pts = pts @ color_t_depth[:3, :3].T + color_t_depth[:3, 3]
    pts = pts[pts[:, 2] > 0]
    if dist_color is None:
        uc = np.round(pts[:, 0] * k_color[0, 0] / pts[:, 2] + k_color[0, 2]).astype(np.int64)
        vc = np.round(pts[:, 1] * k_color[1, 1] / pts[:, 2] + k_color[1, 2]).astype(np.int64)
    else:
        uv = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k_color, dist_color)[0][:, 0]
        uc, vc = np.round(uv).astype(np.int64).T
    out = np.full(out_hw, np.inf, dtype=np.float32)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            uu, vv = uc + du, vc + dv
            ok = (uu >= 0) & (uu < out_hw[1]) & (vv >= 0) & (vv < out_hw[0])
            np.minimum.at(out, (vv[ok], uu[ok]), pts[ok, 2].astype(np.float32))
    out[np.isinf(out)] = np.nan
    return out


class _LazyImages(dict):
    """A frame's images: "rgb" from the start, "depth" made the first time it is read (by subscript, as the skills do)."""

    def __init__(self, rgb: np.ndarray, depth) -> None:
        super().__init__(rgb=rgb)
        self._make_depth = depth

    def __missing__(self, key: str) -> np.ndarray:
        if key != "depth" or self._make_depth is None:
            raise KeyError(key)
        self["depth"] = value = self._make_depth()  # an error here (a depth image of the wrong size) comes back each time
        self._make_depth = None
        return value


FRESH_CAMERA_TIMEOUT_S = 5.0  # wait for a frame taken after a command (the client sends one right after it finishes)
CLIENT_SILENCE_S = 5.0  # a robot client that sent nothing for this long is gone (it sends every 0.1 s)
# The wrist cameras' depth unit (left_wrist_rgbd): a 1 mm unit put the table 2.3 m below the camera when it
# was 0.23 m; in 0.1 mm the table came out at 0.70 m high, where the head camera has it at about 0.73 m.
WRIST_DEPTH_UNIT_M = 1e-4
# longest arm move per command: the robot side refuses one over --max-step (0.3 m) from the hand
ARM_SEGMENT_M = 0.28


class _CameraServer(MsgpackNumpyServer):
    """The msgpack server, also keeping the newest camera frame with the done_seq of the observation that carried it,
    and serving one robot client at a time.

    The robot client sends an observation every 0.1 s and attaches a frame to some of them, while the server keeps only
    the newest observation, which therefore usually has no frame. Reading frames only from it, the backend kept the
    frame from before a command: once approach looked again after a 1.08 m base move, saw the view from before
    the move and drove the base another metre, into the table's feet. A second client (a leftover dry run, say) would
    confirm commands at once while the live one is still moving, so it is turned away."""

    latest_camera: tuple[str | None, int, Any] | None = None  # (session and done_seq of the observation, camera)
    latest_wrist: tuple[str | None, int, Any] | None = None  # the same for the wrist camera's frames
    _client: Any = None

    @property
    def latest_observation(self) -> Any:
        return self._latest_observation

    @latest_observation.setter
    def latest_observation(self, msg: Any) -> None:
        camera = None if msg is None else _get(msg, "camera")
        if camera is not None:  # before the observation, so a done_seq seen there has its frame here
            self.latest_camera = (_get(msg, "session"), int(_get(msg, "done_seq") or 0), camera)
        wrist = None if msg is None else _get(msg, "wrist_camera")
        if wrist is not None:
            self.latest_wrist = (_get(msg, "session"), int(_get(msg, "done_seq") or 0), wrist)
        self._latest_observation = msg

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._client is not None:
            print("[SERVER] turned away a second robot client; only one may be connected")
            writer.close()
            return
        self._client = writer
        print("[SERVER] robot client connected")
        try:
            while True:
                self.latest_observation = await asyncio.wait_for(recv_framed(reader), CLIENT_SILENCE_S)
                await send_framed(writer, self.latest_action)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError) as exc:  # noqa: UP041 - 3.10
            print(f"[SERVER] robot client gone ({type(exc).__name__})")
        finally:
            self._client = None
            writer.close()


class AstribotRealLowLevel(BaseEnv):
    """One Astribot arm driven through end-effector pose commands executed on the robot side."""

    def __init__(self, seed: int | None = None, privileged: bool = False, enable_render: bool = False,
                 viser_debug: bool = False) -> None:
        super().__init__()
        self.cfg = load_config()
        # how far the head camera sees things off where the arm's model has them, as calibrated (skills._camera_offset)
        self.camera_to_arm = load_camera_to_arm()
        # where pick keeps the head camera's frames of the hand over an object (skills._keep_hand_view)
        self.hand_views_dir = Path(__file__).resolve().parents[3] / "outputs" / "astribot_hand_views"
        self.arm = self.cfg["arm"]
        self.workspace_min = np.asarray(self.cfg["workspace_min"], dtype=np.float64)
        self.workspace_max = np.asarray(self.cfg["workspace_max"], dtype=np.float64)
        self.gripper_min_z = float(self.cfg["gripper_min_z"])
        self.gripper_min_z_floor = float(self.cfg.get("gripper_min_z_floor", self.gripper_min_z))
        self.gripper_points = np.asarray(self.cfg["ee_frame"]["gripper_points_in_ee"], dtype=np.float64)
        self.move_timeout = float(self.cfg.get("move_timeout_s", 30.0))
        self._load_depth_calibration(self.cfg["depth_calibration"])
        self.viser_debug = False
        self.server = _CameraServer(host="0.0.0.0", port=int(self.cfg.get("port", 9000)))
        # Commands count from 1 in each backend session. The client reports which session its done_seq counts in, so
        # after a restart the old session's numbers cannot confirm the new commands.
        self._session = os.urandom(4).hex()
        self.server.latest_action = {"session": self._session}
        self._mode = None  # the robot client's mode at reset (live or dry_run)
        self.halted: str | None = None  # why the robot takes no more commands (_command), once it said so
        self._server_loop, _ = start_msgpack_server_in_background(self.server)
        self.obs: dict[str, Any] = {}
        self._camera_stamp = self._wrist_stamp = None
        self._seq = 0
        self._gripper = 1.0
        self._record_frames = False
        self._frame_buffer: list[np.ndarray] = []

    def _load_depth_calibration(self, depth_cfg: dict[str, Any]) -> None:
        """Depth-to-colour registration: the head camera's factory calibration, or fitted pinhole values."""
        self.dist_depth = self.dist_color = self.k_color_factory = None
        if "factory_file" not in depth_cfg:
            self.k_depth = np.asarray(depth_cfg["K_depth"], dtype=np.float64)
            self.color_t_depth = np.asarray(depth_cfg["color_T_depth"], dtype=np.float64)
            return
        factory = json.loads((CONFIG_PATH.parent / depth_cfg["factory_file"]).read_text())
        # The robot streams the 640x576 depth mode and 16:9 colour.
        entry = next(p for p in factory["parameters"] if (p["depth"]["width"], p["depth"]["height"]) == (640, 576)
                     and p["color"]["width"] * 9 == p["color"]["height"] * 16 and not p["mirrored"])
        self.k_depth = np.asarray(entry["depth"]["matrix"], dtype=np.float64).reshape(3, 3)
        self.dist_depth = np.asarray(entry["depth_distortion"], dtype=np.float64)
        self.color_t_depth = np.eye(4)
        self.color_t_depth[:3, :3] = np.asarray(entry["rotation"], dtype=np.float64).reshape(3, 3)
        self.color_t_depth[:3, 3] = np.asarray(entry["translation_mm"], dtype=np.float64) / 1000.0
        self.k_color_factory = (np.asarray(entry["color"]["matrix"], dtype=np.float64).reshape(3, 3), entry["color"]["width"])
        self.dist_color = np.asarray(entry["color_distortion"], dtype=np.float64)

    # ----- observations -------------------------------------------------------------------------
    def _update_from_network(self) -> None:
        msg = self.server.latest_observation
        if msg is None:
            return
        state = _get(msg, "state") or {}
        joints = list(_get(state, f"arm_{self.arm}") or []) + list(_get(state, f"gripper_{self.arm}") or [])
        if joints:
            self.obs["robot_joint_pos"] = np.asarray(joints, dtype=np.float32)
        other = _get(state, f"arm_{'right' if self.arm == 'left' else 'left'}")  # where the other arm is
        if other:
            self.obs["other_arm_joint_pos"] = np.asarray(other, dtype=np.float64)
        ee = _get(state, f"ee_{self.arm}")
        if ee is not None:
            self.obs["ee_pose_xyzw"] = np.asarray(ee, dtype=np.float64)
        torso = _get(state, "torso")
        if torso is not None:
            self.obs["torso_joint_pos"] = np.asarray(torso, dtype=np.float64)
        chassis = _get(state, "chassis")  # from the robot client
        if chassis is not None:
            self.obs["chassis_joint_pos"] = np.asarray(chassis, dtype=np.float64)
        head = _get(state, "head")  # [pan, tilt], from the robot client
        if head is not None:
            self.obs["head_joint_pos"] = np.asarray(head, dtype=np.float64)
        self.obs["robot_mode"] = _get(msg, "mode")
        latest = self.server.latest_camera
        if latest is not None and _get(latest[2], "stamp") != self._camera_stamp:
            self._camera_stamp = _get(latest[2], "stamp")
            view = self._decode_camera(latest[2])
            view["done_seq"] = latest[1] if self._ours(latest[0]) else 0  # the commands finished before it was taken
            self.obs["robot0_robotview"] = view
        latest = self.server.latest_wrist
        if latest is not None and _get(latest[2], "stamp") != self._wrist_stamp:
            self._wrist_stamp = _get(latest[2], "stamp")
            view = self._decode_wrist(latest[2])
            view["done_seq"] = latest[1] if self._ours(latest[0]) else 0
            self.obs["robot0_wristview"] = view

    def _ours(self, session: str | None) -> bool:
        """An observation counting commands in this backend's session (a client without sessions counts in every)."""
        return session is None or session == self._session

    @property
    def command_seq(self) -> int:
        """The last command sent; a view whose done_seq is lower was taken before it finished."""
        return self._seq

    def _decode_camera(self, camera: dict) -> dict[str, Any]:
        """A frame as the skills read it. The colour image is decoded at once; the depth is registered to it only when
        something reads images["depth"] (0.25 s a frame on the 5090, after every command, and most frames
        after a command are never looked at)."""
        bgr = cv2.imdecode(np.frombuffer(_get(camera, "jpeg"), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        k_color = np.asarray(_get(camera, "K_color"), dtype=np.float64)

        def depth() -> np.ndarray:
            depth_mm = cv2.imdecode(np.frombuffer(_get(camera, "depth_png"), np.uint8), cv2.IMREAD_UNCHANGED)
            depth_m = depth_mm.astype(np.float32) / 1000.0
            depth_m[depth_mm == 0] = np.nan
            if self.k_color_factory is None:
                return register_depth(depth_m, self.k_depth, k_color, self.color_t_depth, rgb.shape[:2])[:, :, None]
            if depth_m.shape != (576, 640):
                raise ValueError(f"depth image {depth_m.shape[1]}x{depth_m.shape[0]} does not match the 640x576 factory calibration")
            # Project with the colour model the factory depth-to-colour transform belongs to (its principal point is
            # about 10 px from sensor_calib.json's); the agent keeps K_color, which goes with the robot's camera pose.
            k_factory, width = self.k_color_factory
            k_project = k_factory.copy()
            k_project[:2] *= rgb.shape[1] / width
            return register_depth(depth_m, self.k_depth, k_project, self.color_t_depth, rgb.shape[:2],
                                  self.dist_depth, self.dist_color)[:, :, None]

        return self._view(camera, rgb, k_color, depth)

    @staticmethod
    def _view(camera: dict, rgb: np.ndarray, k_color: np.ndarray, depth) -> dict[str, Any]:
        world_t_camera = np.asarray(_get(camera, "world_T_camera"), dtype=np.float64)
        qx, qy, qz, qw = Rotation.from_matrix(world_t_camera[:3, :3]).as_quat()
        view = {
            "images": _LazyImages(rgb, depth),
            "intrinsics": k_color,
            "pose": np.concatenate([world_t_camera[:3, 3], [qw, qx, qy, qz]]),
            "pose_mat": world_t_camera,
            "stamp": _get(camera, "stamp"),
        }
        parent = _get(camera, "world_T_parent")  # from the robot client
        if parent is not None:
            view["parent_mat"] = np.asarray(parent, dtype=np.float64)
        return view

    def _decode_wrist(self, camera: dict) -> dict[str, Any]:
        """A wrist camera frame as the skills read it (robot0_wristview). Its depth comes registered to the
        colour image, the same size, in units of WRIST_DEPTH_UNIT_M; decoded only when something reads it."""
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(_get(camera, "jpeg"), np.uint8), cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGB)

        def depth() -> np.ndarray:
            raw = cv2.imdecode(np.frombuffer(_get(camera, "depth_png"), np.uint8), cv2.IMREAD_UNCHANGED)
            if raw.shape != rgb.shape[:2]:
                raise ValueError(f"wrist depth image {raw.shape[1]}x{raw.shape[0]} is not registered to the "
                                 f"{rgb.shape[1]}x{rgb.shape[0]} colour image")
            depth_m = raw.astype(np.float32) * WRIST_DEPTH_UNIT_M
            depth_m[raw == 0] = np.nan
            return depth_m[:, :, None]

        return self._view(camera, rgb, np.asarray(_get(camera, "K_color"), dtype=np.float64), depth)

    def fresh_wrist_view(self, timeout: float = 1.5) -> dict[str, Any] | None:
        """The wrist camera's frame taken after the last command finished, waiting up to `timeout` s for it (the robot
        client sends it just after the head camera's); None if none comes (a robot client that sends none, or a
        wrist camera that does not stream)."""
        deadline = time.time() + float(timeout)
        while True:
            latest = self.server.latest_wrist
            if latest is not None and self._ours(latest[0]) and latest[1] >= self._seq:
                self._update_from_network()
                view = self.obs.get("robot0_wristview")
                if view is not None and view.get("done_seq", 0) >= self._seq:
                    return view
            if time.time() >= deadline:
                return None
            time.sleep(0.02)

    def get_observation(self) -> dict[str, Any]:
        self._update_from_network()
        return self.obs

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        while self.get_observation().get("robot0_robotview") is None:
            print("Waiting for observation from the Astribot robot client...")
            time.sleep(1.0)
        self._mode = self.obs.get("robot_mode")
        self.halted = None  # a new trial asks the robot again: a person may have acted on it since
        print(f"Astribot robot client connected ({self._mode}: live moves the robot, dry_run only logs)")
        return self.obs, {}

    def step(self, action: Any):
        return self.get_observation(), 0.0, False, False, {}

    # ----- commands -----------------------------------------------------------------------------
    def _command(self, kind: str, timeout: float | None = None, **payload: Any) -> None:
        """Send one command and wait until the robot side reports it finished.

        Raises CommandRefused if the robot side refused it before moving and RuntimeError if it stopped during the
        move. A missing camera frame afterwards does not raise: the move happened, and the skills refuse to look at a
        view older than the last command (raising here hid a finished base move, and approach
        re-planned the same leg from the view before it)."""
        from activemoma.envs.tasks.base import RobotHalted, TrialTimeoutError

        if getattr(self, "halted", None):  # said by the robot side to an earlier command: nothing more is sent to it
            raise RobotHalted(self.halted)
        current = self.server.latest_observation
        if self._mode is not None and current is not None and _get(current, "mode") != self._mode:
            # The client is not the one the episode started with (a leftover dry-run client could take
            # over after a drop and confirm moves that never happen, or a live one take over a dry run)
            raise RuntimeError(f"The robot client is {_get(current, 'mode')}, not {self._mode} as at the start of the "
                               f"episode; the {kind} command was not sent")
        self._seq += 1
        seq = self._seq
        self.server.latest_action = {"session": self._session, "seq": seq, "kind": kind, "arm": self.arm,
                                     "time": time.time(), **payload}
        timeout = self.move_timeout if timeout is None else float(timeout)
        sent = time.time()
        deadline = sent + timeout
        try:
            while time.time() < deadline:
                msg = self.server.latest_observation
                if (msg is not None and self._ours(_get(msg, "session")) and int(_get(msg, "done_seq") or 0) >= seq
                        and _get(msg, "status") != "busy"):
                    if self._mode is not None and _get(msg, "mode") != self._mode:
                        raise RuntimeError(f"The robot client changed from {self._mode} to {_get(msg, 'mode')} during "
                                           f"the episode; the {kind} command may not have run as reported")
                    done = time.time()
                    self._wait_for_camera(seq)
                    self._update_from_network()
                    # where a skill's time goes, into the run's log: to the process's own stdout, not
                    # sys.stdout, which the trial copies into what the policy reads during a tool call (release(),
                    # outside the skills' redirect, would show it)
                    if sys.__stdout__ is not None:
                        sys.__stdout__.write(f"[robot] #{seq} {kind}: confirmed after {done - sent:.1f} s, a fresh frame "
                                             f"{time.time() - done:.2f} s later\n")
                        sys.__stdout__.flush()
                    if _get(msg, "status") == "error":
                        if _get(msg, "halted") or halts(_get(msg, "error")):
                            # every later command would be refused the same way: the trial ends here, with why
                            self.halted = (f"the robot takes no more commands (at the {kind} command): "
                                           f"{_get(msg, 'error')}")
                            raise RobotHalted(self.halted)
                        if _get(msg, "refused"):
                            raise CommandRefused(f"Robot refused the {kind} command: {_get(msg, 'error')}")
                        raise RuntimeError(f"Robot stopped the {kind} command: {_get(msg, 'error')}")
                    self._record_frame()
                    return
                time.sleep(0.02)
        except BaseException as exc:
            # Ctrl+C or the trial's limit; a halted robot is not moving, and its client stays connected
            if (not isinstance(exc, (Exception, RobotHalted))) or isinstance(exc, TrialTimeoutError):
                self._drop_client()
            raise
        raise TimeoutError(f"The robot did not confirm the {kind} command within {timeout:.0f} s")

    def _drop_client(self) -> None:
        """Cut the robot client's connection, so it holds a running move where it is: Ctrl+C or the trial's time limit
        on this side mid-command (else the move runs on, and the episode goes on with it)."""
        writer, loop = self.server._client, getattr(self, "_server_loop", None)
        if writer is not None and loop is not None:
            loop.call_soon_threadsafe(writer.transport.abort)

    def _wait_for_camera(self, seq: int) -> bool:
        """Wait for a frame the client sent once command `seq` had finished or failed: the skills look again after a
        move and must see the robot where the move left it."""
        deadline = time.time() + FRESH_CAMERA_TIMEOUT_S
        while time.time() < deadline:
            latest = self.server.latest_camera
            if latest is not None and self._ours(latest[0]) and latest[1] >= seq:
                return True
            time.sleep(0.02)
        print(f"No camera frame from the robot within {FRESH_CAMERA_TIMEOUT_S:.0f} s after command {seq}")
        return False

    def move_to_pose_blocking(self, position: np.ndarray, quaternion_wxyz: np.ndarray, min_z: float | None = None) -> None:
        """Move the end effector to a world-frame pose; raises if it or the gripper leaves the allowed space: below
        gripper_min_z, or below `min_z` (a pick's floor over the surface under its object) but never below
        gripper_min_z_floor; a move going no lower than the gripper already is passes (the lift after such a grasp). The
        robot side checks the same (arm_kinematics.gripper_floor).

        A move longer than ARM_SEGMENT_M goes as several commands along the same straight line (the
        arm's pretask pose is 0.23-0.42 m from the grasps the stance leaves in reach, and the robot side refuses steps
        over 0.3 m)."""
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat)) and np.linalg.norm(quat) > 1e-6):
            raise ValueError(f"Invalid target pose: position={pos}, quaternion_wxyz={quat}")
        if np.any(pos < self.workspace_min) or np.any(pos > self.workspace_max):
            raise ValueError(f"Target {np.round(pos, 3).tolist()} is outside the allowed workspace "
                             f"{self.workspace_min.tolist()} .. {self.workspace_max.tolist()}")
        target = Rotation.from_quat(quat[[1, 2, 3, 0]] / np.linalg.norm(quat))
        steps = [(pos, target)]
        floor = self.gripper_min_z if min_z is None else max(float(min_z), self.gripper_min_z_floor)
        current = self.get_observation().get("ee_pose_xyzw")
        if current is not None:
            start = np.asarray(current[:3], dtype=np.float64)
            here = float((start + Rotation.from_quat(current[3:7]).apply(self.gripper_points))[:, 2].min())
            floor = max(min(floor, here - 0.002), self.gripper_min_z_floor)
            n = int(np.ceil(np.linalg.norm(pos - start) / ARM_SEGMENT_M))
            if n > 1:
                turn = Slerp([0.0, 1.0], Rotation.concatenate([Rotation.from_quat(current[3:7]), target]))
                steps = [(start + (pos - start) * k / n, turn([k / n])[0]) for k in range(1, n)] + steps
        for p, rot in steps:  # all checked before the first command
            lowest = (p + rot.apply(self.gripper_points))[:, 2].min()
            if lowest < floor:
                raise ValueError(f"At target {np.round(p, 3).tolist()} the gripper would reach down to z = {lowest:.3f} m, "
                                 f"below the allowed {floor:.3f} m")
        extra = {} if min_z is None else {"min_z": float(min_z)}
        for p, rot in steps:
            self._command("pose", pose=[*p.tolist(), *rot.as_quat().tolist()], gripper=self._gripper, **extra)

    def self_clear(self, poses: list[tuple[np.ndarray, np.ndarray | None]]) -> list[bool]:
        """Whether the robot side's own self-collision check (its SDK's; sdk_arm.self_clear) clears a joint move from
        where the robot is to each of `poses` ((7 arm joints, 4 torso joints or None)). Asked only: nothing moves. All
        True from a robot side without the command, or whose SDK has no such check (said once): the plans then go as
        before, and the robot side refuses a move it does not clear when it is sent."""
        if not poses or getattr(self, "_no_self_clear", False):
            return [True] * len(poses)
        payload = [{"joints": [float(v) for v in np.asarray(q, dtype=np.float64).reshape(7)],
                    "torso": None if t is None else [float(v) for v in np.asarray(t, dtype=np.float64).reshape(4)]}
                   for q, t in poses]
        try:
            self._command("clear", timeout=30.0, poses=payload)
        except CommandRefused as exc:
            said = str(exc)
            if "NOTCLEAR " not in said:
                self._no_self_clear = True
                print(f"[robot] the robot side does not answer the self-collision question ({said}): not asked again")
                return [True] * len(poses)
            bad = {int(i) for i in said.split("NOTCLEAR ", 1)[1].split()[0].split(",") if i.strip().isdigit()}
            return [i not in bad for i in range(len(poses))]
        except RuntimeError as exc:  # the question itself went wrong on the robot side: not asked again in this run
            if type(exc).__name__ == "RobotHalted":
                raise
            self._no_self_clear = True
            print(f"[robot] the self-collision question failed on the robot side ({exc}): not asked again")
            return [True] * len(poses)
        return [True] * len(poses)

    def move_joints_blocking(self, joints: np.ndarray, torso: np.ndarray | None = None) -> None:
        """Move the arm to 7 joint positions along a straight line in joint space, with `torso` also the torso to 4 joint
        positions along the same line; the robot side checks the whole path and the torso's bounds (sdk_arm.move_joints).
        """
        q = np.asarray(joints, dtype=np.float64).reshape(7)
        t = None if torso is None else np.asarray(torso, dtype=np.float64).reshape(4)
        if not np.all(np.isfinite(q)) or (t is not None and not np.all(np.isfinite(t))):
            raise ValueError(f"Invalid joint target {q}, torso {t}")
        if t is None:
            self._command("joints", joints=q.tolist())
        else:
            self._command("joints", joints=q.tolist(), torso=t.tolist())

    def set_gripper_blocking(self, fraction: float) -> None:
        """0.0 closed, 1.0 open."""
        self._gripper = float(np.clip(fraction, 0.0, 1.0))
        self._command("gripper", gripper=self._gripper)

    def move_base_blocking(self, dx: float, dy: float, dyaw: float, carry: bool = False) -> None:
        """Drive the base by (dx, dy) metres and dyaw radians in its current frame (x forward, y left): the robot side
        turns first, then translates (sdk_arm.move_base). The wait allows for the "live" base speeds. With
        carry, a short move with the arm out holding something, which the robot side checks as such."""
        move = np.array([dx, dy, dyaw], dtype=np.float64)
        if not np.all(np.isfinite(move)):
            raise ValueError(f"Invalid base move {move}")
        live = self.cfg["live"]
        # no less than sdk_arm.move_base takes (Course: each part's time at its limit plus under half of min_move_s),
        # with the 15 s below: a bound for the wait, not the move's length
        expected = 1.875 * (float(np.hypot(dx, dy)) / live["base_speed_mps"] + abs(dyaw) / live["base_rot_speed_rps"])
        extra = {"carry": True} if carry else {}
        self._command("base", timeout=expected + live["base_settle_s"] + 15.0, move=move.tolist(), **extra)

    def set_head_blocking(self, pan: float, tilt: float | None = None) -> None:
        """Turn the head (and the head camera) to this pan joint position, left positive, the tilt as the robot side has
        it or `tilt` (down positive; for the camera on what the base drives to) (for looking around:
        sdk_arm.point_head, within live head_range); the next frame comes from where it points."""
        if not np.isfinite(pan) or (tilt is not None and not np.isfinite(tilt)):
            raise ValueError(f"Invalid head pan {pan} or tilt {tilt}")
        extra = {} if tilt is None else {"tilt": float(tilt)}
        self._command("head", timeout=float(self.cfg["live"]["head_s"]) + 15.0, pan=float(pan), **extra)

    def set_posture_blocking(self, name: str = "pretask", arms: dict | None = None) -> None:
        """Move torso, head and both arms to a named posture on the robot side, the grippers as they are: "pretask"
        (activemoma_astribot.json live.pretask: the working posture, head down at the table; `arms`: both arms' joints for it
        instead of the configured ones, {"arm_left": [7], "arm_right": [7]}, raised for a platform) or "start" (the joints
        the robot had when the robot client started, for the end of a trial)."""
        extra = {} if arms is None else {"arms": arms}
        self._command("posture", timeout=float(self.cfg["live"]["pretask"]["duration_s"]) + 30.0, name=name, **extra)

    # ----- rendering and video ------------------------------------------------------------------
    def render(self, mode: str = "rgb_array") -> np.ndarray:  # type: ignore[override]
        view = self.get_observation().get("robot0_robotview")
        return view["images"]["rgb"] if view else np.zeros((480, 640, 3), dtype=np.uint8)

    def enable_video_capture(self, enabled: bool = True, *, clear: bool = True) -> None:
        self._record_frames = enabled
        if clear:
            self._frame_buffer.clear()
        self._record_frame()

    def get_video_frames(self, *, clear: bool = False) -> list[np.ndarray]:
        frames = [frame.copy() for frame in self._frame_buffer]
        if clear:
            self._frame_buffer.clear()
        return frames

    def _record_frame(self) -> None:
        if self._record_frames and self.obs.get("robot0_robotview"):  # the head camera's, not the wrist camera's
            self._frame_buffer.append(resize_with_pad(self.obs["robot0_robotview"]["images"]["rgb"], 480, 640))

    def compute_reward(self) -> float:
        return 0.0

    def task_completed(self) -> bool:
        return False


__all__ = ["AstribotRealLowLevel", "load_config", "register_depth"]
