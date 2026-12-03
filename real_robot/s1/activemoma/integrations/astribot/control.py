"""Code-as-policy API for one Astribot S1 arm.

Perception (SAM3 segmentation, depth point clouds, Contact-GraspNet) is shared with the Franka API.
Motion goes to the Astribot SDK on the robot side as end-effector poses, so PyRoKi is not used.

Frames (ee_frame in astribot/activemoma_astribot.json, derived from the SDK model):
- SDK end-effector pose: URDF link_7 moved 0.15 m along its -y axis (effector_to_tool_pose), between the
  finger roots. Fingers open along +-x; -y points from the wrist towards the fingertips.
- Grasp poses follow Contact-GraspNet as returned by sample_grasp_pose: z is the approach direction and
  x the finger opening direction; the position lies 0.12 m along z from the Contact-GraspNet origin,
  1.66 cm beyond the contact midpoint.
- grasp_to_ee_rpy rotates the grasp frame onto the end-effector frame; grasp_point_in_ee is where that
  grasp position sits in the end-effector frame (contact midpoint about 1 cm short of the closed fingertips).
A parallel-jaw grasp is unchanged by a half turn about its approach axis, so goto_pose picks whichever of
the two end-effector orientations is closer to the current one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from activemoma.envs.base import BaseEnv
from activemoma.envs.simulators.astribot_real import load_config
from activemoma.integrations.base_api import ApiBase
from activemoma.integrations.franka.control import FrankaControlApi
from activemoma.integrations.vision.graspnet import init_contact_graspnet
from activemoma.integrations.astribot.name_check import (init_count_check, init_done_check, init_name_check,
                                                   init_on_check, init_record_check)
from activemoma.integrations.vision.sam3 import init_sam3


class AstribotControlApi(FrankaControlApi):
    """Robot control helpers for one Astribot S1 arm (world frame: x forward, y left, z up, meters)."""

    def __init__(self, env: BaseEnv, debug: bool = False) -> None:
        ApiBase.__init__(self, env)
        ee_frame = load_config()["ee_frame"]
        self._grasp_to_ee = Rotation.from_euler("xyz", ee_frame["grasp_to_ee_rpy"])
        self._grasp_point = np.asarray(ee_frame["grasp_point_in_ee"], dtype=np.float64)
        stand_ins = getattr(env, "perception_stand_ins", None)  # a simulated world's own (astribot_sim.py)
        self.grasp_net_plan_fn = stand_ins["graspnet"] if stand_ins else init_contact_graspnet()
        self.use_sam3 = True
        self.sam3_seg_fn = stand_ins["sam3"] if stand_ins else init_sam3(raise_on_error=True)
        # what a detection is, as a VLM sees it (name_check.py); the simulated world's SAM3 goes by its things' names
        self.name_check_fn = stand_ins.get("name_check") if stand_ins else init_name_check()
        self.on_check_fn = stand_ins.get("on_check") if stand_ins else init_on_check()  # where what place let go lies
        # how many of a name lie on a target, as a VLM counts them (place: a landing the masks cannot single out)
        self.count_check_fn = stand_ins.get("count_check") if stand_ins else init_count_check()
        # whether the task looks done in the view, as a VLM judges it (place says so)
        self.done_check_fn = stand_ins.get("done_check") if stand_ins else init_done_check()
        # the task line judged on what the robot itself has put where (place, when the view's words do not say it done)
        self.record_check_fn = stand_ins.get("record_check") if stand_ins else init_record_check()
        self.debug = debug
        self.real = True
        self.cfg = None

    def functions(self) -> dict[str, Any]:
        return {
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
            "get_end_effector_pose": self.get_end_effector_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
        }

    def get_object_pose(self, object_name: str, return_bbox_extent: bool = False):
        """Get the pose of an object from a natural language description, using the head camera.

        The returned quaternion is the orientation of the object's bounding box and is not a gripper
        orientation; use sample_grasp_pose or get_end_effector_pose for gripper orientations.

        Args:
            object_name: Natural language name of the object (e.g. "red cube").
            return_bbox_extent: Also return the full side lengths of the oriented bounding box.

        Returns:
            Always a 3-tuple (position, quaternion_wxyz, bbox_extent), e.g.
            `pos, quat, _ = get_object_pose("red cube")`.
            position: (3,) XYZ in meters, robot world frame (x forward, y left, z up).
            quaternion_wxyz: (4,) WXYZ unit quaternion of the bounding box.
            bbox_extent: (3,) full side lengths in meters, or None if return_bbox_extent is False.
        """
        return super().get_object_pose(object_name, return_bbox_extent=return_bbox_extent)

    def sample_grasp_pose(self, object_name: str):
        """Sample a grasp for an object from a natural language description.

        Args:
            object_name: Natural language name of the object (e.g. "red cube").

        Returns:
            position: (3,) XYZ in meters, robot world frame.
            quaternion_wxyz: (4,) WXYZ gripper orientation for the grasp; pass it to goto_pose.
        """
        return super().sample_grasp_pose(object_name)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current pose of the arm's end effector.

        Returns:
            position: (3,) XYZ in meters, robot world frame.
            quaternion_wxyz: (4,) WXYZ orientation, usable with goto_pose to keep the current orientation.
        """
        ee_pos, ee_rot = self._current_ee()
        qx, qy, qz, qw = (ee_rot * self._grasp_to_ee.inv()).as_quat()
        return ee_pos + ee_rot.apply(self._grasp_point), np.array([qw, qx, qy, qz])

    def _current_ee(self) -> tuple[np.ndarray, Rotation]:
        pose = self._env.get_observation().get("ee_pose_xyzw")
        if pose is None:
            raise RuntimeError("No end-effector pose received from the robot yet")
        return np.asarray(pose[:3], dtype=np.float64), Rotation.from_quat(pose[3:7])

    def goto_pose(self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None:
        """Move the end effector to a pose; the Astribot SDK solves the inverse kinematics.

        Targets outside the allowed workspace raise an error instead of moving.

        Args:
            position: (3,) XYZ in meters, robot world frame (x forward, y left, z up).
            quaternion_wxyz: (4,) WXYZ gripper orientation, e.g. from sample_grasp_pose or get_end_effector_pose.
            z_approach: If non-zero, first move to a point z_approach meters back along the gripper's
                approach axis, then move in to the target. No second call is needed afterwards.
        """
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        approach = f" (z_approach={z_approach:.3f})" if z_approach else ""
        self._log_step("goto_pose", f"Moving to position {np.array2string(pos, precision=4)}{approach} …")
        grasp_rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        ee_rot = self._ee_rotation(quat)
        target = pos - ee_rot.apply(self._grasp_point)
        qx, qy, qz, qw = ee_rot.as_quat()
        ee_wxyz = np.array([qw, qx, qy, qz])
        if z_approach:
            self._env.move_to_pose_blocking(target - z_approach * grasp_rot.apply([0.0, 0.0, 1.0]), ee_wxyz)
        self._env.move_to_pose_blocking(target, ee_wxyz)
        self._log_step_update(text="Motion complete.")

    def _ee_rotation(self, quaternion_wxyz: np.ndarray) -> Rotation:
        """The end-effector orientation goto_pose uses for a grasp orientation: of the two that hold the same parallel
        grasp (a half turn apart about its approach axis), the one nearer the current orientation."""
        quat = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        grasp_rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        _, current = self._current_ee()
        candidates = [grasp_rot * flip * self._grasp_to_ee for flip in (Rotation.identity(), Rotation.from_euler("z", np.pi))]
        return min(candidates, key=lambda rot: (rot * current.inv()).magnitude())

    def open_gripper(self) -> None:
        """Open the gripper fully."""
        self._log_step("open_gripper", "Opening gripper …")
        self._env.set_gripper_blocking(1.0)
        self._log_step_update(text="Gripper opened.")

    def close_gripper(self) -> None:
        """Close the gripper fully."""
        self._log_step("close_gripper", "Closing gripper …")
        self._env.set_gripper_blocking(0.0)
        self._log_step_update(text="Gripper closed.")
