"""Low-level environment of the R1 Pro in BEHAVIOR-1K (OmniGibson), on which the skills of
activemoma/integrations/r1pro/ act: it loads a task instance, steps the simulation for the base, the arm and the
gripper, renders the robot's cameras and computes the task's reward.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Tuple, List
import numpy as np
from collections import deque

from activemoma.envs.base import BaseEnv

import sys
import yaml
try:
    import omnigibson as og
except Exception as e:  # pragma: no cover - optional dependency
    raise ModuleNotFoundError(
        "Behaviour not available; add submodule."
    ) from e
from omnigibson.macros import gm
from omnigibson.action_primitives.starter_semantic_action_primitives import (
    StarterSemanticActionPrimitives,
    StarterSemanticActionPrimitiveSet,
)
from omnigibson.utils.transform_utils import euler2quat, quat_multiply, quat2mat
from omnigibson.object_states.toggle import ToggledOn
import torch
import mediapy as media
from omnigibson.utils.asset_utils import get_task_instance_path
from omnigibson.utils.python_utils import recursively_convert_to_torch
import json
import math
from omnigibson.action_primitives.curobo import (
    holonomic_base_command_in_world_frame,
)
from omnigibson.action_primitives.action_primitive_set_base import (
    ActionPrimitiveError,
)
from scipy.spatial.transform import Rotation as R
from omnigibson.sensors.vision_sensor import VisionSensor
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
import time
import random
from omnigibson.learning.utils.eval_utils import (
    TASK_NAMES_TO_INDICES,
)
from omnigibson.metrics import MetricBase, AgentMetric, TaskMetric

# Make sure object states are enabled
gm.ENABLE_OBJECT_STATES = True
gm.USE_GPU_DYNAMICS = False
gm.HEADLESS = True
# OMNIGIBSON_HEADLESS=1  python...

# ACTIVEMOMA_B1K_PHYSICS_ONLY=1: no RTX renderer, cameras rasterised by nvdiffrast (runs on A100/H100).
from activemoma.envs.simulators import b1k_h100

if b1k_h100.requested():
    b1k_h100.enable()

# Joint moves and settling (see _move_to_joint_positions and _settle_robot). A py-spy profile of the trash oracle
# had settling at three quarters of the skills' wall time: OmniGibson's settle always holds 50 control
# ticks, and the original joint moves settled every few ticks on the way and compared every joint, which an arm holding
# a load never satisfies, so moves ran to max_steps.
JOINT_TOL = 0.005  # rad (m for the base joints): a joint this close to its target has reached it, as before
STALL_TOL = 1e-4  # rad per control tick: a joint moving less than this ...
STALL_TICKS = 5  # ... for this many ticks in a row has stopped short (a sagging arm, a finger against an object)
SETTLE_MIN_STEPS = 10  # a settle holds the joints for at least this many ticks (1/3 s at 30 Hz) ...
SETTLE_MAX_STEPS = 60  # ... and at most this many
SETTLE_JOINT_VEL = 0.02  # rad/s (m/s for the base joints): still enough
# Joint moves ramp their command to the target at this speed. Commanding the target at once swings the arm at the
# controller's full speed, and the hand knocked a can over on its way down to the grasp; the original moves went in
# 5-tick bursts between 50-tick settles, about 0.05 rad/s.
MAX_JOINT_SPEED = 0.5  # rad/s (m/s for the base joints)
# The base counts as stuck in the planner's navigation (_navigate_to_pose with stall_steps) when it has neither moved
# NAV_STALL_M nor turned NAV_STALL_RAD over stall_steps control ticks; at the goal (NAV_GOAL_M, NAV_GOAL_RAD) that is
# the end of the plan, not a stall.
NAV_STALL_M = 0.05
NAV_STALL_RAD = 0.1
NAV_GOAL_M = 0.1
NAV_GOAL_RAD = 0.15


class SimStepLimit(TimeoutError):
    """Raised by step() once the current skill, program or trial has used up its simulation steps (skill_step_limit,
    program_step_limit, trial_step_limit). A TimeoutError, so the helpers that turn other errors into a failed move
    let it through."""
# Demo videos (ACTIVEMOMA_B1K_DEMO_CAMERA=1): the external camera follows the robot from above, looking into the house with
# the ceilings left out of its picture. Fixed world direction, so turning on the spot does not swing the view.
DEMO_CAMERA_OFFSET = (-2.0, -2.0, 4.2)  # world-frame offset of the camera from the robot base, m
DEMO_CAMERA_FOCAL = 22.0  # mm, against the external camera's 50 mm aperture: about a 97 degree view
DEMO_CAMERA_LAG = 0.25  # share of the gap to the robot the camera closes per video frame
# ACTIVEMOMA_B1K_DEMO_CAMERA=chase: a third-person camera just behind and above the robot's head, turning with the robot
# (eased, so turning on the spot does not whip the view), looking at the floor a little ahead of the base.
DEMO_CHASE_BACK = 1.1  # m behind the base along its heading
DEMO_CHASE_HEIGHT = 1.9  # m above the base
DEMO_CHASE_AHEAD = 1.2  # m ahead of the base: the point the camera looks at
DEMO_CHASE_AIM_HEIGHT = 0.6  # m above the base
DEMO_CHASE_FOCAL = 30.0  # mm, against the 50 mm aperture: about an 80 degree view
DEMO_CHASE_LAG = 0.2  # share of the heading difference the camera turns per video frame
def _prune_state_updates(task) -> None:
    """Have the simulator update per step only the object states the activity's goal needs. OmniGibson updates every
    registered state type every step; heat sources alone were 7% of the trash oracle's wall time (py-spy),
    for a task with no temperatures. Only for goals made of kinematic predicates (inside, ontop, nextto, ...), open
    and toggled_on: those keep the update states they depend on (ToggledOn for toggled_on). Goals with temperatures
    or particles keep every update. ACTIVEMOMA_B1K_ALL_STATE_UPDATES=1 turns this off."""
    from omnigibson.utils.bddl_utils import KINEMATIC_STATES_BDDL, SUPPORTED_PREDICATES

    if os.environ.get("ACTIVEMOMA_B1K_ALL_STATE_UPDATES") == "1" or getattr(task, "activity_conditions", None) is None:
        return
    names: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, str):
            if node in SUPPORTED_PREDICATES:
                names.add(node)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(task.activity_conditions.parsed_goal_conditions)
    if not names or not names <= set(KINEMATIC_STATES_BDDL) | {"open", "toggled_on"}:
        return
    needed, todo = set(), [SUPPORTED_PREDICATES[n].STATE_CLASS for n in names]
    while todo:
        state = todo.pop()
        if state not in needed:
            needed.add(state)
            todo += [*state.get_dependencies(), *state.get_optional_dependencies()]
    before = og.sim.object_state_types_requiring_update
    og.sim.object_state_types_requiring_update = [t for t in before if t in needed]
    dropped = sorted(t.__name__ for t in before if t not in needed)
    print(f"[r1pro_b1k] per-step state updates for goal predicates {sorted(names)}: "
          f"{[t.__name__ for t in og.sim.object_state_types_requiring_update]}; skipped {dropped}")


def _challenge_scene(activity_name: str) -> str | None:
    """The scene the BEHAVIOR challenge runs an activity in (joylo/sampled_task/available_tasks.yaml of the
    BEHAVIOR-1K checkout), e.g. house_single_floor for picking_up_toys; None if the file or task is missing."""
    path = os.path.join(os.path.dirname(og.__file__), "..", "..", "joylo", "sampled_task", "available_tasks.yaml")
    try:
        with open(path) as f:
            return yaml.safe_load(f)[activity_name][0]["scene_model"]
    except (OSError, KeyError, IndexError, TypeError):
        return None


def _no_camera_obs():
    return {}, {}


def quat2yaw(q, degrees=False):
    if isinstance(q, torch.Tensor):
        q = q.tolist()
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n > 0.0:
        x, y, z, w = x/n, y/n, z/n, w/n
    siny_cosp = 2.0 * (w*z + x*y)
    cosy_cosp = 1.0 - 2.0 * (y*y + z*z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(yaw) if degrees else yaw

def get_grasp_poses_for_object_sticky(target_obj, object_obb):
    """
    Obtain a grasp pose for an object from top down, to be used with sticky grasping.
    The grasp pose should be in the world frame.

    Args:
        target_obj (StatefulObject): Object to get a grasp pose for

    Returns:
        list: List of grasp poses.
    """

    bbox_center_world = torch.tensor(object_obb.center)
    bbox_extent_world = torch.tensor(object_obb.extent)

    grasp_center_pos = bbox_center_world + torch.tensor([0, 0, bbox_extent_world[2] / 2])
    towards_object_in_world_frame = bbox_center_world - grasp_center_pos
    towards_object_in_world_frame /= torch.norm(towards_object_in_world_frame)

    # Identity quaternion for top-down grasping (x-forward, y-right, z-down)
    grasp_quat = euler2quat(torch.tensor([0, 0, 0], dtype=torch.float32))

    grasp_pose = (grasp_center_pos, grasp_quat)
    grasp_poses = [grasp_pose]

    return grasp_poses


def _pose_moved(a: torch.Tensor, b: torch.Tensor, dist: float = NAV_STALL_M, turn: float = NAV_STALL_RAD) -> bool:
    """Whether two base poses (x, y, yaw) are at least ``dist`` apart or ``turn`` radians apart in heading."""
    d_yaw = (float(b[2] - a[2]) + math.pi) % (2 * math.pi) - math.pi
    return float(torch.linalg.norm(b[:2] - a[:2])) >= dist or abs(d_yaw) >= turn


class R1ProBehaviourLowLevel(BaseEnv):
    """ 
    Behavior-1K low-level environment.
    """

    def __init__(
        self,
        controller_cfg: str = "r1pro_primitives.yaml",
        privileged: bool = False,
        save_video: bool = False,
        activity_name: str | None = None,
        scene_model: str | None = None,
        bddl_goal: bool = False,
        video_cameras: tuple[str, ...] = ("rgb", "ego", "left_wrist"),
        *args, **kwargs
    ) -> None:
        """``scene_model`` defaults to the challenge's scene for ``activity_name``. With ``bddl_goal`` the reward is
        the activity's BDDL goal (1 when it holds, otherwise the challenge Q-score) for every activity, including
        picking_up_trash and turning_on_radio, whose task rewards are picking up one can / the radio."""
        super().__init__()
        config_filename =  os.path.join(og.example_config_path, controller_cfg)
        self.controller_cfg = yaml.load(open(config_filename, "r"), Loader=yaml.FullLoader)
        if activity_name is not None:
            self.controller_cfg['task']['activity_name'] = activity_name
            # Load all rooms so any task can find its required objects
            self.controller_cfg['scene']['load_room_types'] = None
            scene_model = scene_model or _challenge_scene(activity_name)
        if scene_model is not None:
            self.controller_cfg['scene']['scene_model'] = scene_model
        self.bddl_goal = bddl_goal
        self.task_name = self.controller_cfg['task']['activity_name']
        
        self._step_count = 0
        self._sim_step_count = 0
        # Simulation-step budgets, checked at the start of every step(): the last _step_count the current skill
        # (skills.py) and the current program (tasks/base.py) may reach. Steps rather than wall clock: they
        # do not depend on how many simulators share a GPU, and they are the robot's own time (30 a second). (A
        # SIGALRM was dropped when it landed in an OmniGibson physics callback, so a stuck skill ran on.)
        self.skill_step_limit: int | None = None
        self.program_step_limit: int | None = None
        self.trial_step_limit: int | None = None  # the trial's (episode's) budget, the policy's robot time
        self.limit_hit: str | None = None  # "skill", "program" or "trial": whose budget step() refused a step for
        
        self.cur_observation = None
        self.observation_buffer = deque(maxlen=10)
        
        
        # Load config file
        task_name = self.controller_cfg["task"]['activity_name']
        # Now, get human stats of the task
        task_idx = TASK_NAMES_TO_INDICES[task_name]
        self.human_stats = {
            "length": [],
            "distance_traveled": [],
            "left_eef_displacement": [],
            "right_eef_displacement": [],
        }
        with open(os.path.join(gm.DATA_PATH, "2025-challenge-task-instances", "metadata", "episodes.jsonl"), "r") as f:
            episodes = [json.loads(line) for line in f]
        for episode in episodes:
            if episode["episode_index"] // 1e4 == task_idx:
                for k in self.human_stats.keys():
                    self.human_stats[k].append(episode[k])
        # take a mean
        for k in self.human_stats.keys():
            self.human_stats[k] = sum(self.human_stats[k]) / len(self.human_stats[k])
        
        self.env = og.Environment(configs=self.controller_cfg)
        _prune_state_updates(self.env.task)

        self.robot = self.env.robots[0]
        self.task_relevant_obj = self.env.task.object_scope #keys and values of task relevant objects
        self.object_state_key = self.env.task.low_dim_obs_keys # object state values are in state['task']['low_dim']
        print("Initialized Behavior1KLowLevel environment for task: ", self.task_name)
        
        self.metrics = self.load_metrics()
        
        
        self.controller = StarterSemanticActionPrimitives(self.env, self.env.robots[0], enable_head_tracking=False)
        self.torso_idx_map = {
            "torso_joint1": 6,
            "torso_joint2": 7,
            "torso_joint3": 8,
            "torso_joint4": 9,
        }
        
        self.obs_buffer = {
            'robot': {
                      'ego': [],
                      'left_wrist': [],
                      'right_wrist': [],
                      },
            'external': [],
        }
        self.save_video = save_video
        self._frame_buffer: list[np.ndarray] = []
        self._record_frames = False
        # Video keeps one frame every few control ticks, ACTIVEMOMA_B1K_VIDEO_FPS per second of sim time (default 10):
        # in physics-only pbr mode, rendering the 4 video cameras is most of a tick's cost.
        tick_hz = float(self.env.env_config.get("action_frequency", 30))
        self._video_stride = max(1, round(tick_hz / float(os.environ.get("ACTIVEMOMA_B1K_VIDEO_FPS", 10))))
        self.video_fps = tick_hz / self._video_stride
        # Cameras recorded for the trial videos, of rgb (external), ego, left_wrist and right_wrist. The skills use the
        # left arm only, so the right wrist is left out by default: each camera costs about 5 ms per frame.
        self.video_cameras = tuple(video_cameras)
        self._ticks_since_frame = 0
        self.step_num = 0
    
    def load_metrics(self) -> List[MetricBase]:
        """
        Load agent and task metrics.
        """
        return [AgentMetric(self.human_stats), TaskMetric(self.human_stats)]
    
    def load_task_instance(self, instance_id: int, test_hidden: bool = False) -> None:
        """
        Loads the configuration for a specific task instance.

        Args:
            instance_id (int): The ID of the task instance to load.
            test_hidden (bool): [Interal use only] Whether to load the hidden test instance.
        """
        self.env.reset()
        scene_model = self.env.task.scene_name
        tro_filename = self.env.task.get_cached_activity_scene_filename(
            scene_model=scene_model,
            activity_name=self.env.task.activity_name,
            activity_definition_id=self.env.task.activity_definition_id,
            activity_instance_id=instance_id,
        )
        if test_hidden:
            tro_file_path = os.path.join(
                gm.DATA_PATH,
                "2025-challenge-test-instances",
                self.env.task.activity_name,
                f"{tro_filename}-tro_state.json",
            )
        else:
            tro_file_path = os.path.join(
                get_task_instance_path(scene_model),
                f"json/{scene_model}_task_{self.env.task.activity_name}_instances/{tro_filename}-tro_state.json",
            )
            
        with open(tro_file_path, "r") as f:
            tro_state = recursively_convert_to_torch(json.load(f))
        for tro_key, tro_state in tro_state.items():
            if tro_key == "robot_poses":
                presampled_robot_poses = tro_state
                robot_pos = presampled_robot_poses[self.robot.model_name][0]["position"]
                robot_quat = presampled_robot_poses[self.robot.model_name][0]["orientation"]
                self.robot.set_position_orientation(robot_pos, robot_quat)
                # Write robot poses to scene metadata
                self.env.scene.write_task_metadata(key=tro_key, data=tro_state)
            else:
                self.env.task.object_scope[tro_key].load_state(tro_state, serialized=False)

        # Try to ensure that all task-relevant objects are stable
        # They should already be stable from the sampled instance, but there is some issue where loading the state
        # causes some jitter (maybe for small mass / thin objects?)
        for _ in range(25):
            og.sim.step_physics()
            for entity in self.env.task.object_scope.values():
                if not entity.is_system and entity.exists:
                    entity.keep_still()

        self.env.scene.update_initial_file()
        self.env.scene.reset()
        for _ in range(5):
            og.sim.render()
        self.env.reset()
    
        
    def reset(
        self,
        seed: int = None,
        options: dict[str, Any] = None,
        *args, **kwargs
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step_count = 0
        self._sim_step_count = 0
        self._resets = getattr(self, "_resets", 0) + 1  # episode number, for caches keyed on the simulation state
        self._demo_aim = None  # the demo camera starts over at the robot
        self.obs_buffer = {
            'robot': {
                      'ego': [],
                      'left_wrist': [],
                      'right_wrist': [],
                      },
            'external': [],
        }
        
        for arm_name in self.robot.gripper_control_idx.keys():
            grpiper_control_idx = self.robot.gripper_control_idx[arm_name]
            self.robot.set_joint_positions(torch.ones_like(grpiper_control_idx), indices=grpiper_control_idx, normalized=True)
        self.robot.keep_still()
        
        for _ in range(5):
            og.sim.step()
        
        self.env.reset()
        
        info = {
            "task_prompt": f"Complete the task: {self.task_name}"
        }
        if self.task_name == "turning_on_radio":
            self.initial_radio_pose = self.get_object_state("radio")[0].clone()
        if 'trash' in self.task_name:
            self.initial_trash_pose = self.get_object_state("can__of__soda.n.01_3")[0].clone()
            
        obs = self.get_observation()
        
        if options is not None and 'trial' in options:
            self.load_task_instance(int(options['trial']))
        elif seed is not None:
            self.load_task_instance(int(seed))
        else:
            self.load_task_instance(0)
            
        if self.bddl_goal:
            self._refresh_contacts()  # TaskMetric records which goal predicates already hold
        for metric in self.metrics:
            metric.start_callback(self.env)
            
        self.step_num = 0
        
        return obs, info

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Low-level step - not typically called directly in code execution mode."""
        for scope, limit in (("skill", self.skill_step_limit), ("program", self.program_step_limit),
                             ("trial", self.trial_step_limit)):
            if limit is not None and self._step_count >= limit:
                self.limit_hit = scope
                raise SimStepLimit(f"the {scope} has used up its simulation steps")
        self._step_count += 1
        # This is a fallback; normally the R1 Pro APIs' methods are used
        if self.save_video:  # the per-step buffers below read the cameras from this step's observation
            obs, reward, terminated, truncated, info = self.env.step(action)
        else:
            # Primitives call step() once per control tick and read images only through get_observation(),
            # so the step's own observation skips the cameras (rendering them was most of a physics-only step).
            with self._cameras_off():
                obs, reward, terminated, truncated, info = self.env.step(action)
        self.cur_observation = obs
        success = info['done']['success']
        obs_keys = list(obs.keys())
        robot_key = [key for key in obs_keys if 'robot' in key][0]
        if self.save_video:
            self.obs_buffer['robot']['ego'].append(obs[f'{robot_key}'][f'{robot_key}:zed_link:Camera:0']['rgb'][:,:,:3])
            self.obs_buffer['robot']['left_wrist'].append(obs[f'{robot_key}'][f'{robot_key}:left_realsense_link:Camera:0']['rgb'][:,:,:3])
            self.obs_buffer['robot']['right_wrist'].append(obs[f'{robot_key}'][f'{robot_key}:right_realsense_link:Camera:0']['rgb'][:,:,:3])
            self.obs_buffer['external'].append(self.env.external_sensors['external_camera'].get_obs()[0]['rgb'][:,:,:3])

        self._record_frame(tick=True)

        for metric in self.metrics:
            metric.step_callback(self.env)
        return obs, reward, terminated, truncated, info
    
    
    def render(self, mode: str = "rgb_array") -> np.ndarray:  # type: ignore[override]
        if mode != "rgb_array":
            raise ValueError("Only rgb_array render mode is supported")
        obs = self.get_observation()
        robot_key = [key for key in obs.keys() if 'robot' in key][0]
        frame = obs[f'{robot_key}'][f'{robot_key}:zed_link:Camera:0']['rgb'][:,:,:3]
        return frame.cpu().numpy()
    
    def pick_up_radio_reward(self) -> float:
        """
        Compute the reward for picking up the radio.
        """
        table_obj = self.env.scene.object_registry("name", "coffee_table_koagbh_0")
        table_pose, table_quat = table_obj.get_position_orientation()
        table_height = table_pose[-1]
        grasp_obj = self.env.scene.object_registry("name", "radio_89")
        radio_pos, radio_quat = grasp_obj.get_position_orientation()
        if self.controller._get_obj_in_hand() == grasp_obj and radio_pos[2] > self.initial_radio_pose[2] + 0.005:
            reward = 1
        else:
            reward = 0
        
        return reward
    
    def pick_up_trash_reward(self) -> float:
        """
        Compute the reward for picking up the trash.
        """
        trash_obj = self.env.scene.object_registry("name", "can_of_soda_113")
        trash_pose, trash_quat = trash_obj.get_position_orientation()
        if self.controller._get_obj_in_hand() == trash_obj and trash_pose[2] > self.initial_trash_pose[2] + 0.005:
            reward = 1
        else:
            reward = 0
        
        return reward
    
    def compute_reward(self) -> float:
        """
        Compute the reward for the current state.
        Args:
            None.
        Returns:
            Reward for the current state.
        """
        if self.task_name == "turning_on_radio" and not self.bddl_goal:
            return self.pick_up_radio_reward()
        if 'trash' in self.task_name and not self.bddl_goal:
            return self.pick_up_trash_reward()
        if self.bddl_goal:
            # The challenge Q-score from TaskMetric alone: the other metrics' results (AgentMetric's distances,
            # TaskMetric's normalised time) fail when the program stopped before a single control step.
            if self.task_completed():  # refreshes the contacts the predicates read
                return 1.0
            task_metric = next(m for m in self.metrics if isinstance(m, TaskMetric))
            task_metric.end_callback(self.env)
            return float(task_metric.final_q_score)

        for metric in self.metrics:
            metric.end_callback(self.env)
        metrics = {}
        for metric in self.metrics:
            metrics.update(metric.gather_results())
            
        if self.task_completed():
            return 1
        else:
            return metrics['q_score']['final']

    def get_object_state(self, object_name: str) -> dict[str, Any]:
        """
        Get the state of an object in the environment.
        Args:
            object_name: Name of the object to get the state of. Must be in self.task_relevant_obj.
        Returns:
            State of the object.
        """
        object_instance = None
        for key, value in self.task_relevant_obj.items():
            if object_name in key:
                object_instance = value
                break
        if object_instance is None:
            raise ValueError(f"Object {object_name} is not in the task relevant objects.")
        object_state = object_instance.get_position_orientation()
        return object_state
    
    def get_observation(self) -> dict[str, Any]:
        """
        Get the observation of the environment.
        Returns:
            Observation of the environment.
            obs:
                - task:
                    - low_dim: A list of object state with the keys in self.object_state_key.
                - robot_wjqjxx:
                    - robot_wjqjxx:left_realsense_link:Camera:0:
                        - rgb: RGB image of the camera.
                        - depth: Depth image of the camera.
                    - robot_wjqjxx:right_realsense_link:Camera:0:
                        - rgb: RGB image of the camera.
                        - depth: Depth image of the camera.
                    - robot_wjqjxx:zed_link:Camera:0:
                        - rgb: RGB image of the camera.
                        - depth: Depth image of the camera.
                    - proprio: 68

        """
        key = (getattr(self, "_resets", 0), self._step_count)
        cached = getattr(self, "_obs_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        # Only the head camera: the skills and the control API read it alone (wrist and external views are for
        # videos, rendered separately), and the four cameras with segmentation took ~110 ms. Kept until the next
        # control tick, as the skills read it several times per look; treat the returned dict as read-only.
        with self._one_state(), self._cameras_off(keep=(f"{self.robot.name}:zed_link:Camera:0",)):
            obs, info = self.env.get_obs()
        self._obs_cache = (key, obs)
        return obs
    
    
    def update_torso(self, torso_joint_name: str, angle: float, max_steps=50):
        torso_joint = self.controller.robot.joints[torso_joint_name]
        torso_idx = self.torso_idx_map[torso_joint_name]
        
        target_joint_positions = self.robot.get_joint_positions().clone()
        target_joint_positions[torso_idx] = angle
        success = self._move_to_joint_positions(target_joint_positions, max_steps)
        return success

    
    def _navigate_to_pose(self, pose_2d, max_steps: int | None = None, stall_steps: int | None = None):
        """
        Navigate to a pose in the environment.
        Args:
            pose: Pose to navigate to, xy and yaw in world frame.
            max_steps: Give up (fail) after this many simulation steps; None: no limit.
            stall_steps: Give up when the base has neither moved NAV_STALL_M nor turned NAV_STALL_RAD over this
                many steps, unless it is at the goal by then (success); None: no check. A base that keeps moving,
                however slowly along a long path, goes on.
        Returns:
            success: Whether the pose was navigated to successfully.
        """
        goal = torch.as_tensor(pose_2d, dtype=torch.float32)
        try:
            ctrl_gen = self.controller._navigate_to_pose(pose_2d) #, ignore_all_obstacles=True, skip_obstacle_update=True)
            ref, ref_n = None, 0
            for n, a in enumerate(ctrl_gen):
                if max_steps is not None and n >= max_steps:
                    print(f"Navigate to pose failed: gave up after {max_steps} steps")
                    return False
                if stall_steps is not None:
                    pose = self._base_pose_2d()
                    if ref is None or _pose_moved(ref, pose):
                        ref, ref_n = pose, n
                    elif n - ref_n >= stall_steps:
                        reached = not _pose_moved(goal, pose, NAV_GOAL_M, NAV_GOAL_RAD)
                        print(f"Navigate to pose {'ended at the goal' if reached else 'failed: the base stalled'} "
                              f"after {n} steps ({stall_steps} without moving)")
                        return reached
                _ = self.step(a)
        except TimeoutError:
            raise
        except Exception as e:
            print("Navigate to pose failed:", e)
            return False
        return True


    def _base_pose_2d(self) -> torch.Tensor:
        """(x, y, yaw) of the robot's base in the world frame."""
        pos, quat = self.robot.get_position_orientation()
        return torch.tensor([float(pos[0]), float(pos[1]), quat2yaw(quat)], dtype=torch.float32)

    def _open_close_gripper(self, arm=0, max_steps=250, open=True):
        """
        Open the gripper in the environment.
        Args:
            None.
        Returns:
            None.
        """
        self.controller.overwrite_arm(arm)
        target_joint_positions = self.controller._get_joint_position_with_fingers_at_limit("upper" if open else "lower")
        if open:
            # All the way open: fingers stopped a few millimetres short still count as closing for assisted grasping
            # (any command below the upper limit does), and caught the object they had just released.
            self._drive_joints(target_joint_positions, max_steps, tol=1e-3)
            # Reaching an angle is not the same as issuing a release command.
            # A wide held object can leave both fingers within JOINT_TOL of fully
            # open, so _drive_joints takes zero steps. Hold the exact open target
            # through the assisted-grasp release window, even in that case.
            self._settle_robot(hold=target_joint_positions)
            return
        # Closing: keep pressing until assisted grasping has taken hold of an object (plus a few ticks), or the fingers
        # are shut on nothing. Fingers that merely rest against an object, as when they stop at the first touch, do not
        # keep the contact that assisted grasping needs, and the object stays behind when the arm lifts.
        side = self.robot.arm_names[arm]
        fingers = (target_joint_positions - self.robot.get_joint_positions()).abs() > JOINT_TOL
        action = self.robot.q_to_action(holonomic_base_command_in_world_frame(self.robot, target_joint_positions))
        held_for = 0
        for _ in range(max_steps):
            self.step(action)
            if self.robot._ag_obj_in_hand[side] is not None:
                held_for += 1
                if held_for >= 5:
                    break
            elif bool(((self.robot.get_joint_positions() - target_joint_positions).abs()[fingers] <= JOINT_TOL).all()):
                break
            
    def _execute_motion_plan(self, q_traj):
        """
        Execute a motion plan in the environment.
        Args:
            q_traj: Joint trajectory to execute.
        Returns:
            None.
        """
        for a in self.controller._execute_motion_plan(q_traj):
            self.step(a)
            
    def _settle_robot(self, min_steps: int = SETTLE_MIN_STEPS, hold=None):
        """Hold the joints at ``hold`` (by default where they are now) until the robot is still: the base slower than
        0.01 m/s (OmniGibson's test) and every joint slower than SETTLE_JOINT_VEL, after at least ``min_steps`` control
        ticks and at most SETTLE_MAX_STEPS. OmniGibson's own settle (controller._settle_robot) always holds 50 ticks
        first, and it commands the joints' current positions anew every tick, so joints under load (the torso, an arm)
        sink a little each tick: 0.06 rad of torso over one settle, centimetres at the hand."""
        q = self.robot.get_joint_positions() if hold is None else torch.as_tensor(hold)
        action = self.controller._postprocess_action(
            self.robot.q_to_action(holonomic_base_command_in_world_frame(self.robot, q)))
        for i in range(max(int(min_steps), SETTLE_MAX_STEPS)):
            self.step(action)
            if i + 1 >= min_steps and self._still():
                break

    def _still(self) -> bool:
        return (float(torch.norm(self.robot.get_linear_velocity())) < 0.01
                and float(self.robot.get_joint_velocities().abs().max()) < SETTLE_JOINT_VEL)

    def _drive_joints(self, target_joint_positions, max_steps: int, tol: float = JOINT_TOL, speed=None) -> bool:
        """Command target joint positions, ramped at ``speed`` rad/s (MAX_JOINT_SPEED by default), until the joints
        the move changes are within ``tol`` of their targets or have stopped short of them (no more than STALL_TOL per
        tick for STALL_TICKS ticks), at most ``max_steps`` ticks after the ramp. The other joints are held where they
        are. Returns whether the moved joints reached their targets."""
        target = torch.as_tensor(target_joint_positions)
        start = self.robot.get_joint_positions().to(target.dtype)
        moving = (target - start).abs() > JOINT_TOL
        if not bool(moving.any()):
            return True
        tick_hz = float(self.env.env_config.get("action_frequency", 30))
        ramp = max(1, math.ceil(float((target - start).abs()[moving].max()) * tick_hz / (speed or MAX_JOINT_SPEED)))
        prev, stalled = start, 0
        # max_steps ticks after the ramp, as documented: with range(max(max_steps, ramp)) a move whose ramp was as long
        # as max_steps or longer (a torso straightening 1.1 rad at 0.5 rad/s: 66 ticks, against _torso's 50) got none,
        # and a joint still a little behind its ramped command was reported as stopped short ("posture: torso did not
        # reach upright", 325 calls in the three-can runs).
        for i in range(ramp + max_steps):
            q = start + (target - start) * min(1.0, (i + 1) / ramp)  # command ramped to the target, then held there
            self.step(self.robot.q_to_action(holonomic_base_command_in_world_frame(self.robot, q)))
            if i + 1 < ramp:
                prev = self.robot.get_joint_positions().to(target.dtype)
                continue
            cur = self.robot.get_joint_positions().to(target.dtype)
            if bool(((cur - target).abs()[moving] <= tol).all()):
                return True
            stalled = stalled + 1 if float((cur - prev).abs()[moving].max()) < STALL_TOL else 0
            if stalled >= STALL_TICKS:
                break
            prev = cur
        return False
            
    def check_object_in_hand(self, arm=0):
        """
        Execute the grasp in the environment without reaching.
        Args:
            obj_name: Name of the object to grasp.
        Returns:
            success: Whether the grasp was successful.
        """
        self._settle_robot()
        self.controller.overwrite_arm(arm)
        obj_in_hand = self.controller._get_obj_in_hand()
        if obj_in_hand is None:
            print("Grasp completed, but no object detected in hand after executing grasp")
            return False

        print("Done with grasp")
        return True

    
    def _sample_grasp_pose(self, obj_name: str, object_obb) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object in the environment.
        """
        obj = self.env.scene.object_registry("name", obj_name)
        grasp_poses = get_grasp_poses_for_object_sticky(obj, object_obb)
        grasp_pos, grasp_quat = random.choice(grasp_poses)

        # Identity quaternion for top-down grasping (x-forward, y-right, z-down)
        approach_dir = quat2mat(grasp_quat) @ torch.tensor([0.0, 0.0, -1.0])

        avg_finger_offset = torch.mean(
            torch.tensor([length for length in self.controller.robot.eef_to_fingertip_lengths[self.controller.arm].values()])
        )
        pregrasp_offset = avg_finger_offset + 0.25

        pregrasp_pos = grasp_pos - approach_dir * pregrasp_offset

        # The sampled grasp pose is robot-agnostic
        # We need to multiply by the quaternion of the robot's eef frame of top-down grasping (x-forward, y-right, z-down)
        grasp_quat = quat_multiply(grasp_quat, torch.tensor([1.0, 0.0, 0.0, 0.0]))

        pregrasp_pose = (pregrasp_pos, grasp_quat)
        grasp_pose = (grasp_pos, grasp_quat)

        return pregrasp_pose, grasp_pose

    def _move_hand(self, target_pose, arm=0, ignore_objects=None, motion_constraint=None, attached_obj_scale=None, ignore_all_obstacles=False, ik_only=False, ik_world_collision_check=True, skip_obstacle_update=False):
        """
        Move the hand to a target pose in the environment.
        Args:
            target_pose: Target pose to move the hand to.
        Returns:
            None.
        """
        self.controller.overwrite_arm(arm)
        try:
            ctrl_gen = self.controller._move_hand(target_pose, ignore_objects=ignore_objects, motion_constraint=motion_constraint, attached_obj_scale=attached_obj_scale, ignore_all_obstacles=ignore_all_obstacles, ik_only=ik_only, ik_world_collision_check=ik_world_collision_check, skip_obstacle_update=skip_obstacle_update)
            for a in ctrl_gen:
                _ = self.step(a)
            success = True
        except TimeoutError:
            raise
        except Exception as e:
            print("Move hand failed:", e)
            success = False
        return success
    
    def _move_to_joint_positions(self, target_joint_positions, max_steps=20, settle_steps=10, speed=None):
        """
        Move the robot to target joint positions, then settle for at least ``settle_steps`` control ticks.
        Only the joints the move changes are checked, and joints that stop short of their targets (an arm sagging
        under a load) end the move; a move that changes nothing takes no ticks. (The original version compared every
        joint and settled every ``settle_steps`` ticks on the way.)
        Args:
            target_joint_positions: Target joint positions to move the robot to.
            speed: Joint speed of the ramped command in rad/s (MAX_JOINT_SPEED by default).
        Returns:
            success: Whether the moved joints reached their targets.
        """
        target = torch.as_tensor(target_joint_positions)
        if not bool(((self.robot.get_joint_positions().to(target.dtype) - target).abs() > JOINT_TOL).any()):
            return True
        reached = self._drive_joints(target, max_steps, speed=speed)
        self._settle_robot(min_steps=settle_steps, hold=target if reached else None)
        return reached

    def _lift_arm(self, arm=0):
        """
        Lift the arm in the environment.
        Args:
            None.
        Returns:
            None.
        """
        cur_joint_positions = self.get_joint_positions()
        target_joint_positions = cur_joint_positions.clone()
        if arm == 0:
            target_joint_positions[10] -= 0.4
        elif arm == 1:
            target_joint_positions[11] -= 0.4
            
        self._drive_joints(target_joint_positions, 20)

    def get_joint_positions(self) -> np.ndarray:
        """
        Get the joint positions of the robot.
        Returns:
            env.robot.joints.keys()
            dict_keys(['base_footprint_x_joint', 'base_footprint_y_joint', 'base_footprint_z_joint', 'base_footprint_rx_joint', 'base_footprint_ry_joint', 'base_footprint_rz_joint', 'torso_joint1', 'torso_joint2', 'torso_joint3', 'torso_joint4', 'left_arm_joint1', 'right_arm_joint1', 'left_arm_joint2', 'right_arm_joint2', 'left_arm_joint3', 'right_arm_joint3', 'left_arm_joint4', 'right_arm_joint4', 'left_arm_joint5', 'right_arm_joint5', 'left_arm_joint6', 'right_arm_joint6', 'left_arm_joint7', 'right_arm_joint7', 'left_gripper_finger_joint1', 'left_gripper_finger_joint2', 'right_gripper_finger_joint1', 'right_gripper_finger_joint2'])
        """
        return self.env.robots[0].get_joint_positions()
    
    
    def get_robot_eef_pose(self, arm=0) -> dict[str, Any]:
        """
        Get the end-effector pose of the robot.
        Args:
            arm: Arm to get the end-effector pose of.
        Returns:
            End-effector pose of the robot.
        """
        arm = self.robot.arm_names[arm]
        return self.robot.get_eef_pose(arm=arm)
    
    def gripper_contacts(self, arm: int = 0) -> list[str]:
        """Names of the movable objects (not the robot, not fixed furniture) touching the arm's fingers: the
        finger force sensing a real gripper has, to tell an object still hanging on the hand."""
        from omnigibson.utils.sim_utils import prim_paths_to_rigid_prims

        arm_name = self.robot.arm_names[arm]
        bodies = set()
        for link in self.robot.finger_links[arm_name]:
            for contact in link.contact_list():
                bodies.update((contact.body0, contact.body1))
        bodies = {b for b in bodies if not b.startswith(self.robot.prim_path)}
        return sorted({obj.name for obj, _ in prim_paths_to_rigid_prims(bodies, self.env.scene)
                       if obj is not self.robot and not getattr(obj, "fixed_base", False)})

    def _refresh_contacts(self) -> None:
        """Wake the task's objects for two physics steps so that PhysX reports their contacts again. Touching and
        OnTop read contacts, which PhysX reports only for awake bodies; an object put down at rest (a loaded
        instance, a placed shoe) can be asleep without its contacts ever reported."""
        if not b1k_h100.requested():
            return  # Isaac's own contact sensor keeps them
        for entity in self.env.task.object_scope.values():
            if entity is None or getattr(entity, "is_system", False) or not entity.exists:
                continue
            for link in getattr(entity, "links", {}).values():
                with contextlib.suppress(Exception):  # fixed links (floors) have nothing to wake
                    link.wake()
        for _ in range(2):
            og.sim.step_physics()
        self._obs_cache = None  # physics moved on without a control tick

    # The house's room map (OmniGibson's room segmentation and traversability maps), for driving between rooms.

    def rooms(self) -> list[str]:
        """Room instances of the house, e.g. ["bathroom_0", "kitchen_0", "living_room_0"]."""
        return sorted(self.env.scene.seg_map.room_ins_name_to_ins_id)

    def room_of(self, xy) -> str | None:
        """Room instance containing a world xy point, or None (wall, doorway or outside)."""
        xy = torch.as_tensor(np.asarray(xy, dtype=np.float32)[:2])
        return self.env.scene.seg_map.get_room_instance_by_point(xy)

    def _room_cells(self, room: str, clearance_m: float = 0.3) -> tuple[np.ndarray, np.ndarray] | None:
        """World xy of the free cells inside ``room`` connected to the robot's (traversability map with furniture,
        eroded by the robot's radius), keeping those with ``clearance_m`` more room around them (an arm held out
        to the side) if any; and the room's centre."""
        import cv2

        trav, seg = self.env.scene.trav_map, self.env.scene.seg_map
        if room not in seg.room_ins_name_to_ins_id:
            return None
        free = trav._erode_trav_map(torch.clone(trav.floor_map[0]), robot=self.robot).cpu().numpy() > 0
        _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        cells = np.argwhere(free)
        if not len(cells):
            return None
        robot_cell = trav.world_to_map(self.robot.get_position_orientation()[0][:2].float()).cpu().numpy()
        nearest = cells[np.argmin(np.linalg.norm(cells - robot_cell, axis=1))]  # the robot's cell may be eroded
        cells = np.argwhere(labels == labels[nearest[0], nearest[1]])
        world = trav.map_to_world(torch.as_tensor(cells, dtype=torch.float32)).cpu().numpy()
        rooms = seg.room_ins_map.cpu().numpy()
        # seg.world_to_map flips every axis of a batch, i.e. it also reverses the order of the points.
        idx = torch.flip(torch.as_tensor(world, dtype=torch.float32) / seg.map_resolution + seg.map_size / 2.0,
                         dims=(1,)).int().cpu().numpy()
        inside = (idx >= 0).all(axis=1) & (idx[:, 0] < rooms.shape[0]) & (idx[:, 1] < rooms.shape[1])
        in_room = np.zeros(len(world), dtype=bool)
        ins = seg.room_ins_name_to_ins_id[room]
        in_room[inside] = rooms[idx[inside, 0], idx[inside, 1]] == ins
        if not in_room.any():
            return None
        centre = seg.map_to_world(torch.as_tensor(np.argwhere(rooms == ins).mean(axis=0),
                                                  dtype=torch.float32)).cpu().numpy()
        clearance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * trav.map_resolution
        roomy = in_room & (clearance[cells[:, 0], cells[:, 1]] >= clearance_m)
        return (world[roomy] if roomy.any() else world[in_room]), centre

    def room_goal(self, room: str, clearance_m: float = 0.3) -> np.ndarray | None:
        """A base position inside ``room`` that the robot can drive to: the free cell nearest the room's centre."""
        found = self._room_cells(room, clearance_m)
        if found is None:
            return None
        cells, centre = found
        return cells[np.argmin(np.linalg.norm(cells - centre, axis=1))]

    def room_viewpoints(self, room: str, spacing_m: float = 4.0, max_points: int = 10) -> list[np.ndarray]:
        """Spread-out base positions inside ``room`` to look around from when searching it: farthest-point samples
        of its free cells at least ``spacing_m`` apart (an object a few metres away can still be recognised), at
        most ``max_points``, ordered as a greedy tour from the robot."""
        found = self._room_cells(room)
        if found is None:
            return []
        cells, _ = found
        robot_xy = self.robot.get_position_orientation()[0][:2].cpu().numpy()
        chosen = [cells[np.argmin(np.linalg.norm(cells - robot_xy, axis=1))]]
        gap = np.linalg.norm(cells - chosen[0], axis=1)
        while len(chosen) < max_points and gap.max() >= spacing_m:
            chosen.append(cells[np.argmax(gap)])
            gap = np.minimum(gap, np.linalg.norm(cells - chosen[-1], axis=1))
        tour, here, rest = [], robot_xy, chosen
        while rest:
            k = int(np.argmin([np.linalg.norm(p - here) for p in rest]))
            here = rest.pop(k)
            tour.append(here)
        return tour

    def task_completed(self) -> bool:
        """Check if task is completed."""
        if self.bddl_goal:
            # Evaluated directly: stepping a zero action (below) would also command the arm joints to zero.
            from bddl.activity import evaluate_goal_conditions

            self._refresh_contacts()
            success, _ = evaluate_goal_conditions(self.env.task.activity_goal_conditions)
        elif self.task_name == "turning_on_radio":
            success = self.pick_up_radio_reward() == 1
        elif 'trash' in self.task_name:
            success = self.pick_up_trash_reward() == 1
        else:
            action = np.zeros_like(self.robot.action_space.sample())
            obs, reward, terminated, truncated, info = self.env.step(action)
            success = info['done']['success']
        return success
    
    def enable_video_capture(self, enabled: bool = True, *, clear: bool = True) -> None:
        self._record_frames = enabled
        if clear:
            self._frame_buffer.clear()
        if enabled:
            self._record_frame()

    def get_video_frames(self, *, clear: bool = False) -> list[np.ndarray]:
        if len(self._frame_buffer) == 0:
            self._record_frame()
        keys = list(self._frame_buffer[0].keys())
        frames = {key: [frame[key].copy() for frame in self._frame_buffer] for key in keys}
        if clear:
            self._frame_buffer.clear()
        return frames
    
    @contextlib.contextmanager
    def _cameras_off(self, keep: tuple[str, ...] = ()):
        """Have the robot and external cameras return empty observations for the duration, except the sensors named
        in ``keep``. (sensor.enabled = False does not work: OmniGibson's disabled sensors return one value where callers
        unpack two.)"""
        sensors = [s for s in self.robot.sensors.values() if isinstance(s, VisionSensor)]
        sensors += [s for s in self.env.external_sensors.values() if isinstance(s, VisionSensor)]
        sensors = [s for s in sensors if s.name not in keep]
        for s in sensors:
            s.get_obs = _no_camera_obs  # instance attribute, shadows the class method
        try:
            yield
        finally:
            for s in sensors:
                s.__dict__.pop("get_obs", None)

    @staticmethod
    def _rgb(sensor, hide=None) -> torch.Tensor:
        """One camera's RGBA frame for video. In physics-only mode only the rgb modality is rasterised, not depth or
        segmentation (whose instance remapping costs more than the rendering itself); ACTIVEMOMA_NVD_VIDEO_SHADING=basic
        renders video frames with the cheap basic shading while observations keep ACTIVEMOMA_NVD_SHADING."""
        if b1k_h100.requested():
            from activemoma.envs.simulators.b1k_h100.renderer import StageRenderer

            shading = os.environ.get("ACTIVEMOMA_NVD_VIDEO_SHADING") or None
            return StageRenderer.get().render(sensor, ["rgb"], shading=shading, hide=hide)["rgb"]
        return sensor.get_obs()[0]["rgb"]

    def _record_frame(self, *, tick: bool = False) -> None:
        """Append a frame of the video cameras; of the control ticks (``tick``) only every _video_stride-th."""
        if not self._record_frames:
            return
        if tick:
            self._ticks_since_frame += 1
            if self._ticks_since_frame < self._video_stride:
                return
        self._ticks_since_frame = 0
        name = self.robot.name
        cameras = {
            "rgb": self.env.external_sensors["external_camera"],
            "ego": self.robot.sensors[f"{name}:zed_link:Camera:0"],
            "left_wrist": self.robot.sensors[f"{name}:left_realsense_link:Camera:0"],
            "right_wrist": self.robot.sensors[f"{name}:right_realsense_link:Camera:0"],
        }
        mode = os.environ.get("ACTIVEMOMA_B1K_DEMO_CAMERA")
        demo = mode in ("1", "chase")
        if mode == "chase":
            self._aim_chase_camera(cameras["rgb"])
        elif demo:
            self._aim_demo_camera(cameras["rgb"])
        with self._one_state():
            frame = {key: self._rgb(s, hide=("ceilings",) if demo and key == "rgb" else None)[:, :, :3]
                     .detach().cpu().numpy().copy() for key, s in cameras.items() if key in self.video_cameras}
        self._frame_buffer.append(frame)

    def snapshot(self, cameras: tuple[str, ...] = ("ego", "left_wrist")) -> dict[str, np.ndarray]:
        """RGB images (H x W x 3, uint8) of the named cameras now: ego (head), left_wrist, right_wrist or rgb
        (external). For failure reports and diagnostics; independent of video recording."""
        name = self.robot.name
        sensors = {
            "rgb": self.env.external_sensors["external_camera"],
            "ego": self.robot.sensors[f"{name}:zed_link:Camera:0"],
            "left_wrist": self.robot.sensors[f"{name}:left_realsense_link:Camera:0"],
            "right_wrist": self.robot.sensors[f"{name}:right_realsense_link:Camera:0"],
        }
        with self._one_state():
            frames = {key: self._rgb(sensors[key])[:, :, :3] for key in cameras}
        out = {}
        for key, frame in frames.items():
            arr = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255 if arr.max() <= 1.0 else np.clip(arr, 0, 255)).astype(np.uint8)
            out[key] = arr.copy()
        return out

    def _aim_demo_camera(self, cam) -> None:
        """Move the external camera to follow the robot from above (DEMO_CAMERA_OFFSET), easing towards it."""
        import omnigibson.utils.transform_utils as T

        base = self.robot.get_position_orientation()[0].float()
        target = base + torch.tensor([0.0, 0.0, 0.6])
        aim = getattr(self, "_demo_aim", None)
        aim = target if aim is None else aim + (target - aim) * DEMO_CAMERA_LAG
        self._demo_aim = aim
        eye = aim + torch.tensor(DEMO_CAMERA_OFFSET, dtype=torch.float32)
        fwd = (aim - eye) / torch.norm(aim - eye)
        right = torch.linalg.cross(fwd, torch.tensor([0.0, 0.0, 1.0]))
        right = right / torch.norm(right)
        up = torch.linalg.cross(right, fwd)
        cam.focal_length = DEMO_CAMERA_FOCAL
        cam.set_position_orientation(eye, T.mat2quat(torch.stack([right, up, -fwd], dim=1)))  # USD camera looks down -z

    def _aim_chase_camera(self, cam) -> None:
        """Move the external camera behind and above the robot's head (DEMO_CHASE_*), turning with it."""
        import omnigibson.utils.transform_utils as T

        base, quat = self.robot.get_position_orientation()
        base = base.float()
        rot = T.quat2mat(quat).float()
        heading = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        eased = getattr(self, "_chase_heading", None)
        if eased is not None:
            turn = (heading - eased + math.pi) % (2 * math.pi) - math.pi
            heading = eased + turn * DEMO_CHASE_LAG
        self._chase_heading = heading
        ahead = torch.tensor([math.cos(heading), math.sin(heading), 0.0])
        eye = base - ahead * DEMO_CHASE_BACK + torch.tensor([0.0, 0.0, DEMO_CHASE_HEIGHT])
        aim = base + ahead * DEMO_CHASE_AHEAD + torch.tensor([0.0, 0.0, DEMO_CHASE_AIM_HEIGHT])
        fwd = (aim - eye) / torch.norm(aim - eye)
        right = torch.linalg.cross(fwd, torch.tensor([0.0, 0.0, 1.0]))
        right = right / torch.norm(right)
        up = torch.linalg.cross(right, fwd)
        cam.focal_length = DEMO_CHASE_FOCAL
        cam.set_position_orientation(eye, T.mat2quat(torch.stack([right, up, -fwd], dim=1)))  # USD camera looks down -z

    def _one_state(self):
        """Context for rendering several cameras of the current simulation state (physics-only mode: the renderer
        reads the links' poses once)."""
        if b1k_h100.requested():
            from activemoma.envs.simulators.b1k_h100.renderer import StageRenderer

            return StageRenderer.get().synced_once()
        return contextlib.nullcontext()
    
__all__ = ["R1ProBehaviourLowLevel"]


def backproject_depth(mask, depth, K, T_world_cam):
    # VisionSensor depth maps follow the OpenGL camera frame (camera looks down its -Z, +X right, +Y up; image v axis is downward
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]

    vs, us = np.nonzero(mask)          # row v, col u
    d = depth[vs, us]
    xs = (us - cx) * d / fx
    ys = -(vs - cy) * d / fy  # image y-down -> camera Y-up
    zs = -d                   # camera looks along -Z

    pts_cam = np.stack([xs, ys, zs, np.ones_like(zs)], axis=1)  # N×4
    pts_world = (T_world_cam @ pts_cam.T).T[:, :3]              # N×3
    return pts_world


def closest_point_on_segment(p, a, b):
    # p, a, b are 2D
    ab = b - a
    t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-8)
    t = np.clip(t, 0.0, 1.0)
    return a + t * ab
    

def get_navigation_pose(P_table, P_radio):
    radio_center = np.median(P_radio, axis=0)   # (3,)

    P_table_xy = P_table[:, :2]   # drop z
    #remove nan values
    hull = ConvexHull(P_table_xy)
    table_polygon = P_table_xy[hull.vertices]   # (M,2) vertices in CCW order
    table_center_xy = table_polygon.mean(axis=0)
    
    radio_xy = radio_center[:2]

    min_dist = np.inf
    best_edge_idx = None
    best_edge_point = None

    for i in range(len(table_polygon)):
        a = table_polygon[i]
        b = table_polygon[(i+1) % len(table_polygon)]
        cp = closest_point_on_segment(radio_xy, a, b)
        d = np.linalg.norm(cp - radio_xy)
        if d < min_dist:
            min_dist = d
            best_edge_idx = i
            best_edge_point = cp

    p_edge_xy = best_edge_point
    a = table_polygon[best_edge_idx]
    b = table_polygon[(best_edge_idx + 1) % len(table_polygon)]
    
    edge = b - a                    # 2D
    edge = edge / (np.linalg.norm(edge) + 1e-8)

    # Two possible normals:
    n1 = np.array([-edge[1], edge[0]])   # rotate +90°
    n2 = -n1                             # rotate -90°

    # Choose the one pointing away from table center
    to_center = table_center_xy - p_edge_xy
    if np.dot(n1, to_center) < 0:
        outward = n1
    else:
        outward = n2
        
    buffer_distance = 0.3
    base_xy = p_edge_xy + outward * buffer_distance
    
    dx, dy = radio_xy - base_xy
    yaw = np.arctan2(dy, dx)   # robot faces radio

    goal = (base_xy[0], base_xy[1], yaw)
    return goal
