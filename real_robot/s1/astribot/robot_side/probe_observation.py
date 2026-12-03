#!/usr/bin/env python3
"""Read-only probe: assemble one observation, as the agent receives it, from Astribot ROS 2 topics.

Only subscribes (no publishing, no service calls). Prints a summary and saves one sample
as .npz so the backend can test perception on real images.

Formats observed: color_compress is JPEG; depth_compress is "raw" uint16 (mm)
at the native depth resolution (head 640x576, torso 640x480), not aligned to the 1280x720
color image; joint_space_states carry positions without joint names; /tf is not published.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from astribot_camera.msg import CameraImage
from astribot_msgs.msg import RobotCartesianState, RobotJointState
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

CALIB = Path("/etc/config/sensor_calib.json")
# Concatenation order used by the vendor HDF5 recorder (25 values in total).
COMPONENTS = ["chassis", "torso", "arm_left", "gripper_left", "arm_right", "gripper_right", "head"]
# Calibration parent frame -> endpoint whose pose gives that frame in the world.
PARENT_ENDPOINT = {"head": "head", "torso": "torso", "left": "arm_left", "right": "arm_right"}


def decode_color(msg):
    bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_depth(msg, meta):
    if msg.format == "raw" and meta is not None:
        return np.frombuffer(msg.data, np.uint16).reshape(meta.image.height, meta.image.width).copy()
    raw = np.frombuffer(msg.data, np.uint8)
    start = raw.tobytes().find(b"\x89PNG")  # image_transport compressedDepth adds a 12-byte header
    return cv2.imdecode(raw[max(start, 0):], cv2.IMREAD_UNCHANGED)


def pose_to_mat(pose):
    p, q = pose.position, pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    mat = np.eye(4)
    mat[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    mat[:3, 3] = [p.x, p.y, p.z]
    return mat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="head_rgbd")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--out-dir", default="/home/astribot/activemoma/activemoma_robot/samples")
    args = parser.parse_args()

    calib = json.loads(CALIB.read_text())["camera"].get(args.camera, {})
    parent = calib.get("extrinsics", {}).get("parent_frame")
    endpoint = PARENT_ENDPOINT.get(parent)

    rclpy.init()
    node = rclpy.create_node("activemoma_obs_probe")
    got = {}

    def keep(key):
        return lambda msg: got.setdefault(key, msg)

    base = f"/astribot_camera/{args.camera}"
    node.create_subscription(CompressedImage, f"{base}/color_compress/compressed", keep("color"), qos_profile_sensor_data)
    node.create_subscription(CompressedImage, f"{base}/depth_compress", keep("depth"), qos_profile_sensor_data)
    node.create_subscription(CameraImage, f"{base}/depth_image", keep("depth_meta"), qos_profile_sensor_data)
    for comp in COMPONENTS:
        node.create_subscription(RobotJointState, f"/astribot_{comp}/joint_space_states", keep("js_" + comp), qos_profile_sensor_data)
    if endpoint:
        node.create_subscription(RobotCartesianState, f"/astribot_{endpoint}/endpoint_current_states", keep("parent_pose"), qos_profile_sensor_data)

    wanted = {"color", "depth", "depth_meta"} | {"js_" + c for c in COMPONENTS} | ({"parent_pose"} if endpoint else set())
    end = time.time() + args.timeout
    while time.time() < end and not wanted <= got.keys():
        rclpy.spin_once(node, timeout_sec=0.2)

    summary = {"camera": args.camera, "missing": sorted(wanted - got.keys())}
    sample = {}
    if "color" in got:
        sample["rgb"] = decode_color(got["color"])
        summary["rgb_shape"] = list(sample["rgb"].shape)
    if "depth" in got:
        depth = decode_depth(got["depth"], got.get("depth_meta"))
        if depth is not None:
            valid = depth[depth > 0]
            sample["depth_mm"] = depth
            summary["depth"] = {"format": got["depth"].format, "shape": list(depth.shape), "dtype": str(depth.dtype),
                                "valid_ratio": round(float(valid.size) / depth.size, 3),
                                "median_mm": float(np.median(valid)) if valid.size else None,
                                "aligned_to_rgb": "rgb" in sample and depth.shape[:2] == sample["rgb"].shape[:2]}
    joints = {c: np.array(got["js_" + c].position, dtype=np.float64) for c in COMPONENTS if "js_" + c in got}
    if joints:
        sample["joint_pos_all"] = np.concatenate([joints[c] for c in COMPONENTS if c in joints])
        sample["joint_component_sizes"] = np.array([len(joints.get(c, [])) for c in COMPONENTS])
        summary["joints"] = {c: np.round(v, 3).tolist() for c, v in joints.items()}
    for kind in ("color", "depth"):
        mat = calib.get("intrinsics", {}).get(kind, {}).get("matrix")
        if mat:
            sample[f"K_{kind}_calib"] = np.array(mat, dtype=np.float64).reshape(3, 3)
    ext = calib.get("extrinsics", {}).get("matrix")
    if ext and "parent_pose" in got:
        parent_T_cam = np.array(ext, dtype=np.float64).reshape(4, 4)
        world_T_parent = pose_to_mat(got["parent_pose"].pose)
        sample["world_T_parent"] = world_T_parent
        sample["world_T_camera"] = world_T_parent @ parent_T_cam
        summary["camera_pose"] = {"parent_frame": parent, "endpoint": endpoint,
                                  "pose_frame_id": got["parent_pose"].header.frame_id,
                                  "world_camera_xyz": sample["world_T_camera"][:3, 3].round(3).tolist(),
                                  "note": "unverified: assumes calib parent frame equals the endpoint pose frame"}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.camera}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    np.savez_compressed(path, **sample, calib=json.dumps(calib), components=np.array(COMPONENTS))
    summary["saved"] = str(path)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
