from __future__ import annotations

import base64
import io
import logging
import os
import sys
import time
from typing import Any

import numpy as np
import requests
import viser.transforms as vtf

# Service Configuration
SERVICE_URL = os.environ.get("GRASPNET_SERVICE_URL", "http://127.0.0.1:8115")


def camera_so3_looking_at_origin(cam_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    cam_pos: (3,) array-like, camera center in world coords [x, y, z]
    Returns:
        R_cw: 3x3 rotation (world -> camera)
        R_wc: 3x3 rotation (camera -> world)
    """
    c = np.asarray(cam_pos, dtype=float)

    # +z in camera: from camera to origin
    z_c = -c
    z_c /= np.linalg.norm(z_c)

    # world 'down' direction
    down_world = np.array([0.0, 0.0, 1.0])

    # make it orthogonal to z_c to get camera +y (down)
    y_c = down_world - np.dot(down_world, z_c) * z_c
    y_c /= np.linalg.norm(y_c)

    # camera +x (right) to keep right-handed frame
    x_c = np.cross(y_c, z_c)

    # camera -> world rotation (columns are axes in world coords)
    R_wc = np.column_stack([x_c, y_c, z_c])

    # world -> camera rotation is transpose
    R_cw = R_wc.T
    return R_cw, R_wc


def sample_random_camera_viewpoint(xy_extent_meters: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    # Return position, quaternion of a random camera viewpoint looking at 0,0,0
    position = np.random.uniform(-xy_extent_meters, xy_extent_meters, 3)

    # Return quaternion that corresponds to camera frame looking at 0,0,0 (z-forward, y-down, x-right)
    wxyz = vtf.SO3.from_matrix(camera_so3_looking_at_origin(position)[1]).wxyz
    return position, wxyz


# --- Serialization Helpers ---


def _numpy_to_base64(arr: np.ndarray) -> str:
    with io.BytesIO() as f:
        np.save(f, arr)
        return base64.b64encode(f.getvalue()).decode("utf-8")


def _base64_to_numpy(b64_str: str) -> np.ndarray:
    try:
        data = base64.b64decode(b64_str)
        with io.BytesIO(data) as f:
            return np.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to decode numpy data: {e}")


def init_contact_graspnet(device: str = "cuda", checkpoint_path: str | None = None) -> Any:
    """Initialize GraspNet client.

    Arguments are ignored in client mode, but kept for compatibility.
    """

    # We don't load the model here anymore.

    def plan(
        depth: np.ndarray,
        cam_K: np.ndarray,
        segmap: np.ndarray,
        segmap_id: int,
        local_regions: bool = True,
        filter_grasps: bool = True,
        skip_border_objects: bool = False,
        z_range: list[float] = None,
        forward_passes: int = 2,
        max_retries: int = 10,
    ) -> tuple[np.ndarray | list, np.ndarray | list, np.ndarray | list]:
        """
        Call the GraspNet service.
        """
        if z_range is None:
            z_range = [0.2, 2.0]

        num_viewpoints = 40 # default to 10 viewpoints, and not passed as a parameter

        payload = {
            "depth_base64": _numpy_to_base64(depth),
            "cam_K_base64": _numpy_to_base64(cam_K),
            "segmap_base64": _numpy_to_base64(segmap),
            "segmap_id": segmap_id,
            "local_regions": local_regions,
            "filter_grasps": filter_grasps,
            "skip_border_objects": skip_border_objects,
            "z_range": z_range,
            "forward_passes": forward_passes,
            "max_retries": max_retries,
            # "num_viewpoints": num_viewpoints,
            # "max_angle_deg": max_angle_deg,
        }

        try:
            resp = requests.post(f"{SERVICE_URL}/plan", json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            raise RuntimeError(f"Failed to communicate with GraspNet service at {SERVICE_URL}: {e}")

        grasps = _base64_to_numpy(data["grasps_base64"])
        scores = _base64_to_numpy(data["scores_base64"])
        contact_pts = _base64_to_numpy(data["contact_pts_base64"])

        return grasps, scores, contact_pts

    return plan
