"""Where the arm reaches from where the base stands.

A precomputed map: for grasp points in the chassis frame and each of CONFIGS, a torso bending at the waist by one of
LEANS_RAD with the legs bent by one of LEGS_RAD, whether the arm's end effector gets the grasp point there with a grasp from above, turned
about the vertical by one of YAWS_DEG. approach picks a stance where the object or the place to let go lies inside the
map, instead of a fixed distance from a table's edge (0.33 m out from the edge left objects out of reach, and
the edge had to be in view). pick and place still plan the full motion from there.

The map is computed once (python -m activemoma.integrations.astribot.reach) into astribot/robot_model/reach_<side>.npz.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
MAP_PATH = ROOT / "astribot" / "robot_model" / "reach_{side}.npz"
GRID_X = np.round(np.arange(0.20, 1.0001, 0.05), 3)  # ahead of the base's centre
GRID_Y = np.round(np.arange(-0.45, 0.7001, 0.05), 3)  # to its left
GRID_Z = np.array([0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15])  # the grasp point's height
LEANS_RAD = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)  # the waist beyond the working posture's
LEGS_RAD = (0.0, 0.2, 0.45, 0.75)  # the legs beyond the working posture's (arm_kinematics.legs_bent)
# In the order they are preferred: the legs as they are while bending at the waist will do, then lower
CONFIGS = tuple((legs, lean) for legs in range(len(LEGS_RAD)) for lean in range(len(LEANS_RAD)))
YAWS_DEG = tuple(range(0, 360, 45))
RANDOM_SEEDS = 3


def ee_target(point: np.ndarray, yaw: float, grasp_to_ee: Rotation, grasp_point: np.ndarray) -> np.ndarray:
    """The end effector's pose that puts the grasp point at `point` with the fingers opening along `yaw`, from above."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    approach = np.array([0.0, 0.0, -1.0])
    rot = Rotation.from_matrix(np.column_stack([x, np.cross(approach, x), approach])) * grasp_to_ee
    target = np.eye(4)
    target[:3, :3] = rot.as_matrix()
    target[:3, 3] = point - rot.apply(grasp_point)
    return target



def arm_reaches(planner, cfg: dict, working_torso, point: np.ndarray, configs: list[int], seeds: list) -> bool:
    """Whether the arm model's IK puts the grasp point at `point` (chassis frame) from above, at some yaw (YAWS_DEG),
    with one of these CONFIGS (a torso the other arm's floor rules out left out, as in the map): what a cell of the map
    stands for, asked of the arm itself. The map's cells are 5 cm, and with its margin it promises 5-10 cm less than the
    arm reaches (in one run the plate 0.72 m off at 39 deg, out of reach by the map with its margin, was
    reached by the IK with the waist bent 0.4-0.6 rad)."""
    grasp_to_ee = Rotation.from_euler("xyz", cfg["ee_frame"]["grasp_to_ee_rpy"])
    grasp_point = np.asarray(cfg["ee_frame"]["grasp_point_in_ee"], dtype=float)
    for config in configs:
        world_t_torso = planner.world_t_torso(torso_of(working_torso, config))
        if planner.other_arm_low(world_t_torso):
            continue
        for yaw in np.radians(YAWS_DEG):
            if planner.reachable(ee_target(np.asarray(point, dtype=float), yaw, grasp_to_ee, grasp_point),
                                 world_t_torso, seeds):
                return True
    return False

def torso_of(working_torso, config: int) -> np.ndarray:
    """The torso joints of CONFIGS[config], from the working posture's."""
    from activemoma.integrations.astribot.arm_planner import _kinematics

    ak, (legs, lean) = _kinematics(), CONFIGS[config]
    return ak.leaned(ak.legs_bent(working_torso, LEGS_RAD[legs]), LEANS_RAD[lean])


_WORK: dict = {}


def _init(side: str, cfg: dict) -> None:
    from activemoma.integrations.astribot.arm_planner import ArmPlanner

    planner = ArmPlanner(side, cfg)
    _WORK.update(planner=planner,
                 grasp_to_ee=Rotation.from_euler("xyz", cfg["ee_frame"]["grasp_to_ee_rpy"]),
                 grasp_point=np.asarray(cfg["ee_frame"]["grasp_point_in_ee"], dtype=float),
                 home=np.asarray(cfg["live"]["pretask"][f"arm_{side}"], dtype=float),
                 torso=np.asarray(cfg["live"]["pretask"]["torso"], dtype=float))


def _cell(task: tuple) -> tuple:
    from activemoma.integrations.astribot.arm_planner import IK_POS_TOL_M, IK_ROT_TOL_RAD

    ci, ix, iy, iz = task
    w = _WORK
    planner = w["planner"]
    world_t_torso = planner.world_t_torso(torso_of(w["torso"], ci))
    point = np.array([GRID_X[ix], GRID_Y[iy], GRID_Z[iz]])
    rng = np.random.default_rng(100000 * ci + 1000 * ix + 10 * iy + iz)
    seeds = [w["home"]] + [rng.uniform(planner.kin.lower, planner.kin.upper) for _ in range(RANDOM_SEEDS)]
    if planner.other_arm_low(world_t_torso):  # a torso the other arm's floor rules out: not promised
        return task, False
    for yaw in np.radians(YAWS_DEG):
        target = ee_target(point, yaw, w["grasp_to_ee"], w["grasp_point"])
        if not planner.can_span(target, world_t_torso):
            continue
        for seed in seeds:
            _, pos_err, rot_err = planner.kin.ik(target, world_t_torso, seed, bounded=False)
            if pos_err <= IK_POS_TOL_M and rot_err <= IK_ROT_TOL_RAD:
                return task, True
    return task, False


def compute(side: str, cfg: dict, processes: int = 24) -> np.ndarray:
    """reach[config, x, y, z]: the grasp point there is reached from above (some yaw) with that torso (CONFIGS)."""
    import multiprocessing as mp

    tasks = [(ci, ix, iy, iz) for ci in range(len(CONFIGS)) for ix in range(len(GRID_X))
             for iy in range(len(GRID_Y)) for iz in range(len(GRID_Z))]
    out = np.zeros((len(CONFIGS), len(GRID_X), len(GRID_Y), len(GRID_Z)), bool)
    with mp.get_context("fork").Pool(processes, initializer=_init, initargs=(side, cfg)) as pool:
        for k, (task, ok) in enumerate(pool.imap_unordered(_cell, tasks, chunksize=8)):
            out[task] = ok
            if k % 5000 == 0:
                print(f"{k}/{len(tasks)}", flush=True)
    return out


@lru_cache(maxsize=2)
def load(side: str = "left") -> np.ndarray:
    """The map, computed for this arm and these grids and for the working torso as configured; refuses a stale one, which
    would promise stances the arm then cannot work from."""
    path = Path(str(MAP_PATH).format(side=side))
    data = np.load(path)
    cfg = json.loads((ROOT / "astribot" / "activemoma_astribot.json").read_text())
    if not (np.allclose(data["x"], GRID_X) and np.allclose(data["y"], GRID_Y) and np.allclose(data["z"], GRID_Z)) or \
            not np.array_equal(data["configs"], np.asarray(CONFIGS)) or not np.allclose(data["leans"], LEANS_RAD) or \
            not np.allclose(data["legs"], LEGS_RAD) or not np.allclose(data["torso"], cfg["live"]["pretask"]["torso"]):
        raise ValueError(f"{path} was computed for other grids or another working torso: "
                         f"python -m activemoma.integrations.astribot.reach {side}")
    return data["reach"]


def configs_reaching(point: np.ndarray, side: str = "left", legs: bool = True, margin: bool = True) -> list[int]:
    """The CONFIGS (indices, in the order they are preferred) from which a grasp point (chassis frame) is reached from
    above, by the map's nearest cell: with `margin` where its neighbours are all reached too, without it where any of
    them is. legs=False: only with the legs as they are."""
    reach = load(side)
    p = np.asarray(point, dtype=float)
    ix = int(np.round((p[0] - GRID_X[0]) / (GRID_X[1] - GRID_X[0])))
    iy = int(np.round((p[1] - GRID_Y[0]) / (GRID_Y[1] - GRID_Y[0])))
    iz = int(np.clip(np.round((p[2] - GRID_Z[0]) / (GRID_Z[1] - GRID_Z[0])), 0, len(GRID_Z) - 1))
    if not (1 <= ix < len(GRID_X) - 1 and 1 <= iy < len(GRID_Y) - 1):
        return []
    cells = reach[: len(CONFIGS) if legs else len(LEANS_RAD), ix - 1:ix + 2, iy - 1:iy + 2, iz]
    return np.flatnonzero(cells.all(axis=(1, 2)) if margin else cells.any(axis=(1, 2))).tolist()


def config_needed(point: np.ndarray, side: str = "left", legs: bool = True) -> int | None:
    """The first of CONFIGS reaching a grasp point, with a cell's margin (configs_reaching), None if none does."""
    found = configs_reaching(point, side, legs)
    return found[0] if found else None


if __name__ == "__main__":
    os.environ.setdefault("ASTRIBOT_PLAN_WORKERS", "0")
    side = sys.argv[1] if len(sys.argv) > 1 else "left"
    cfg = json.loads((ROOT / "astribot" / "activemoma_astribot.json").read_text())
    reach = compute(side, cfg)
    path = Path(str(MAP_PATH).format(side=side))
    np.savez_compressed(path, reach=reach, x=GRID_X, y=GRID_Y, z=GRID_Z, leans=np.asarray(LEANS_RAD),
                        legs=np.asarray(LEGS_RAD), configs=np.asarray(CONFIGS), torso=np.asarray(cfg["live"]["pretask"]["torso"]))
    print(f"saved {path}: {int(reach.sum())} of {reach.size} cells reached;",
          ", ".join(f"legs {LEGS_RAD[g]} lean {LEANS_RAD[le]}: {int(reach[i].sum())}" for i, (g, le) in enumerate(CONFIGS)))
