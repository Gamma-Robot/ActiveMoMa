"""The six tasks and their instances, for the collections and the evaluation: each task's config (env_configs/r1pro),
BEHAVIOR-1K activity, budget of calls and number of training instances; the configs of single instances; the instances
no training data may come from (the public test instances, the 20 door-free Easter-egg evaluation instances and the
unseen instances of instances.json) and the training instances of the teacher's demonstrations (seed 20261018)."""

from __future__ import annotations

import csv
import glob
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "env_configs/r1pro"
DATA = Path("/data/activemoma")
ROOT = DATA / "b1k_datasets/2025-challenge-task-instances"
EGGS_EVAL = [269, 270, 271, 272, 274, 281, 282, 283, 284, 285, 286, 288, 289, 292, 293, 294, 295, 297, 298, 300]
DEV = set(range(1, 52)) | set(range(300, 351))
# task -> (base config, activity, budget of calls, training episodes)
TASKS = {
    "soda": ("vlna_edge_trash_tool.yaml", "picking_up_trash", 20, 30),
    "radio": ("vlna_edge_radio_tool.yaml", "turning_on_radio", 20, 30),
    "three_cans": ("vlna_edge_trash_all_tool.yaml", "picking_up_trash", 50, 60),
    "shoes": ("vlna_edge_shoes_tool.yaml", "putting_shoes_on_rack", 50, 60),
    "eggs": ("vlna_edge_eggs_tool.yaml", "hiding_Easter_eggs", 50, 60),
    "mousetraps": ("vlna_edge_mousetraps_tool.yaml", "setting_mousetraps", 50, 60),
}
HIST_LINES = """
# Context: the whole conversation's text, only its last three camera images
# (activemoma/utils/launch_utils.py keep_last_images).
history_images: 3
"""


def test_ids():
    with open(ROOT / "metadata/test_instances.csv") as f:
        return {row["Task"]: sorted(int(x) for x in row["Public Test Instance IDs"].split(","))
                for row in csv.DictReader(f)}


def all_ids(activity):
    files = glob.glob(str(ROOT / f"scenes/*/json/*_task_{activity}_instances/*_template-tro_state.json"))
    return sorted(int(re.search(r"_0_(\d+)_template", f).group(1)) for f in files)


def door_free_eggs():
    """Eggs instances whose basket the start reaches without opening a door (eggs_test_ceiling.py's method)."""
    import cv2
    import numpy as np

    layout = DATA / "b1k_datasets/behavior-1k-assets/scenes/house_double_floor_lower/layout"
    img = cv2.imread(str(layout / "floor_trav_0.png"), cv2.IMREAD_GRAYSCALE)
    size = int(img.shape[0] * 0.01 / 0.1)
    raw = cv2.resize(img, (size, size))
    raw[raw < 255] = 0
    _, lab = cv2.connectedComponents(cv2.erode(raw, np.ones((7, 7))), connectivity=8)

    def comp_near(xy, r):
        found = set()
        for rr in np.arange(0.0, r + 0.01, 0.1):
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                p = xy + rr * np.array([np.cos(a), np.sin(a)])
                rc = int(round(p[1] / 0.1 + size / 2.0)), int(round(p[0] / 0.1 + size / 2.0))
                if 0 <= rc[0] < size and 0 <= rc[1] < size and lab[rc]:
                    found.add(int(lab[rc]))
        return found

    ok = set()
    for f in glob.glob(str(ROOT / "scenes/*/json/*hiding_Easter_eggs_instances/*_template-tro_state.json")):
        d = json.load(open(f))
        start = np.array(d["robot_poses"]["R1Pro"][0]["position"][:2])
        basket = np.array(d["wicker_basket.n.01_1"]["root_link"]["pos"][:2])
        if comp_near(start, 0.3) & comp_near(basket, 1.0):
            ok.add(int(re.search(r"_0_(\d+)_template", f).group(1)))
    return ok


def config_text(base, instance):
    text = (BASE / base).read_text()
    text = re.sub(r"^trials: \d+.*$", f"trials: {instance}", text, count=1, flags=re.M)
    text = re.sub(r"^resume_idx: \d+.*$", f"resume_idx: {instance}", text, count=1, flags=re.M)
    assert f"trials: {instance}\n" in text and f"resume_idx: {instance}\n" in text, base
    assert "history_images" not in text and "chat_history: true" in text and "reply_format: tool_call" in text, base
    return text + HIST_LINES


def unseen() -> dict[str, list[int]]:
    """The unseen instances of the evaluation (instances.json), per task."""
    return {t: sorted(ids) for t, ids in json.loads((HERE / "instances.json").read_text())["instances"].items()}


def tests() -> dict[str, set[int]]:
    """Per task, the instances no training data may come from: the public test instances, the door-free Easter-egg
    evaluation instances and the unseen instances."""
    public = test_ids()
    out = {task: set(public[activity]) | (set(EGGS_EVAL) if task == "eggs" else set())
           for task, (_base, activity, _budget, _n) in TASKS.items()}
    for task, ids in unseen().items():
        out.setdefault(task, set()).update(ids)
    return out


def training() -> dict[str, set[int]]:
    """Per task, the training instances of the teacher's demonstrations: drawn with seed 20261018 outside the public
    test and evaluation instances and the development ranges; soda and three cans share an activity, not instances."""
    public, doorfree = test_ids(), door_free_eggs()
    rng, taken, out = random.Random(20261018), {}, {}
    for task, (_base, activity, _budget, n_train) in TASKS.items():
        evaluation = EGGS_EVAL if task == "eggs" else public[activity]
        pool = [i for i in all_ids(activity)
                if i not in set(public[activity]) | set(evaluation) | DEV | taken.get(activity, set())]
        if task == "eggs":
            pool = [i for i in pool if i in doorfree]
        out[task] = set(rng.sample(pool, n_train))
        taken.setdefault(activity, set()).update(out[task])
    return out
