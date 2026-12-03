#!/usr/bin/env python3
"""The harness of the collections: a student's episode runs through the launcher (activemoma.envs.launch, on the
package and an instance config), and at chosen decisions the simulator state is saved in the process, candidates are
executed from it after a restore, and the state is restored once more before the episode goes on with the student's
own call. Every restore is checked against the saved state and timed. Run on its own, it executes a grid over the
physical parameters of the student's approach, pick and place calls (the student's own setting --repeats times).

    scripts/setup/b1k_h100_run.sh scripts/distillation/online_probes.py --runtime . --probe-out <dir> --max-points 4 \\
        --repeats 2 -- --config-path <instance config> --model <student> --server-url <student server> \\
        --temperature 0 --max-tokens 2048 --record-video False --output-dir <episode dir>
"""

from __future__ import annotations

import argparse
import ast
import copy
import functools
import inspect
import json
import random
import runpy
import signal
import sys
import time
import traceback
from pathlib import Path

PLAIN = (type(None), bool, int, float, str, bytes)
SKIP = {"_obs_cache"}  # caches keyed on the step count: emptied after a restore instead of restored
SKILLS = ("approach", "pick", "place")
GRIDS = {  # (argument, values) per skill; the support variant of approach has its own
    "approach": (("distance", (0.5, 0.65, 0.8)), ("angle", (-40.0, 0.0, 40.0))),
    "approach_support": (("standoff", (0.2, 0.3, 0.45)), ("shift", (-0.15, 0.0, 0.15))),
    "pick": (("grasp", (0, 1)),),
    "place": (("height", (0.05, 0.12, 0.25)), ("beyond", (-0.08, 0.0, 0.08))),
}
# Stances outside the grid for a re-approach at a dead end, where no candidate of the call succeeded: a floor object
# closer, further, from its sides and from its far side (distance, angle); a supported one further out and further
# along the support's edge (standoff, shift).
ESCAPES = {
    "approach": (("distance", "angle"), ((0.5, 0.0), (0.8, 0.0), (0.65, 75.0), (0.65, -75.0), (0.65, 180.0))),
    "approach_support": (("standoff", "shift"), ((0.2, 0.0), (0.5, 0.0), (0.3, 0.35), (0.3, -0.35))),
}
JOINT_DYNAMICS_FIELDS = ("dof_limits", "dof_stiffnesses", "dof_dampings", "dof_max_forces",
                         "dof_friction_coefficients", "dof_max_velocities", "dof_armatures")
PROTOCOL = "online_usd_backend_dynamics_hold_contact_ik_seed_v1"


# ---------------------------------------------------------------- plain state, calls, candidates

def is_plain(value, depth: int = 0) -> bool:
    import numpy as np
    import torch

    if depth > 8:
        return False
    if isinstance(value, PLAIN + (np.ndarray, np.generic, torch.Tensor)):
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(is_plain(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, PLAIN) and is_plain(v, depth + 1) for k, v in value.items())
    return False


def plain_state(obj) -> dict:
    return {k: copy.deepcopy(v) for k, v in vars(obj).items() if k not in SKIP and is_plain(v)}


def set_plain_state(obj, state: dict) -> None:
    for k in [k for k, v in vars(obj).items() if k not in SKIP and k not in state and is_plain(v)]:
        delattr(obj, k)  # made after the snapshot (e.g. a cache key read with getattr(..., None))
    for k, v in state.items():
        setattr(obj, k, copy.deepcopy(v))


def tool_call(code: str) -> tuple[str, dict] | None:
    """The skill call a block runs (its last statement, after any harness print), with literal keyword arguments."""
    try:
        body = ast.parse(code).body
    except SyntaxError:
        return None
    node = body[-1] if body else None
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)):
        return None
    if node.value.args:
        return None
    try:
        return node.value.func.id, {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}
    except (ValueError, TypeError):
        return None


def call_code(name: str, kwargs: dict) -> str:
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in kwargs.items())})"


def error_line(stderr: str) -> str:
    lines = [ln for ln in (stderr or "").strip().splitlines() if ln.strip()]
    return lines[-1].strip() if lines else ""


def candidates(api, name: str, kwargs: dict) -> list[tuple[str, dict]]:
    """The policy's own setting first, then the grid's other settings (defaults filled in to find duplicates)."""
    defaults = {p.name: p.default for p in inspect.signature(getattr(api, name)).parameters.values()
                if p.default is not inspect.Parameter.empty}
    full = {**defaults, **kwargs}
    grid = GRIDS["approach_support" if name == "approach" and full.get("support") else name]
    settings = [{}]
    for arg, values in grid:
        settings = [{**s, arg: v} for s in settings for v in values]

    def same(f: dict, s: dict) -> bool:
        return all(f.get(a) is not None and abs(float(f[a]) - float(v)) < 1e-9 for a, v in s.items())

    out, seen = [("policy", kwargs)], [full]
    for s in settings:
        if any(same(f, s) for f in seen):
            continue
        seen.append({**full, **s})
        out.append(("grid", {**kwargs, **s}))
    return out


# What the six tasks place things in or on, never carry: furniture, containers, the ground. An approach to one of them
# with an empty gripper prepares no pick (the policy goes there to take something out of it, or to look), and an
# approach to anything else while holding prepares no place; such an approach is judged by itself.
PLACES = frozenset({"sink", "cabinet", "white cubby shelf", "wicker basket", "trash can", "tree", "lawn", "floor",
                    "table"})


def follow_up(api, name: str, kwargs: dict) -> str | None:
    """The hand-off an approach prepares: place the held object at the approached place, or pick the approached
    thing; none when the approach prepares neither (PLACES)."""
    if name != "approach" or not kwargs.get("object_name"):
        return None
    target = kwargs["object_name"]
    if getattr(api, "_held", None):
        return call_code("place", {"target_name": target}) if target in PLACES else None
    return None if target in PLACES else call_code("pick", {"object_name": target})


def escapes(api, name: str, kwargs: dict, action: str, approaches: dict[str, dict]
            ) -> tuple[dict, list[tuple[str, dict]], str | None]:
    """The moves for a dead end: approaches to the call's object (approach, pick) or target (place) from the ESCAPES
    stances, with the support the call (approach) or the policy's last approach to that object (`approaches`, by
    object name) used, each to be followed by the policy's own pick or place call, or for an approach by the hand-off
    it prepares. Returns the approach's fixed arguments, the moves (stances the grid already tried left out) and the
    follow-up code."""
    target = kwargs.get("target_name") if name == "place" else kwargs.get("object_name")
    if not target:
        return {}, [], None
    support = kwargs.get("support") if name == "approach" else approaches.get(target, {}).get("support")
    base = {"object_name": target, **({"support": support} if support else {})}
    args, stances = ESCAPES["approach_support" if support else "approach"]
    tried = []
    if name == "approach":
        defaults = {p.name: p.default for p in inspect.signature(api.approach).parameters.values()
                    if p.default is not inspect.Parameter.empty}
        tried = [{**defaults, **c} for _, c in candidates(api, name, kwargs)]
    moves = []
    for stance in stances:
        setting = dict(zip(args, stance, strict=True))
        if any(all(abs(float(t.get(a, float("nan"))) - v) < 1e-9 for a, v in setting.items()) for t in tried):
            continue
        moves.append(("escape", {**base, **setting}))
    follow = follow_up(api, "approach", base) if name == "approach" else action
    return base, moves, follow


# ---------------------------------------------------------------- determinism and restore (v25 + v35 + v50)

def stabilize_grasp_contacts(robot) -> dict:
    """Order assisted-grasp contact points by values, never by tensor identity."""
    original = robot._find_gripper_contacts

    def ordered(arm="default", return_contact_positions=False):
        contacts, links = original(arm=arm, return_contact_positions=return_contact_positions)
        if return_contact_positions:
            contacts = sorted(contacts, key=lambda row: (row[0], *map(float, row[1])))
        return contacts, links

    robot._find_gripper_contacts = ordered
    return {"grasp_contact_order": "prim_path_xyz_v1"}


def stabilize_ik_cost_order() -> dict:
    """JAXLS cost groups in declared order instead of sorted by function addresses."""
    import hashlib
    import textwrap

    import jaxls

    cls = jaxls.LeastSquaresProblem
    original = cls.analyze
    if getattr(original, "_activemoma_ik_order_receipt", None) is not None:
        return dict(original._activemoma_ik_order_receipt)
    source = textwrap.dedent(inspect.getsource(original))
    old = "for group_key in sorted(costs_from_group.keys(), key=_sort_key):"
    if source.count(old) != 1:
        raise RuntimeError("Unsupported JAXLS analyze implementation; cannot stabilize cost groups")
    patched = source.replace(old, "for group_key in costs_from_group:")
    namespace = dict(original.__globals__)
    exec(compile(patched, "<activemoma_jaxls_declared_group_order>", "exec"), namespace)
    replacement = functools.wraps(original)(namespace[original.__name__])
    receipt = {"ik_cost_order": "declared_terms_v1",
               "ik_analyze_source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    replacement._activemoma_ik_order_receipt = receipt
    cls.analyze = replacement
    return dict(receipt)


def reset_planner_seeds(low) -> dict:
    """Reset cuRobo's private samplers before every planning query."""
    controller = low.controller
    generator = controller._motion_generator
    original = controller._plan_joint_motion
    signature = inspect.signature(original)

    @functools.wraps(original)
    def reset_query(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        mg = generator.mg[bound.arguments["embodiment_selection"]]
        mg.reset_seed()
        mg.finetune_trajopt_solver.reset_seed()  # not covered by MotionGen.reset_seed
        mg.finetune_js_trajopt_solver.reset_seed()
        return original(*args, **kwargs)

    controller._plan_joint_motion = reset_query
    return {"planner_seed": "reset_private_planner_samplers_per_query_v50"}


def scene_transform_state(low) -> dict:
    return {str(attr.GetPath()): attr.Get()
            for obj in low.env.scene.objects if obj is not low.robot
            for link in obj.links.values()
            for attr in link.prim.GetAttributes()
            if attr.GetName().startswith("xformOp:")}


def restore_scene_transforms(sim, state: dict) -> int:
    for path, value in state.items():
        attr = sim.stage.GetAttributeAtPath(path)
        if not attr:
            raise RuntimeError(f"Snapshot USD attribute disappeared: {path}")
        if attr.Get() != value:
            attr.Clear() if value is None else attr.Set(value)
    return len(state)


def articulation_views(low) -> dict:
    views = {}
    for obj in low.env.scene.objects:
        articulation = obj._articulation_view
        if articulation is not None:
            if articulation._physics_view is None:
                raise RuntimeError(f"Missing live articulation view: {obj.prim_path}")
            views[obj.prim_path] = articulation._physics_view
    return views


def articulation_dynamics_state(low) -> dict:
    return {path: {"paths": list(view.prim_paths),
                   "data": {field: getattr(view, "get_" + field)().clone() for field in JOINT_DYNAMICS_FIELDS}}
            for path, view in articulation_views(low).items()}


def restore_articulation_dynamics(low, state: dict) -> None:
    import torch

    views = articulation_views(low)
    if set(views) != set(state):
        raise RuntimeError("Articulation set differs from the dynamics snapshot")
    for path, view in views.items():
        saved = state[path]
        if saved["paths"] != list(view.prim_paths):
            raise RuntimeError(f"Articulation row order differs: {path}")
        sample = next(iter(saved["data"].values()))
        indices = torch.arange(len(saved["paths"]), dtype=torch.int32, device=sample.device)
        for field, data in saved["data"].items():
            getattr(view, "set_" + field)(data.clone(), indices)
            if not torch.equal(getattr(view, "get_" + field)(), data):
                raise RuntimeError(f"Joint dynamics readback differs: {path} {field}")


def finish_restore(sim, low) -> None:
    """Hold the loaded pose for one control step, then synchronize the views read by skills and renderer."""
    from omnigibson.action_primitives.curobo import holonomic_base_command_in_world_frame
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI, PoseAPI

    low._obs_cache = None
    q = low.get_joint_positions().clone()
    low.step(low.robot.q_to_action(holonomic_base_command_in_world_frame(low.robot, q)))
    sim.physics_sim_view.update_articulations_kinematic()
    ControllableObjectViewAPI.clear()
    PoseAPI.invalidate()
    PoseAPI._refresh()


# ---------------------------------------------------------------- the probe hook

class Prober:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.probe_out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.installed = False
        self.points = self.blocks = 0
        self.last_score = 0.0
        self.trial = None
        self.receipts: dict = {}
        self.approaches: dict[str, dict] = {}  # the policy's last approach call per object, for the escapes' support

    def install(self, env) -> None:
        low = env.low_level_env
        self.receipts = {**stabilize_grasp_contacts(low.robot), **stabilize_ik_cost_order(),
                         **reset_planner_seeds(low)}
        self.installed = True

    def chosen(self, name: str) -> bool:
        if self.points >= self.args.max_points:
            return False
        rng = random.Random(f"{self.trial}|{self.blocks}|{self.args.seed}")
        return rng.random() < (self.args.prob_place if name == "place" else self.args.prob)

    def probe(self, env, base_step, action: str, name: str, kwargs: dict) -> None:
        import omnigibson as og

        from activemoma.llm.client import CALL_LOG
        from activemoma.utils.launch_utils import _get_visual_feedback

        low = env.low_level_env
        apis = list(env._apis.values())
        api = next(a for a in apis if hasattr(a, "approach"))
        holders = [env, low, *apis] + ([low.env] if getattr(low, "env", None) is not None else [])
        t0 = time.time()
        snap = {"og": copy.deepcopy(og.sim.dump_state(serialized=False)),
                "py": [plain_state(o) for o in holders],
                "contacts": copy.deepcopy(og.sim.contact_sensor._pairs),
                "usd": scene_transform_state(low), "dynamics": articulation_dynamics_state(low)}
        held_before = api._held[0] if getattr(api, "_held", None) else None

        def restore() -> dict:
            """The restore protocol; returns the seconds each part took (the probes' main cost besides skills)."""
            marks = [("start", time.monotonic())]
            og.sim.load_state(copy.deepcopy(snap["og"]), serialized=False)
            marks.append(("load", time.monotonic()))
            og.sim.stop()
            marks.append(("stop", time.monotonic()))
            restore_scene_transforms(og.sim, snap["usd"])
            marks.append(("usd", time.monotonic()))
            og.sim.play()
            marks.append(("play", time.monotonic()))
            og.sim.load_state(copy.deepcopy(snap["og"]), serialized=False)
            for obj, state in zip(holders, snap["py"], strict=True):
                set_plain_state(obj, state)
            og.sim.contact_sensor._pairs = copy.deepcopy(snap["contacts"])
            marks.append(("reload", time.monotonic()))
            restore_articulation_dynamics(low, snap["dynamics"])
            marks.append(("dynamics", time.monotonic()))
            finish_restore(og.sim, low)
            marks.append(("hold", time.monotonic()))
            return {name: round(t - marks[i][1], 2) for i, (name, t) in enumerate(marks[1:])}

        def run(code: str) -> dict:
            t1, steps0 = time.time(), low._step_count
            try:
                _, reward, _, _, info = base_step(env, code)
                _get_visual_feedback(env)  # the trial loop renders after every block too
                out = {"rc": info["sandbox_rc"], "score": float(reward),
                       "completed": bool(info.get("task_completed")), "error": error_line(info.get("stderr", "")),
                       "report": (info.get("stdout", "").strip().splitlines() or [""])[-1][-300:]}
            except Exception:  # an infrastructure failure, not a skill's: kept apart from the outcomes
                out = {"rc": None, "exception": traceback.format_exc()[-1500:]}
            held = getattr(api, "_held", None)
            out.update(held=held[0] if held else None, steps=low._step_count - steps0,
                       seconds=round(time.time() - t1, 1))
            return out

        follow = follow_up(api, name, kwargs)
        # the moves for a dead end, made in the decision's state like the grid's follow-up: executing the candidates
        # below changes what the robot holds, and with it the hand-off an approach prepares
        escape_base, moves, escape_follow = (escapes(api, name, kwargs, action, self.approaches) if self.args.escapes
                                             else ({}, [], None))
        rows = []
        cands = candidates(api, name, kwargs)
        rng = random.Random(f"{self.trial}|{self.blocks}|{self.args.seed}|repeat")
        for index, (label, cand) in enumerate(cands):
            code = action if label == "policy" else call_code(name, cand)
            # the policy's own setting is always repeated; a grid setting once, or repeated for a sampled share of
            # them, so that reproducibility is measured on grid settings too at a fraction of the cost
            repeat = label == "policy" or rng.random() < self.args.grid_repeat_share
            runs = []
            for _ in range(self.args.repeats if repeat else 1):
                restore_s = restore()
                first = run(code)
                second = run(follow) if follow and first.get("rc") == 0 else None
                runs.append({"first": first, "followup": second, "restore_s": restore_s})
            rows.append({"label": label, "kwargs": cand, "code": code, "runs": runs})
            print(f"PROBE {self.blocks} {label} {cand} " + " ".join(
                f"[{r['first'].get('rc')}{'' if r['followup'] is None else '/' + str(r['followup'].get('rc'))}]"
                for r in runs), flush=True)
        # a dead end (no counted run of any candidate succeeded): also execute moves to another stance, each followed
        # by the policy's own call, recorded as an approach probe of their own
        from online_probe_answer import run_success  # stdlib only; imported here as it imports this module

        view = {"skill": name, "followup_code": follow, "score_before": self.last_score}
        counted = [s for row in rows for r in row["runs"] if (s := run_success(view, r)) is not None]
        dead_end = bool(counted) and not any(counted)
        escape_rows, t_escape = [], time.time()
        if self.args.escapes and (dead_end or self.args.force_escape):
            for label, cand in moves[:self.args.escapes]:
                code = call_code("approach", cand)
                runs = []
                for _ in range(self.args.repeats if rng.random() < self.args.grid_repeat_share else 1):
                    restore_s = restore()
                    first = run(code)
                    second = run(escape_follow) if escape_follow and first.get("rc") == 0 else None
                    runs.append({"first": first, "followup": second, "restore_s": restore_s})
                escape_rows.append({"label": label, "kwargs": cand, "code": code, "runs": runs})
                print(f"ESCAPE {self.blocks} {cand} " + " ".join(
                    f"[{r['first'].get('rc')}{'' if r['followup'] is None else '/' + str(r['followup'].get('rc'))}]"
                    for r in runs), flush=True)
        escape_s = time.time() - t_escape
        final_restore_s = restore()  # the episode goes on from the decision state with the policy's own call
        elapsed = time.time() - t0
        # probing is not the policy's time: move the trial's wall-clock deadline and its alarm on by as much
        if getattr(env, "trial_deadline", None) is not None:
            env.trial_deadline += elapsed
        remaining = signal.alarm(0)
        if remaining:
            signal.alarm(remaining + int(elapsed) + 1)
        record = {"trial": self.trial, "block": self.blocks, "call_index": len(CALL_LOG) - 1, "skill": name,
                  "kwargs": kwargs, "followup_code": follow, "score_before": self.last_score,
                  "held_before": held_before, "candidates": rows, "repeats": self.args.repeats,
                  "grid_repeat_share": self.args.grid_repeat_share, "final_restore_s": final_restore_s,
                  "protocol": PROTOCOL, **self.receipts, "seconds": round(elapsed, 1), "dead_end": dead_end,
                  "escape_seconds": round(escape_s, 1)}
        with open(self.out / "probes.jsonl", "a") as log:
            log.write(json.dumps(record, default=str) + "\n")
            if escape_rows:  # same decision and question context; online_probe_answer.load keeps it apart (kind)
                escape = {**record, "kind": "escape", "skill": "approach", "kwargs": escape_base,
                          "followup_code": escape_follow, "candidates": escape_rows,
                          "escape_of": {"skill": name, "kwargs": kwargs, "code": action, "dead_end": dead_end}}
                log.write(json.dumps(escape, default=str) + "\n")
        self.points += 1

    def wrap(self, base) -> None:
        prober, step0, reset0 = self, base.step, base.reset

        @functools.wraps(reset0)
        def reset(env, *a, **kw):
            options = kw.get("options") or {}
            prober.trial, prober.points, prober.blocks, prober.last_score = options.get("trial"), 0, 0, 0.0
            prober.approaches = {}
            return reset0(env, *a, **kw)

        @functools.wraps(step0)
        def step(env, action):
            if not prober.installed:
                prober.install(env)
            call = tool_call(action)
            if call and call[0] in SKILLS and prober.chosen(call[0]):
                try:
                    prober.probe(env, step0, action, *call)
                except Exception:  # a broken probe leaves the simulator in an unknown state: record it, end the episode
                    with open(prober.out / "probe_errors.log", "a") as log:
                        log.write(f"trial {prober.trial} block {prober.blocks}\n{traceback.format_exc()}\n")
                    raise
            result = step0(env, action)
            prober.blocks += 1
            prober.last_score = float(result[1])
            if call and call[0] == "approach" and call[1].get("object_name"):
                prober.approaches[call[1]["object_name"]] = call[1]
            return result

        base.reset, base.step = reset, step


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=Path, required=True, help="the repository root, holding activemoma/")
    parser.add_argument("--probe-out", required=True, help="directory for probes.jsonl")
    parser.add_argument("--max-points", type=int, default=4, help="probes per episode at most")
    parser.add_argument("--prob", type=float, default=0.35, help="chance an approach or pick is probed")
    parser.add_argument("--prob-place", type=float, default=1.0, help="chance a place is probed")
    parser.add_argument("--repeats", type=int, default=2, help="executions of a repeated candidate")
    parser.add_argument("--grid-repeat-share", type=float, default=0.2,
                        help="share of grid candidates also repeated (the policy's own setting always is)")
    parser.add_argument("--escapes", type=int, default=0,
                        help="at a dead end, execute up to this many moves to another stance (ESCAPES; 0: none)")
    parser.add_argument("--force-escape", action="store_true", help="execute the moves at every probe (tests)")
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--sam3-url", default="http://127.0.0.1:8124")
    parser.add_argument("--graspnet-url", default="http://127.0.0.1:8126")
    args = parser.parse_args(argv[:split])
    sys.path.insert(0, str(args.runtime.resolve()))
    import activemoma

    assert Path(activemoma.__file__).resolve().is_relative_to(args.runtime.resolve()), activemoma.__file__
    import activemoma.integrations.vision.graspnet as graspnet_client
    import activemoma.integrations.vision.sam3 as sam3_client
    from activemoma.envs.tasks.base import CodeExecutionEnvBase

    from activemoma.llm.client import VLM_MODELS

    rest = argv[split + 1:]
    model = rest[rest.index("--model") + 1] if "--model" in rest else None
    if model not in VLM_MODELS:  # the trial would send the policy no images (the first batch did)
        raise SystemExit(f"model {model!r} is not a vision model here; set ACTIVEMOMA_EXTRA_VLM_MODELS")
    sam3_client.SERVICE_URL, graspnet_client.SERVICE_URL = args.sam3_url, args.graspnet_url
    Prober(args).wrap(CodeExecutionEnvBase)
    sys.argv = ["activemoma.envs.launch", *rest]
    runpy.run_module("activemoma.envs.launch", run_name="__main__")


if __name__ == "__main__":
    main()
