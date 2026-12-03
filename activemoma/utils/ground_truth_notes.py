"""The simulator's exact state for a teacher collecting data.

GPT-6's replies are training targets, so the teacher may know more than the robot. With teacher_ground_truth every
rebuilt prompt (activemoma/utils/step_context.py) also says which BEHAVIOR goal conditions hold, what the last call changed
in the world (the object picked up or let go of and where it came to rest, objects pushed) and where the task's
objects are. The skills' own checks are often wrong about placements: in the 76 three-can episodes of the fixed GPT-6
teacher, 16 of the 45 placements reported as done left the can outside the trash can and 86
of the 127 reported as unconfirmed put it in; the teacher then counted cans that were not there, or picked up a can
lying next to the trash can as if it were the next one.

The block sits between the teacher-notes markers (activemoma/utils/teacher_notes.py), so activemoma/cli/export_sft_dataset.py
cuts it out of the student's input like the static notes. The teacher's notes file asks it to decide with the block
but to write Progress and Thought from the tool outputs and the images alone.

Reading the state never steps the simulation: the goal conditions are evaluated as the task's score already
evaluated them after the call (the contacts it refreshed are still current).
"""

from __future__ import annotations

import math
import traceback

import numpy as np

MOVED_M = 0.05  # an object displaced more than this by one call is reported as moved
TARGET_MOVED_M = 0.2  # a goal target this far from where it started is reported as moved
NEAR_M = 1.0  # an object not at its goal target is placed relative to the target within this distance (one that
# missed or fell out of it); farther off only its room is given, as the robot could not see more
ON_FLOOR_M = 0.05  # an object whose bottom is within this of the floor lies on the floor
TIPPED_DEG = 30.0  # a goal target tilted more than this from upright is reported as tipped over

_RELATIONS = {"inside": "inside", "ontop": "on", "touching": "touching", "nextto": "next to", "under": "under",
              "overlaid": "covering", "attached": "attached to", "draped": "draped over"}
_UNARY = {"open": "open", "toggled_on": "switched on", "folded": "folded", "unfolded": "unfolded"}


def _np(x) -> np.ndarray:
    return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=float)


def _synset(key: str) -> str:
    return key.rsplit("_", 1)[0]


def _atoms(body) -> list[tuple[bool, str, list[str]]]:
    """(negated, predicate, arguments) of a ground goal condition's body, e.g. ["not", ["touching", a, b]]."""
    if body and body[0] == "not":
        return [(not neg, pred, args) for neg, pred, args in _atoms(body[1])]
    return [(False, body[0], [str(a).lstrip("?") for a in body[1:]])]


class GroundTruthNotes:
    """Builds the exact-state block after each call from the low-level B1K env (r1pro_b1k.R1ProBehaviourLowLevel)."""

    def __init__(self, low, names: dict[str, str] | None = None) -> None:
        """``names``: readable names of the task's synsets, as the task prompt calls the objects (e.g. ashcan.n.01:
        trash can); others are spelled from the synset (can__of__soda.n.01: can of soda)."""
        self.low = low
        self.task = low.env.task
        self.names = dict(names or {})
        self.failed = False
        scope = self.task.object_scope
        self.rooms_of_floors = {}
        for cond in getattr(self.task.activity_conditions, "parsed_initial_conditions", []) or []:
            if len(cond) == 3 and cond[0] == "inroom":
                self.rooms_of_floors[cond[1]] = cond[2].replace("_", " ")
        self.options = list(self.task.ground_goal_state_options or [])
        metric = next((m for m in getattr(low, "metrics", []) if type(m).__name__ == "TaskMetric"), None)
        initial = getattr(metric, "initial_predicate_states", None)
        self.initial = initial or [[bool(pred.evaluate()) for pred in option] for option in self.options]
        # Objects the goal moves (first arguments) and what they go into or onto (other arguments).
        self.movers, self.targets = [], []
        for option in self.options:
            for head in option:
                for _neg, _pred, args in _atoms(head.body):
                    for i, key in enumerate(args):
                        if not self._physical(key):
                            continue
                        group = self.movers if i == 0 else self.targets
                        if key not in self.movers and key not in self.targets:
                            group.append(key)
        self.targets = [k for k in self.targets if k not in self.movers]
        counts = {}
        for key, entity in scope.items():
            if entity is not None and getattr(entity, "exists", True):
                counts[_synset(key)] = counts.get(_synset(key), 0) + 1
        self.counts = counts
        self.start = self._snapshot()
        self.prev = self.start

    # ------------------------------------------------------------------ names
    def _physical(self, key: str) -> bool:
        entity = self.task.object_scope.get(key)
        return (entity is not None and not getattr(entity, "is_system", False) and getattr(entity, "exists", True)
                and not _synset(key).startswith(("agent.", "floor.")))

    def name(self, key: str) -> str:
        synset = _synset(key)
        if synset.startswith("floor."):
            room = self.rooms_of_floors.get(key)
            return f"the {room} floor" if room else "the floor"
        if synset.startswith("agent."):
            return "the robot"
        base = self.names.get(synset) or synset.split(".")[0].replace("__", " ").replace("_", " ")
        if self.counts.get(synset, 1) > 1:
            return f"{base} {key.rsplit('_', 1)[1]}"
        return f"the {base}"

    def _room(self, xy) -> str | None:
        room = self.low.room_of(xy)
        if room is None:
            return None
        kind = room.rsplit("_", 1)[0]
        same = [r for r in self.low.rooms() if r.rsplit("_", 1)[0] == kind]
        return kind.replace("_", " ") if len(same) <= 1 else room

    # ------------------------------------------------------------------ state
    def _snapshot(self) -> dict:
        robot_pos = _np(self.low.robot.get_position_orientation()[0])
        in_hand = {obj.name for obj in getattr(self.low.robot, "_ag_obj_in_hand", {}).values() if obj is not None}
        objects = {}
        for key in self.movers + self.targets:
            obj = self.task.object_scope[key].wrapped_obj
            pos, quat = obj.get_position_orientation()
            lo, hi = (_np(v) for v in obj.aabb)
            q = _np(quat)  # x, y, z, w
            tilt = math.degrees(math.acos(float(np.clip(1 - 2 * (q[0] ** 2 + q[1] ** 2), -1.0, 1.0))))
            objects[key] = {"pos": _np(pos), "lo": lo, "hi": hi, "tilt": tilt, "og": obj.name}
        held = [k for k in self.movers + self.targets if objects[k]["og"] in in_hand]
        others = sorted(in_hand - {objects[k]["og"] for k in held})
        values = [[bool(pred.evaluate()) for pred in option] for option in self.options]
        # The grounding closest to the goal (e.g. which tree the eggs go next to); the score's own choice breaks ties.
        best = max(range(len(values)), default=None, key=lambda i: (
            sum(values[i]), sum(v and not s for v, s in zip(values[i], self.initial[i]))))
        goal = []
        if best is not None:
            for head, value in zip(self.options[best], values[best]):
                goal.append({"text": self._condition(head.body), "holds": value,
                             "mover": next((args[0] for _n, _p, args in _atoms(head.body) if args), None)})
        return {"robot": robot_pos, "floor": float(robot_pos[2]), "objects": objects, "held": held,
                "held_other": others, "goal": goal}

    def _condition(self, body) -> str:
        parts = []
        for neg, pred, args in _atoms(body):
            if pred in _UNARY and len(args) == 1:
                parts.append(f"{self.name(args[0])} {'not ' if neg else ''}{_UNARY[pred]}")
            elif len(args) == 2:
                rel = _RELATIONS.get(pred, pred)
                parts.append(f"{self.name(args[0])} {'not ' if neg else ''}{rel} {self.name(args[1])}")
            else:
                parts.append(f"{'not ' if neg else ''}{pred}({', '.join(self.name(a) for a in args)})")
        return "; ".join(parts)

    def _gap(self, snap: dict, key: str, target: str) -> float:
        """Horizontal distance from an object to a target's outline (0 over the target's footprint)."""
        p, t = snap["objects"][key]["pos"][:2], snap["objects"][target]
        d = np.maximum(np.maximum(t["lo"][:2] - p, 0.0), p - t["hi"][:2])
        return float(np.linalg.norm(d))

    def _where(self, snap: dict, key: str) -> str:
        """Where an object is: in the gripper; at a goal target (over its footprint: inside a trash can is low, not on
        the floor); or on the floor or raised, with the gap to a goal target when that is near; and the goal
        conditions it meets."""
        if key in snap["held"]:
            return "in the gripper"
        met = [g["text"] for g in snap["goal"] if g["mover"] == key and g["holds"]]
        o = snap["objects"][key]
        room = self._room(o["pos"][:2])
        height = float(o["lo"][2]) - snap["floor"]
        gaps = [(self._gap(snap, key, t), t) for t in self.targets if t in snap["objects"]]
        over = next((t for gap, t in gaps if gap == 0.0), None)
        if over is not None:
            text = f"at {self.name(over)}" + (f" in the {room}" if room else "") + f", {height:.2f} m above the floor"
        elif height < ON_FLOOR_M:
            text = f"on the {room} floor" if room else "on the floor"
        else:
            text = f"{height:.2f} m above the floor" + (f" in the {room}" if room else "")
        if met:
            return text + "; meets: " + "; ".join(met)
        if over is not None:
            return text + ", not meeting its goal there"
        near = min(gaps, default=None, key=lambda x: x[0])
        if near is not None and near[0] < NEAR_M:
            text += f", {near[0]:.2f} m from {self.name(near[1])}"
        return text

    def _target_state(self, snap: dict, key: str) -> str:
        o, start = snap["objects"][key], self.start["objects"][key]
        room = self._room(o["pos"][:2])
        text = f"{self.name(key)}: " + (f"in the {room}" if room else "between rooms")
        text += ", tipped over" if o["tilt"] > TIPPED_DEG else ", upright"
        moved = float(np.linalg.norm(o["pos"][:2] - start["pos"][:2]))
        if moved > TARGET_MOVED_M:
            text += f", {moved:.2f} m from where it started"
        return text

    def _changes(self, before: dict, now: dict) -> list[str]:
        out = []
        for key in now["held"]:
            if key not in before["held"]:
                out.append(f"picked up {self.name(key)}")
        for key in before["held"]:
            if key not in now["held"]:
                out.append(f"let go of {self.name(key)}; it is now {self._where(now, key)}")
        for other in now["held_other"]:
            if other not in before["held_other"]:
                out.append(f"picked up {other}, which is not one of the task's objects")
        for old, new in zip(before["goal"], now["goal"]):
            if old["text"] == new["text"] and old["holds"] != new["holds"]:
                out.append(("now met: " if new["holds"] else "no longer met: ") + new["text"])
        for key in self.movers + self.targets:
            if key in before["held"] or key in now["held"]:
                continue
            moved = float(np.linalg.norm(now["objects"][key]["pos"] - before["objects"][key]["pos"]))
            if moved > MOVED_M:
                where = self._where(now, key) if key in self.movers else self._target_state(now, key)
                out.append(f"{self.name(key)} was moved {moved:.2f} m ({where})")
        return out

    # ------------------------------------------------------------------ text
    def notes(self, call: int | None = None, call_name: str = "") -> str:
        """The block for the next prompt: after ``call`` (its number in the call log), or before the first call."""
        try:
            now = self._snapshot()
            lines = []
            if call is None:
                lines.append("Exact simulator state at the start:")
            else:
                lines.append(f"Exact simulator state after call {call}" + (f" ({call_name})" if call_name else "") + ":")
                changes = self._changes(self.prev, now)
                lines.append("This call " + ("; ".join(changes) if changes else "changed nothing in the task") + ".")
            if now["goal"]:
                left = [g["text"] for g in now["goal"] if not g["holds"]]
                lines.append(f"Goal conditions holding: {len(now['goal']) - len(left)} of {len(now['goal'])}"
                             + (f". Not yet: {'; '.join(left)}." if left else ". The goal is met."))
            lines.append("Objects: " + "; ".join(f"{self.name(k)} {self._where(now, k)}" for k in self.movers) + ".")
            if self.targets:
                lines.append("Targets: " + "; ".join(self._target_state(now, k) for k in self.targets) + ".")
            held = [self.name(k) for k in now["held"]] + now["held_other"]
            room = self._room(now["robot"][:2])
            lines.append(f"Gripper: {', '.join(held) if held else 'empty'}. Robot: "
                         + (f"in the {room}." if room else "between rooms."))
            self.prev = now
            return "\n".join(lines)
        except Exception as exc:  # the episode goes on without the block
            if not self.failed:
                traceback.print_exc()
                self.failed = True
            return f"Exact simulator state unavailable after this call ({type(exc).__name__}: {exc})."
