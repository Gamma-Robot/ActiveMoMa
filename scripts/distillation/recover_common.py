"""Simulator-free parts of the collection of failure states: which failed calls make a failure state (classify), the
grids over a skill's parameters, the teacher's question and how its replies are read, how an executed retry is judged,
how a restored state is compared with the saved one, and which passing retry is the best (ranked_fixes). Standard
library only: the collection (in the BEHAVIOR-1K venv) and the label builder (system python) both import it.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from online_probes import GRIDS, PLACES, call_code  # noqa: E402
from online_probes_teacher import PHYSICAL  # noqa: E402
from probe_answer import infrastructure_error  # noqa: E402

SKILLS = ("approach", "pick", "place")
SUBJECT = {"approach": "object_name", "pick": "object_name", "place": "target_name"}

# ---------------------------------------------------------------- recovery points

PREFIX = re.compile(r"^(?:[\w.]*\.)?SkillFailure:\s*")
APPROACH_TRIGGERS = (
    ("stance_unreachable", re.compile(r"^approach: base could not get to or towards the stance \(")),
    ("out_of_view", re.compile(r"^approach: .+? out of view, base ")),
    ("beyond_reach", re.compile(r"^approach: .+? is [\d.]+ m from the base, beyond reach; base ")),
    # skills.py _out_of_steps with _doing set at line 1177; the limit hit while bringing the object back into view
    # is not a stance failure and does not count
    ("step_limit_driving", re.compile(r"^approach: stopped at its limit of \d+ simulation steps \([^)]*\) "
                                      r"while driving to the stance \(")),
)
PICK_EMPTY = re.compile(r"^pick: gripper empty after grasp candidate\(s\) \[(?P<order>[\d,\s]*)\](?P<detail>.*)$")
PICK_POINT = re.compile(r"grasp point (?P<k>\d+): the hand (?:(?P<stopped>stopped \d+ cm from it)|"
                        r"(?P<nothing>got there and closed on nothing))")
PLACE_TRIGGERS = (
    ("cannot_get_over", re.compile(r"^place: the arm cannot get over .+?: the release point is ")),
    ("target_not_in_view", re.compile(r"^place: .+? not in view; approach it first$")),
    # _locate at skills.py 1537/1539; the one after the release (1629) is caught and only reported
    ("target_not_detected", re.compile(r"^place: .+? not detected in view \(")),
    ("target_low_confidence", re.compile(r"^place: .+? detected only with low confidence$")),
)


def message_of(error: str | None) -> str:
    """The skill's message: the last non-empty line of a stderr (or of an error line), without the exception's
    module and class name."""
    lines = [ln.strip() for ln in (error or "").strip().splitlines() if ln.strip()]
    return PREFIX.sub("", lines[-1]) if lines else ""


def classify(skill: str | None, kwargs: dict | None, error: str | None) -> dict | None:
    """The recovery point a failed call makes, or None: a fixable physical failure of approach, pick or place
    on its object or target X. Not: closed on nothing, landed beside, caught on the gripper, torso not upright
    (posture: ...), already holds, the gripper is empty, fell, a missing grasp index, other step limits, objects not
    detected at the start of an approach, infrastructure errors."""
    if skill not in SUBJECT:
        return None
    msg = message_of(error)
    if not msg.startswith(f"{skill}: "):
        return None
    out = {"skill": skill, "subject": (kwargs or {}).get(SUBJECT[skill]), "message": msg}
    if skill == "approach":
        kind = next((k for k, pattern in APPROACH_TRIGGERS if pattern.search(msg)), None)
        return {**out, "kind": kind} if kind else None
    if skill == "place":
        kind = next((k for k, pattern in PLACE_TRIGGERS if pattern.search(msg)), None)
        return {**out, "kind": kind} if kind else None
    if msg.startswith("pick: no grasp candidates for "):
        return {**out, "kind": "no_grasp_candidates", "tried": []}
    m = PICK_EMPTY.match(msg)
    if not m:
        return None
    tried = [int(k) for k in re.findall(r"\d+", m.group("order"))]
    detail = m.group("detail").strip()
    if not detail:  # every candidate raised at skills.py 1259 (IK or motion), none was tried at the object
        return {**out, "kind": "grasp_not_executed", "tried": tried}
    points = list(PICK_POINT.finditer(detail))
    if points and all(p.group("stopped") for p in points):  # the hand stopped short at every grasp point
        return {**out, "kind": "hand_stopped", "tried": tried}
    return None


# ---------------------------------------------------------------- the fix grids

RING = re.compile(r"(?P<d>\d+\.\d+) m from the object, approaching (?:straight on|(?P<a>\d+) deg to the "
                  r"(?P<lr>left|right))")
EDGE = re.compile(r"(?P<d>\d+\.\d+) m out from (?P<side>the support edge|another side of the support), "
                  r"(?:at the closest point|(?P<s>\d+\.\d+) m (?P<lr>left|right) along the edge)")
TOL = {"distance": 0.011, "standoff": 0.011, "shift": 0.011, "angle": 1.0, "height": 0.011, "top": 0.011,
       "beyond": 0.011, "sideways": 0.011}  # the reports round metres to 0.01 and degrees to 1
SPREAD = {"distance": 0.15, "angle": 40.0, "standoff": 0.125, "shift": 0.15}
# Place: the policy's own call with other release heights (top: None is the target's highest visible part, a rim or
# a counter; 0.0 the floor beside it; 0.45 a low shelf or cabinet; 0.8 a counter or a high shelf) and other sideways
# offsets. In the round-1 teacher probes the rescues at "the arm cannot get over" came from top (sink 0.75-0.9,
# shelf 0.45-0.9) and sideways (+-0.2-0.25); height and beyond alone rescued 2 of 23. Ordered so that the first 8
# (the cap) cover every top at sideways 0 and the two shelf/counter tops at both sideways.
PLACE_ORDER = ((None, 0.0), (0.0, 0.0), (0.45, 0.0), (0.8, 0.0), (0.8, -0.25), (0.8, 0.25), (0.45, -0.25),
               (0.45, 0.25), (None, -0.25), (None, 0.25), (0.0, -0.25), (0.0, 0.25))


def stances(text: str | None) -> list[dict]:
    """The stances a skill report names (stances.Stance.describe): the one the base stopped at or drove towards, and
    the requested one when it was blocked. Left is positive, as the approach arguments."""
    out = []
    for m in RING.finditer(text or ""):
        angle = 0.0 if m.group("a") is None else float(m.group("a")) * (1 if m.group("lr") == "left" else -1)
        out.append({"kind": "ring", "distance": float(m.group("d")), "angle": angle})
    for m in EDGE.finditer(text or ""):
        shift = 0.0 if m.group("s") is None else float(m.group("s")) * (1 if m.group("lr") == "left" else -1)
        out.append({"kind": "edge", "standoff": float(m.group("d")), "shift": shift,
                    "side": 0 if m.group("side") == "the support edge" else 1})
    return out


def _close(a, b, arg: str) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL[arg]


def approach_grid(defaults: dict, kwargs: dict, subject: str, reported: list[dict], limit: int) -> list[dict]:
    """approach(X, <stance>) for every setting of online_probes.GRIDS (approach on the floor, approach_support on
    furniture, as the policy's call), without the policy's own setting and the variants the skill reported stopping at
    or driving towards; the settings most different from the policy's first, at most `limit`."""
    full = {**defaults, **kwargs}
    support = full.get("support")
    grid = GRIDS["approach_support" if support else "approach"]
    names = [arg for arg, _ in grid]
    settings = [dict(zip(names, values, strict=True)) for values in itertools.product(*(v for _, v in grid))]

    def reported_here(s: dict) -> bool:
        for r in reported:
            if support and r["kind"] == "edge" and r["side"] == 0 and _close(s["standoff"], r["standoff"], "standoff") \
                    and _close(s["shift"], r["shift"], "shift"):
                return True
            if not support and r["kind"] == "ring" and _close(s["distance"], r["distance"], "distance") \
                    and _close(s["angle"], r["angle"], "angle"):
                return True
        return False

    def gap(s: dict) -> float:
        return sum(abs(float(s[a]) - float(full[a] if full.get(a) is not None else s[a])) / SPREAD[a] for a in names)

    kept = [s for s in settings if not all(_close(full.get(a), s[a], a) for a in names) and not reported_here(s)]
    kept.sort(key=gap, reverse=True)  # stable: GRIDS order among equals
    return [{**kwargs, "object_name": subject, **s} for s in kept[:limit]]


def pick_grasps(kwargs: dict, subject: str, tried: list[int]) -> list[dict]:
    """pick(X, grasp=k) for the grasp candidates of online_probes.GRIDS the failed call did not try. A call without
    grasp tried every candidate there was (skills.py: order = all of them), so none is left."""
    if kwargs.get("grasp") is None:
        return []
    return [{**kwargs, "object_name": subject, "grasp": k} for k in GRIDS["pick"][0][1] if k not in tried]


def place_grid(defaults: dict, kwargs: dict, subject: str, limit: int) -> list[dict]:
    """place(X, ...) where the robot stands: the policy's call with top and sideways from PLACE_ORDER (height and
    beyond kept), without the policy's own setting, at most `limit`."""
    full = {**defaults, **kwargs}
    out = []
    for top, sideways in PLACE_ORDER:
        if _close(full.get("top"), top, "top") and _close(full.get("sideways") or 0.0, sideways, "sideways"):
            continue
        out.append({**kwargs, "target_name": subject, "top": top, "sideways": sideways})
    return out[:limit]


def setting_key(name: str, defaults: dict, kwargs: dict) -> tuple:
    """The call's skill and the arguments that make a difference (online_probes_teacher.setting: an approach uses
    distance and angle on the floor, standoff and shift at a support), rounded, for finding duplicates."""
    full = {**defaults, **kwargs}
    args = list(PHYSICAL[name])
    if name == "approach":
        args = ["support", "standoff", "shift"] if full.get("support") else ["support", "distance", "angle"]
    return (name, full.get(SUBJECT[name]), *(None if full.get(a) is None else
                                             (round(float(full[a]), 4) if isinstance(full[a], (int, float))
                                              else full[a]) for a in args))


# ---------------------------------------------------------------- the teacher

EXAMPLES = {
    "approach": "another stance for the approach (distance and angle for an object on the floor; support, standoff and "
                "shift for an object on furniture), or the approach with another support",
    "pick": "another grasp candidate, or approaching the object again from a better stance",
    "place": "other release settings (height, top, beyond, sideways), or approaching the target again from another "
             "side",
}
QUESTION = ("Before you act, a question about your next step. Your last call, {call}, failed:\n{message}\n"
            "Write up to {n} replies that fix this step: the same {what} ({subject!r}) with other arguments, from "
            "another side or with another support, for example {examples}. Then write 1 reply that gives up on "
            "{subject!r} and moves on to another object or to the next subgoal of the task. Order all the replies by "
            "your preference, the one you would choose first. Each reply is a complete reply in the usual format: "
            "Progress, Thought and exactly one <tool_call>. Start each reply with a line holding only FIX or only "
            "MOVE ON, and separate the replies with a line holding only =====. Write nothing else.")
WHAT = {"approach": "object", "pick": "object", "place": "target"}
SEPARATOR = re.compile(r"^\s*=====+\s*$", re.M)
MARK = re.compile(r"^\W*(FIX|MOVE[\s_-]*ON)\W*$", re.I)


def question(trigger: dict, code: str, n: int) -> str:
    skill = trigger["skill"]
    return QUESTION.format(call=code, message=trigger["message"], n=n, what=WHAT[skill], subject=trigger["subject"],
                           examples=EXAMPLES[skill])


def call_of(text: str | None) -> dict | None:
    """The first tool call of a reply (round2/online_probes_round2.call_of)."""
    start = (text or "").find("<tool_call>")
    if start < 0:
        return None
    try:
        call, _ = json.JSONDecoder().raw_decode(text[start + len("<tool_call>"):].lstrip())
    except ValueError:
        return None
    return call if isinstance(call, dict) else None


def trimmed(reply: str) -> str:
    """A reply up to its first tool call's closing tag (online_probes_lookahead.trimmed)."""
    end = reply.find("</tool_call>")
    return reply[:end + len("</tool_call>")].strip() if end >= 0 else reply.strip()


def parse_teacher(text: str | None) -> list[dict]:
    """The teacher's replies in its order (rank 0 first): each with its kind as marked (fix, move_on, or None when the
    marker line is missing), the reply without the marker, cut after its first tool call, and that call."""
    out = []
    for part in SEPARATOR.split(text or ""):
        lines = part.strip().splitlines()
        if not lines:
            continue
        mark = MARK.match(lines[0].strip())
        kind = None
        if mark:
            kind = "move_on" if mark.group(1).upper().startswith("MOVE") else "fix"
            lines = lines[1:]
        reply = trimmed("\n".join(lines))
        if not reply:
            continue
        out.append({"rank": len(out), "kind": kind, "reply": reply, "call": call_of(reply)})
    return out


def call_category(call: dict | None, trigger: dict, params: dict[str, set[str]]) -> tuple[str, object]:
    """What a reply's call does at the recovery point: ("fix", (skill, arguments)) when it can be run from the saved
    state and judged as a fix of X (approach, pick or place on X, arguments the skill takes, physical values in
    online_probes_teacher.PHYSICAL's ranges); ("move_on", why) when it is a valid call that leaves X (another skill or
    object); ("invalid", why) when there is no usable call (none, malformed, arguments the skill does not take or out
    of range)."""
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return "invalid", "no tool call"
    name, args = call["name"], call.get("arguments", {})
    if not isinstance(args, dict):
        return "invalid", "arguments are not an object"
    if name not in SUBJECT:
        return "move_on", f"not approach, pick or place ({name})"
    if args.get(SUBJECT[name]) != trigger["subject"]:
        return "move_on", f"other {SUBJECT[name]} ({args.get(SUBJECT[name])!r})"
    unknown = sorted(a for a in args if a not in params[name])
    if unknown:
        return "invalid", f"arguments {name} does not take: {unknown}"
    for arg, value in args.items():
        bounds = PHYSICAL[name].get(arg, "subject") if arg != SUBJECT[name] else "subject"
        if bounds == "subject" or value is None:
            continue
        if bounds is None:  # support: a name
            if not isinstance(value, str):
                return "invalid", f"{arg}={value!r} is not a name"
        elif not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                  and bounds[0] <= value <= bounds[1]):
            return "invalid", f"{arg}={value!r} is outside {bounds}"
    return "fix", (name, dict(args))


def follow_up(trigger: dict, name: str, kwargs: dict, held: str | None) -> str | None:
    """What an approach candidate is followed by before it is judged: at an approach failure the hand-off it prepares
    (online_probes.follow_up: place the held object at a place, or pick the approached thing); at a pick failure
    pick(X) with every grasp candidate; at a place failure the policy's own failed place call."""
    if name != "approach":
        return None
    if trigger["skill"] == "pick":
        return call_code("pick", {"object_name": trigger["subject"]})
    if trigger["skill"] == "place":
        return trigger["code"]
    target = kwargs.get("object_name")
    if held:
        return call_code("place", {"target_name": target}) if target in PLACES else None
    return None if target in PLACES else call_code("pick", {"object_name": target})


def judge(trigger: dict, name: str, first: dict | None, second: dict | None, follow: str | None,
          score_before: float) -> bool | None:
    """Whether an executed fix passed, None when an infrastructure failure leaves it unknown.
    approach failure: the approach returns rc 0 and its hand-off does not fail with a recovery-point error;
    pick failure: X is held afterwards (after the approach's pick for an approach candidate);
    place failure: the place returns rc 0 and the task's score rises (the policy's place after an approach).
    A pick or place candidate at another failure is judged as at that failure kind."""
    subject = trigger["subject"]
    if first is None or infrastructure_error(first) or (second is not None and infrastructure_error(second)):
        return None
    if name == "pick":
        return first.get("held") == subject
    if name == "place":
        return first["rc"] == 0 and first["score"] > score_before + 1e-6
    if name != "approach":
        return None
    if first["rc"] != 0:
        return False
    if follow is None:
        return True
    if second is None:  # the follow-up runs after every approach that returned rc 0
        return None
    if trigger["skill"] == "pick":
        return second.get("held") == subject
    if trigger["skill"] == "place":
        return second["rc"] == 0 and second["score"] > score_before + 1e-6
    follow_name = follow.split("(", 1)[0]
    return second["rc"] == 0 or classify(follow_name, {}, second.get("error")) is None


SOURCE_ORDER = {"teacher": 0, "student_sample": 1, "policy": 2, "grid": 3}  # where a fix came from, preferred first


def score_after(cand: dict) -> float:
    """The task's score after a candidate and its follow-up (kept for older callers; ranked_fixes uses
    score_counted)."""
    out = cand.get("followup") or cand.get("first") or {}
    return float(out.get("score") or 0.0)


# ---------------------------------------------------------------- what a reply does at a recovery point

FIX, GIVE_UP, OTHER = "fix", "give_up", "other"
# skills.py (_passing_over and _passed_radius): find/search(..., other_than=...) pass over detections
# within 0.6 of the object's horizontal spread of a given position, at least OTHER_THAN_MIN_M and at most OTHER_THAN_M
# (furniture spreads over about a metre). The records keep X's last position, not its spread: furniture and containers
# (PLACES) get the upper bound, anything else the lower bound, which every object's radius reaches.
OTHER_THAN_M = 1.0
OTHER_THAN_MIN_M = 0.15
LOOKS = ("find", "search")

# The judging versions: v1, the first rules; v2 adds four corrections, used for the decision test and the RL groups:
#   1 posture: an executed fix whose first call or hand-off stopped with "posture:" (the torso did not get back
#     upright), on its own or after a place's release ("place: released ... ; then posture: ...", POSTURE_REPORT), has
#     an unknown outcome (rejudged);
#   2 handoff: at an approach failure, an executed fix that passed (judge) although its hand-off did not work
#     (handoff_ok false: a pick that holds nothing, a place that did not return rc 0) has an unknown outcome
#     (rejudged; judge passed it because the hand-off's error was not a recovery-point error);
#   3 pick_grid: a dead end at a pick failure that rests on fewer than MIN_PICK_APPROACHES approach candidates with a
#     known outcome has no verdict (rejudged, dead_end_unknown);
#   4 alias: in shoes, "white cubby shelf" and "white low cabinet" are two names of one fixture (the low cabinet is the
#     shelf's seat), so a call on the other name of X, or of the support or place target the failed call named, is
#     other, not a give-up (category's aliases, fixture_aliases).
# Left as they are in v2 (sensitivity only): a detour through X's support stays a give-up; a pick that lowers the
# score stays a pass.
JUDGING = ("v1", "v2")
ALIAS = "alias"  # the first word of category's why for a call on another name of X's fixture (rule 4)
FIXTURE_ALIASES = {"shoes": (frozenset({"white cubby shelf", "white low cabinet"}),)}


def fixture_aliases(task: str | None, trigger: dict) -> frozenset[str]:
    """Rule 4 of judging v2: the other names of the fixture X is, or of the support or place target the failed call
    named (its kwargs' support and target_name), in the task's alias groups (FIXTURE_ALIASES); X's own name left out.
    Empty for other tasks and names."""
    subject = trigger.get("subject")
    kwargs = trigger.get("kwargs") if isinstance(trigger.get("kwargs"), dict) else {}
    named = {n for n in (subject, kwargs.get("support"), kwargs.get("target_name")) if isinstance(n, str) and n}
    out: set[str] = set()
    for group in FIXTURE_ALIASES.get(task or "", ()):
        for name in named & group:
            out |= group - {name}
    out.discard(subject)
    return frozenset(out)


def check_judging(judging: str) -> None:
    if judging not in JUDGING:
        raise ValueError(f"judging {judging!r}: one of {JUDGING}")


def place_target(trigger: dict, held) -> bool:
    """Whether X is where the held object was to go: a place point, or an approach to a place (PLACES) while holding
    something (the approach whose hand-off is place(X), follow_up)."""
    return trigger.get("skill") == "place" or (trigger.get("skill") == "approach" and bool(held)
                                                and trigger.get("subject") in PLACES)


def _positions(other_than) -> list[tuple[float, float]]:
    """other_than as skills.py reads it: a position [x, y(, z)] or a list of them; [] when malformed."""
    try:
        rows = other_than if isinstance(other_than[0], (list, tuple)) else [other_than]
        return [(float(p[0]), float(p[1])) for p in rows if isinstance(p, (list, tuple)) and len(p) in (2, 3)]
    except Exception:  # noqa: BLE001 - anything the skill would refuse passes over nothing
        return []


def passes_over(other_than, x_pos, subject: str | None) -> bool:
    """Whether a find or search of X's name with this other_than passes over X itself (X's last position within the
    skill's pass-over radius of a given position): it looks for another object of that name."""
    if not other_than or x_pos is None:
        return False
    try:
        x, y = float(x_pos[0]), float(x_pos[1])
    except (TypeError, ValueError, IndexError):
        return False
    radius = OTHER_THAN_M if subject in PLACES else OTHER_THAN_MIN_M
    return any(math.hypot(px - x, py - y) <= radius + 1e-9 for px, py in _positions(other_than))


def category(call: dict | None, trigger: dict, params: dict[str, set[str]], x_pos=None,
             place: bool = False, aliases: frozenset[str] | set[str] = frozenset()) -> tuple[str, str]:
    """What a reply's call does at the recovery point, (category, why):
    FIX, a call the probes run and judge as a fix of X (call_category's "fix": approach, pick or place on X with
    arguments the skill takes, values in range);
    GIVE_UP, a call that leaves X for another object or subgoal: approach, pick, place, find or search of another
    object; a find or search of X's name whose other_than passes over X (another object of that name); a release of
    the held object when X was where it was to go (place_target);
    OTHER, anything else, which nothing verifies: go_to, a find or search of X itself, done(), a call on X the probes
    cannot run, no call; with aliases (judging v2, rule 4: fixture_aliases) also a call on another name of X's
    fixture, why starting with ALIAS (empty, the default: judging v1)."""
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return OTHER, "no tool call"
    name, args = call["name"], call.get("arguments", {})
    if not isinstance(args, dict):
        return OTHER, "arguments are not an object"
    subject = trigger.get("subject")
    if name in SUBJECT:
        target = args.get(SUBJECT[name])
        if target == subject:
            kind, detail = call_category(call, trigger, params)
            return (FIX, "a fix of X") if kind == "fix" else (OTHER, f"a call on X the probes cannot run: {detail}")
        if not isinstance(target, str) or not target:
            return OTHER, f"{name} without {SUBJECT[name]}"
        unknown = sorted(a for a in args if a not in params.get(name, set(args)))
        if unknown:
            return OTHER, f"arguments {name} does not take: {unknown}"
        if target in aliases:
            return OTHER, f"{ALIAS}: {name} of {target!r}, another name of X's fixture"
        return GIVE_UP, f"{name} of another object ({target!r})"
    if name in LOOKS:
        target = args.get("object_name")
        if not isinstance(target, str) or not target:
            return OTHER, f"{name} without object_name"
        if target != subject:
            if target in aliases:
                return OTHER, f"{ALIAS}: {name} for {target!r}, another name of X's fixture"
            return GIVE_UP, f"{name} for another object ({target!r})"
        if passes_over(args.get("other_than"), x_pos, subject):
            return GIVE_UP, f"{name} for another {subject!r} (other_than passes over X)"
        return OTHER, f"{name} for X itself"
    if name == "release":
        return (GIVE_UP, "release of the held object away from X") if place else (OTHER, "release")
    return OTHER, name


def params_of(defaults: dict | None) -> dict[str, set[str]]:
    """The arguments each skill takes, from a record's defaults (r1.defaults_of: every argument but X's has one)."""
    return {name: {SUBJECT[name], *((defaults or {}).get(name) or {})} for name in SKILLS}


def setting_of(name: str | None, defaults: dict, kwargs) -> tuple | None:
    """setting_key of an approach, pick or place call from a record's defaults; None for anything else."""
    if name not in SUBJECT or not isinstance(kwargs, dict):
        return None
    try:
        return setting_key(name, (defaults or {}).get(name) or {}, kwargs)
    except (TypeError, ValueError):
        return None


def base_score(record: dict) -> float:
    """The task's score at S1 (at the end of the failed call)."""
    s1 = (record.get("s1") or {}).get("score")
    if s1 is not None:
        return float(s1)
    for c in record.get("candidates") or []:
        if c.get("score_before") is not None:
            return float(c["score_before"])
    return 0.0


def dead_end(record: dict) -> bool | None:
    """A verified dead end: at least one executed fix (of any source) has a known outcome and none passed; None when
    nothing could be judged (no candidate, or only infrastructure failures)."""
    known = [c["passed"] for c in record["candidates"]
             if c.get("source") in SOURCE_ORDER and c.get("executed") and c.get("passed") is not None]
    return (not any(known)) if known else None


def judged(record: dict, judging: str = "v1") -> dict:
    """The record judged with the v1 rules, whatever its stored action and reward say. Per candidate, in order:
    its category (FIX, GIVE_UP, OTHER; a candidate that was run, and every grid setting, is a fix of X: only fixes of X
    run) and why; for a FIX its outcome, the pass of the executed candidate with its setting (itself when it ran; None
    when none ran: over the cap, or a move-on reply that is a fix of X) and "ran", that candidate's order; its reward:
    FIX the outcome, GIVE_UP 1 at a verified dead end and 0 where a fix was verified to pass (None when no fix could be
    judged), OTHER None. Also the dead-end verdict. judging v2 (rule 4): a call on another name of X's fixture
    (fixture_aliases of the record's task and trigger) is OTHER; the outcome rules of v2 are rejudged's."""
    check_judging(judging)
    trigger = record.get("trigger") or {}
    defaults = record.get("defaults") or {}
    params = params_of(defaults)
    pos = (record.get("subject_identity") or {}).get("pos")
    place = place_target(trigger, (record.get("s1") or {}).get("held"))
    aliases = fixture_aliases(record.get("task"), trigger) if judging == "v2" else frozenset()
    cands = record.get("candidates") or []
    ran: dict[tuple, dict] = {}
    for c in cands:
        if c.get("executed"):
            key = setting_of(c.get("skill"), defaults, c.get("kwargs"))
            if key is not None:
                ran.setdefault(key, c)
    dead = dead_end(record) if cands else None
    rows = []
    for c in cands:
        row = {"order": c.get("order"), "category": OTHER, "why": "", "outcome": None, "ran": None, "reward": None}
        try:
            if c.get("executed") or c.get("source") == "grid":
                row.update(category=FIX, why="run as a fix of X" if c.get("executed") else "a grid setting")
                name, kwargs = c.get("skill"), c.get("kwargs")
            else:
                call = c.get("call") if isinstance(c.get("call"), dict) else call_of(c.get("reply"))
                cat, why = category(call, trigger, params, pos, place, aliases)
                row.update(category=cat, why=why)
                name, kwargs = (call or {}).get("name"), (call or {}).get("arguments")
            if row["category"] == FIX:
                hit = c if c.get("executed") else ran.get(setting_of(name, defaults, kwargs))
                if hit is not None:
                    row.update(outcome=hit.get("passed"), ran=hit.get("order"))
                row["reward"] = None if row["outcome"] is None else int(bool(row["outcome"]))
            elif row["category"] == GIVE_UP:
                row["reward"] = None if dead is None else int(dead)
        except Exception as exc:  # noqa: BLE001 - a malformed candidate is not judged, never a reason to stop
            row.update(category=OTHER, why=f"not judged: {exc!r}"[:200], outcome=None, ran=None, reward=None)
        rows.append(row)
    return {"candidates": rows, "dead_end": dead}


def handoff_ok(trigger: dict, cand: dict, base: float = 0.0) -> bool:
    """Whether an executed fix's hand-off worked: an approach then its hand-off, rc 0, or holding X
    after a pick hand-off (no hand-off: the approach itself); a pick, holding X; a place, rc 0 and the score rose."""
    subject = trigger.get("subject")
    first, second = cand.get("first") or {}, cand.get("followup")
    before = cand.get("score_before")
    before = base if before is None else float(before)
    skill = cand.get("skill")
    if skill == "pick":
        return first.get("held") == subject
    if skill == "place":
        return first.get("rc") == 0 and float(first.get("score") or 0.0) > before + 1e-6
    if skill != "approach" or first.get("rc") != 0:
        return False
    follow = cand.get("followup_code")
    if not follow:
        return True
    if not second:
        return False
    return second.get("held") == subject if follow.startswith("pick(") else second.get("rc") == 0


def score_counted(cand: dict, base: float) -> float:
    """The task's score after an executed fix and its hand-off, counted only when the last of them returned rc 0
    (a failed hand-off that knocks something into place is no better than S1)."""
    out = cand.get("followup") if cand.get("followup") is not None else (cand.get("first") or {})
    if out.get("rc") == 0 and out.get("score") is not None:
        return float(out["score"])
    return base


def ranked_fixes(record: dict) -> list[dict]:
    """The fixes of X that passed (judged: a reply with the setting of one that ran has that one's outcome), best
    first: the hand-off worked (handoff_ok), then the score after it (score_counted), then the
    teacher's complete replies, the student's samples, the policy's own reply, the grid (the policy's reply with
    another call), then the teacher's order, then execution order."""
    by_order = {c["order"]: c for c in record["candidates"]}
    trigger, base = record.get("trigger") or {}, base_score(record)
    found = []
    for c, row in zip(record["candidates"], judged(record)["candidates"], strict=True):
        if c.get("source") in SOURCE_ORDER and row["category"] == FIX and row["outcome"] is True \
                and by_order.get(row["ran"]) is not None:
            found.append((c, by_order[row["ran"]]))
    found.sort(key=lambda pair: (not handoff_ok(trigger, pair[1], base), -round(score_counted(pair[1], base), 6),
                                 SOURCE_ORDER[pair[0]["source"]],
                                 pair[0].get("rank") if pair[0].get("rank") is not None else 99, pair[0]["order"]))
    return [c for c, _ in found]


def rewards(record: dict) -> None:
    """Each candidate's verified reward, category and why, in place (judged): a fix of X, 1 if it
    passed and 0 if not, a reply with the setting of one that ran having that one's, None when unknown (an
    infrastructure failure, over the cap); a give-up, 1 at a verified dead end and 0 where a fix passed; anything
    else (go_to, looking for X itself, done(), no call) None: nothing verifies it. The builders judge every record
    again; these stored values are for reading the records."""
    for c, row in zip(record["candidates"], judged(record)["candidates"], strict=True):
        c.update(reward=row["reward"], category=row["category"], category_why=row["why"])


# ---------------------------------------------------------------- the builders' second look

# Outcomes the probes recorded that say nothing about the candidate. The
# builders read them as unknown (rejudged, judged_for_build); the records and the probes keep what judge() said.
RELEASE_POINT, GRASP_INDEX = "release_point", "grasp_index"  # the rules, the first word of each reason
NO_GRASP_INDEX = re.compile(r"^pick: there is no grasp candidate -?\d+;")  # skills.py 1247
NO_APPROACH = "no_approach"  # a rule on the dead end alone (no candidate's outcome changes)
# place failures whose message says to approach the target first (PLACE_TRIGGERS): the place grid only tries other
# release settings where the robot stands (place_grid), never an approach
UNSEEN_TARGET = ("target_not_in_view", "target_not_detected", "target_low_confidence")
# judging v2's rules (JUDGING above): two on a candidate's outcome, one on the dead end alone
POSTURE, HANDOFF, PICK_GRID = "posture", "handoff", "pick_grid"
POSTURE_MESSAGE = "posture:"  # skills.py: SkillFailure("posture: torso did not reach upright; ...")
# Rule 1's two messages in skills.py: _upright's own ("posture: torso did not reach upright; joint angles [...]
# rad"), and place's after the release (the object was let go over the target, then _upright raised: "place:
# released {held} over {target}; then posture: torso did not reach upright; ..."). Judging v2's rule 1 covers both.
POSTURE_REPORT = re.compile(r"(?:^|; then )posture:")
MIN_PICK_APPROACHES = 6  # rule 3: a pick failure's dead end needs this many approaches with a known outcome


def rejudged(record: dict, judging: str = "v1") -> tuple[dict, dict]:
    """A copy of the record in which some executed candidates' "passed" is None, and what changed:
    {"unknown": {order: why}, "dead_end_unknown": bool, "dead_end_why": why or None}, each why starting with its
    rule's name. Pure.
    judging v2 checks first, per executed candidate with a known outcome:
    posture: its first call's or its hand-off's message reports "posture:" (POSTURE_REPORT: at its start, or after a
    place's release, "place: released X over T; then posture: ..."; the torso did not get back upright, which says
    nothing about the fix); else handoff: at an approach failure, it passed (judge) but its hand-off did not
    work (handoff_ok false); a candidate either makes unknown is not looked at by the rules below. After the rules
    below, pick_grid (the dead end only): at a pick failure, a dead end that no rule below left unknown, with fewer than
    MIN_PICK_APPROACHES executed approaches of known outcome (of any source) once the candidate rules are applied, is
    unknown (dead_end_unknown).
    release_point: at an approach failure while the robot holds something and X is a place target (place_target), an
    approach that returned rc 0 and whose hand-off place(target_name=X), run with the place's default arguments, failed
    with "the arm cannot get over" (classify kind cannot_get_over): the default release point (top None, beyond 0) is
    out of reach at some targets (a tree's canopy, a cubby shelf) from any stance, so the hand-off says nothing about
    the approach. When a candidate became unknown by this rule and no executed candidate passed, the dead end is
    unknown as well (dead_end_unknown).
    grasp_index: a pick, or an approach's pick hand-off, that failed with "pick: there is no grasp candidate k"
    (skills.py 1247): the grid asked for a grasp index this pick did not produce.
    A candidate already unknown (an infrastructure failure) is not counted.
    no_approach (the dead end only): a place that failed with X not in view, not detected or detected
    only with low confidence (UNSEEN_TARGET) says "approach it first", but the grid only tries release settings where
    the robot stands; when no approach to X ran with a known outcome (only a teacher's reply or a student's sample
    proposes one; one stopped by an infrastructure failure tried nothing) and no executed candidate passed, the failed
    fixes never tried the remedy the skill names, so the dead end is unknown (dead_end_unknown)."""
    check_judging(judging)
    v2 = judging == "v2"
    out = copy.deepcopy(record)
    trigger = out.get("trigger") or {}
    held = (out.get("s1") or {}).get("held")
    at_place = trigger.get("skill") == "approach" and place_target(trigger, held)
    release = call_code("place", {"target_name": trigger.get("subject")})  # follow_up's hand-off: default arguments
    base = base_score(out)
    unknown: dict = {}
    for c in out.get("candidates") or []:
        if not isinstance(c, dict) or not c.get("executed") or c.get("passed") is None:
            continue
        first, second = c.get("first") or {}, c.get("followup") or {}
        failed = second.get("rc") not in (0, None)
        why = None
        posture = next((f"{where} {message_of(step.get('error'))}" for where, step in
                        (("its call:", first), ("its hand-off:", second))
                        if POSTURE_REPORT.search(message_of(step.get("error")))), None) if v2 else None
        if posture:
            why = f"{POSTURE}: the torso did not get back upright, {posture}"
        elif v2 and trigger.get("skill") == "approach" and c.get("passed") is True \
                and not handoff_ok(trigger, c, base):
            why = (f"{HANDOFF}: passed, but its hand-off {c.get('followup_code')} did not work "
                   f"(rc {second.get('rc')}, held {second.get('held')!r}): {message_of(second.get('error'))}")
        elif at_place and c.get("skill") == "approach" and first.get("rc") == 0 \
                and c.get("followup_code") == release \
                and failed and (classify("place", {}, second.get("error")) or {}).get("kind") == "cannot_get_over":
            why = f"{RELEASE_POINT}: its hand-off {release} failed: {message_of(second.get('error'))}"
        elif c.get("skill") == "pick" and first.get("rc") not in (0, None) \
                and NO_GRASP_INDEX.match(message_of(first.get("error"))):
            why = f"{GRASP_INDEX}: {message_of(first.get('error'))}"
        elif c.get("skill") == "approach" and str(c.get("followup_code") or "").startswith("pick(") and failed \
                and NO_GRASP_INDEX.match(message_of(second.get("error"))):
            why = f"{GRASP_INDEX}: its hand-off {c['followup_code']} failed: {message_of(second.get('error'))}"
        if why:
            c["passed"] = None
            unknown[c.get("order")] = why[:300]
    ran = [c for c in out.get("candidates") or [] if isinstance(c, dict) and c.get("executed")]
    passed = any(c.get("passed") is True for c in ran)
    dead_why = None
    if any(w.startswith(RELEASE_POINT) for w in unknown.values()) and not passed:
        dead_why = f"{RELEASE_POINT}: a fix's hand-off failed only at the default release point"
    elif trigger.get("skill") == "place" and trigger.get("kind") in UNSEEN_TARGET and not passed and not any(
            c.get("skill") == "approach" and c.get("passed") is not None for c in ran):
        dead_why = f"{NO_APPROACH}: the place's target was not seen well and no approach to it was run"
    if v2 and dead_why is None and trigger.get("skill") == "pick" and out.get("candidates") \
            and dead_end(out) is True:
        n = sum(1 for c in ran if c.get("skill") == "approach" and c.get("passed") is not None)
        if n < MIN_PICK_APPROACHES:
            dead_why = (f"{PICK_GRID}: a dead end at a pick failure with {n} approach(es) of known outcome "
                        f"(fewer than {MIN_PICK_APPROACHES})")
    return out, {"unknown": unknown, "dead_end_unknown": dead_why is not None, "dead_end_why": dead_why}


def cannot_run(call: dict | None, held) -> str | None:
    """Why a give-up's call cannot run in the state of the recovery point, None when it can: a pick while
    holding something (skills.py: "pick: gripper already holds"), a place while nothing is held ("place: the gripper is
    empty"), a call on the held object itself (approach, pick, place, find or search naming it: it is in the hand)."""
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        return None
    name, args = call.get("name"), call["arguments"]
    if name == "pick" and held:
        return f"a pick while holding {held!r}"
    if name == "place" and not held:
        return "a place while nothing is held"
    target = args.get(SUBJECT[name]) if name in SUBJECT else args.get("object_name") if name in LOOKS else None
    if held and target == held:
        return f"{name} of the held object {held!r}"
    return None


def judged_for_build(record: dict, rejudge: bool = True, judging: str = "v1") -> dict:
    """judged() as the builders use it: judged on rejudged()'s copy (rejudge False: on the record as the
    probes judged it); a dead end that copy leaves unknown (dead_end_unknown: rules release_point and no_approach, and
    in judging v2 pick_grid) has no verdict and no give-up a reward; a give-up that cannot run (cannot_run, when the
    record says what was held at S1) has no reward either, why under the row's "cannot_run"; what rejudged changed
    under "rejudge". judging v2 needs rejudge (its outcome rules are rejudged's)."""
    check_judging(judging)
    if judging != "v1" and not rejudge:
        raise ValueError(f"judging {judging} needs the second look (rejudge): its outcome rules are rejudged's")
    view, info = rejudged(record, judging) if rejudge else (record, {"unknown": {}, "dead_end_unknown": False,
                                                                     "dead_end_why": None})
    out = judged(view, judging)
    if info["dead_end_unknown"]:
        out["dead_end"] = None
    s1 = record.get("s1")
    for c, row in zip(view.get("candidates") or [], out["candidates"], strict=True):
        if row["category"] != GIVE_UP:
            continue
        if info["dead_end_unknown"]:
            row["reward"] = None
        why = cannot_run(c.get("call") if isinstance(c.get("call"), dict) else call_of(c.get("reply")), s1["held"]) \
            if isinstance(s1, dict) and "held" in s1 else None
        if why:
            row.update(reward=None, cannot_run=why)
    out["rejudge"] = info
    return out


# ---------------------------------------------------------------- fidelity of a restore

# A restore is checked against the saved state with physical tolerances (FIDELITY_TOL): an approach plans its
# stance with 0.2 m tolerance (STANCE_TOL_M) and re-plans from where the base is, and a pick re-detects the object
# and plans its grasp on the current point cloud, so a centimetre of the base or a few degrees of a rolling egg do
# not decide a fix's outcome; the drift is recorded per restore, and the task score must be identical. The camera
# check only catches a gross error (a camera in another room). The held object is compared in the hand (held_pos,
# held_rot) and left out of the world-frame comparison when the measured objects name it (held_entries;
# recover_probes.measure's objects() records each object's name for that). STRICT_TOL holds stricter values.
FIDELITY_TOL = {"base_pos": 0.03, "base_rot": 0.02, "joints": 0.03, "object_pos": 0.01, "object_rot": 0.1,
                "held_pos": 0.01, "held_rot": 0.03, "score": 1e-6, "render_mean": 30.0, "render_frac": 1.0}
STRICT_TOL = {"base_pos": 1e-3, "base_rot": 1e-3, "joints": 1e-4, "object_pos": 1e-3, "object_rot": 1e-3,
              "held_pos": 2e-3, "held_rot": 5e-3, "score": 1e-6, "render_mean": 1.0, "render_frac": 0.02}  # the first
MEMORY_KEYS = ("_pos", "_points", "_held", "_placed", "_sizes")


def digest(value) -> str:
    """A hash of a plain value: numbers, strings, lists, dicts, numpy arrays and torch tensors by value."""
    h = hashlib.sha256()

    def feed(v) -> None:
        if v is None or isinstance(v, (bool, int, float, str)):
            h.update(f"{type(v).__name__}:{v!r};".encode())
        elif isinstance(v, (bytes, bytearray)):
            h.update(bytes(v))
        elif isinstance(v, dict):
            h.update(b"{")
            for k in sorted(v, key=repr):
                feed(k)
                feed(v[k])
            h.update(b"}")
        elif isinstance(v, (list, tuple)):
            h.update(b"[")
            for x in v:
                feed(x)
            h.update(b"]")
        elif hasattr(v, "detach"):  # torch
            feed(v.detach().cpu().numpy())
        elif hasattr(v, "tobytes") and hasattr(v, "dtype"):  # numpy
            h.update(f"{v.dtype}{getattr(v, 'shape', ())}".encode() + v.tobytes())
        else:
            h.update(repr(v).encode())

    feed(value)
    return h.hexdigest()


def quat_angle(a: list[float], b: list[float]) -> float:
    dot = min(1.0, abs(sum(x * y for x, y in zip(a, b, strict=True))))
    return 2.0 * math.acos(dot)


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def relative_pose(hand_pos: list[float], hand_quat: list[float], pos: list[float], quat: list[float]) -> dict:
    """An object's pose in the hand's frame (quaternions x, y, z, w as OmniGibson's)."""
    inv = [-hand_quat[0], -hand_quat[1], -hand_quat[2], hand_quat[3]]
    d = [p - h for p, h in zip(pos, hand_pos, strict=True)]
    rotated = quat_mul(quat_mul(inv, [*d, 0.0]), hand_quat)[:3]
    return {"rel_pos": [round(v, 6) for v in rotated], "rel_quat": [round(v, 6) for v in quat_mul(inv, quat)]}


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def joint_gap(x: float, y: float) -> float:
    """|x - y| without whole turns (a restore was voided by "joint 5 differs by 6.28e+00" with the camera
    image unchanged): joint 5 is the base's yaw joint, which is continuous, so a restore can bring it back a
    full turn off at the same pose. A revolute joint a whole turn off puts its link at the same pose; the base's
    position and heading are compared on their own (compare's "base"), and every other joint's range is shorter than
    a turn, so taking whole turns out lets no real difference pass."""
    d = abs(x - y) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def held_entries(a, b, name) -> set[str]:
    """The keys of the task objects, saved (a) and now (b), that are the held object `name` in both states.
    recover_probes.measure records the held object by its name (held(): obj.name, e.g. "easter_egg_180") and
    keys the task objects by their BDDL scope names (objects(): "easter_egg.n.01_2"); the scene's inst_to_name maps
    one to the other with no rule to read off (hiding_Easter_eggs: n.01_1 is easter_egg_181, n.01_2 180, n.01_3 179),
    so an entry is the held object only when it carries the object's name ("name": entity.name, as held() reads it).
    Entries without a name (an older measure), or no held object: none, and every object is compared as before."""
    if not isinstance(name, str) or not name or not isinstance(a, dict) or not isinstance(b, dict):
        return set()
    return {k for k in set(a) & set(b) if isinstance(a[k], dict) and isinstance(b[k], dict)
            and a[k].get("name") == name and b[k].get("name") == name}


def compare(ref: dict, now: dict, tol: dict | None = None, render_check: str = "tolerance") -> list[str]:
    """How a restored state differs from the saved one, one line per difference; empty when it is faithful.
    Base pose, every joint (the restore's holding step moves joints by about 1e-5), the held object and its pose in
    the hand, every task object's pose (the held object's in the hand only, when the objects name it: held_entries),
    the task's score, the skills' object memory (exact), the step counts (the low-level one may be one holding step
    ahead) and the camera image (tolerance: mean and share of changed pixels; exact: the hash). An item that could not
    be read in the saved state is not compared; one that could be read then and not now is a difference."""
    tol = {**FIDELITY_TOL, **(tol or {})}
    diffs: list[str] = []
    in_hand = None  # the object whose pose in the hand is compared below: not again in the world's frame (F04)

    def unreadable(key: str) -> bool:
        a, b = ref.get(key), now.get(key)
        if isinstance(a, dict) and "error" in a:
            return True  # not readable in the saved state either: not compared
        if isinstance(b, dict) and "error" in b:
            diffs.append(f"{key}: not readable after the restore ({b['error']})")
            return True
        return False

    if ref.get("base") is not None and not unreadable("base"):
        b = now.get("base") or {}
        if not b:
            diffs.append("base: missing")
        else:
            d, r = _dist(ref["base"]["pos"], b["pos"]), quat_angle(ref["base"]["quat"], b["quat"])
            if d > tol["base_pos"] or r > tol["base_rot"]:
                diffs.append(f"base: moved {d:.2e} m, turned {r:.2e} rad")
    if ref.get("joints") is not None and not unreadable("joints"):
        a, b = ref["joints"], now.get("joints") or []
        if len(a) != len(b):
            diffs.append(f"joints: {len(a)} saved, {len(b)} now")
        else:
            worst = max((joint_gap(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
            if worst > tol["joints"]:
                i = max(range(len(a)), key=lambda k: joint_gap(a[k], b[k]))
                diffs.append(f"joints: joint {i} differs by {worst:.2e}")
    if "held" in ref and not unreadable("held"):
        a, b = ref["held"], now.get("held")
        if (a is None) != (b is None) or (a and b and a["name"] != b["name"]):
            diffs.append(f"held: {a and a['name']!r} saved, {b and b['name']!r} now")
        elif a and b:
            in_hand = a["name"]
            d, r = _dist(a["rel_pos"], b["rel_pos"]), quat_angle(a["rel_quat"], b["rel_quat"])
            if d > tol["held_pos"] or r > tol["held_rot"]:
                diffs.append(f"held: {a['name']} moved in the hand by {d:.2e} m, {r:.2e} rad")
    if ref.get("objects") is not None and not unreadable("objects"):
        a, b = ref["objects"], now.get("objects") or {}
        if set(a) != set(b):
            diffs.append(f"objects: {sorted(set(a) ^ set(b))} not in both")
        skip = held_entries(a, b, in_hand)
        for key in sorted(set(a) & set(b)):
            if key in skip:  # the held object: its pose in the hand was compared above
                continue
            if "error" in a[key]:
                continue
            if "error" in b[key]:
                diffs.append(f"object {key}: not readable after the restore ({b[key]['error']})")
                continue
            d, r = _dist(a[key]["pos"], b[key]["pos"]), quat_angle(a[key]["quat"], b[key]["quat"])
            if d > tol["object_pos"] or r > tol["object_rot"]:
                diffs.append(f"object {key}: moved {d:.2e} m, turned {r:.2e} rad")
    for key in MEMORY_KEYS:
        if key in (ref.get("memory") or {}) and (now.get("memory") or {}).get(key) != ref["memory"][key]:
            diffs.append(f"memory {key}: differs")
    if ref.get("steps") is not None:
        a, b = ref["steps"], now.get("steps") or {}
        if b.get("low") is None or not 0 <= b["low"] - a["low"] <= 1:
            diffs.append(f"step count: {a['low']} saved, {b.get('low')} now (one holding step allowed)")
        if a.get("env") is not None and b.get("env") != a["env"]:
            diffs.append(f"env step count: {a['env']} saved, {b.get('env')} now")
    if ref.get("score") is not None and now.get("score") is not None \
            and abs(float(now["score"]) - float(ref["score"])) > tol["score"]:
        diffs.append(f"score: {ref['score']} saved, {now['score']} now")
    if render_check != "off" and ref.get("render") is not None and not unreadable("render"):
        a, b = ref["render"], now.get("render") or {}
        if render_check == "exact":
            if a.get("sha") != b.get("sha"):
                diffs.append("render: hash differs")
        else:
            diff = b.get("diff") or {}
            if not diff.get("same_shape", False):
                diffs.append(f"render: shape {a.get('shape')} saved, {b.get('shape')} now")
            elif diff["mean"] > tol["render_mean"] or diff["frac"] > tol["render_frac"]:
                diffs.append(f"render: mean change {diff['mean']:.3f}/255, {diff['frac']:.2%} of pixels changed")
    return diffs


def drift(ref: dict, now: dict) -> dict:
    """How far a restored state is from the saved one, as numbers (compare() decides, this only
    records): base position (m) and turn (rad), the largest joint difference, the largest task-object move (m, which
    object) and turn (rad), the held object's move in the hand (m, rad; when the objects name it, it is left out of
    the task objects' moves, held_entries). An item unreadable in either state is left out."""
    def readable(key: str) -> bool:
        a, b = ref.get(key), now.get(key)
        return a is not None and b is not None and not (isinstance(a, dict) and "error" in a) \
            and not (isinstance(b, dict) and "error" in b)

    out: dict = {}
    in_hand = None  # the object whose move in the hand is recorded below: not among the task objects' moves (F04)
    if readable("base"):
        out["base_pos_m"] = round(_dist(ref["base"]["pos"], now["base"]["pos"]), 5)
        out["base_rot_rad"] = round(quat_angle(ref["base"]["quat"], now["base"]["quat"]), 5)
    if readable("joints") and len(ref["joints"]) == len(now["joints"]):
        out["joints_max"] = round(max((joint_gap(x, y) for x, y in zip(ref["joints"], now["joints"], strict=True)),
                                      default=0.0), 5)
    if readable("held") and isinstance(ref["held"], dict) and isinstance(now["held"], dict) \
            and ref["held"].get("name") == now["held"].get("name"):
        out["held_pos_m"] = round(_dist(ref["held"]["rel_pos"], now["held"]["rel_pos"]), 5)
        out["held_rot_rad"] = round(quat_angle(ref["held"]["rel_quat"], now["held"]["rel_quat"]), 5)
        in_hand = ref["held"].get("name")
    if readable("objects"):
        skip = held_entries(ref["objects"], now["objects"], in_hand)
        moves = [(_dist(a["pos"], now["objects"][k]["pos"]), quat_angle(a["quat"], now["objects"][k]["quat"]), k)
                 for k, a in ref["objects"].items()
                 if k not in skip and "error" not in a and "error" not in now["objects"].get(k, {"error": "missing"})]
        if moves:
            worst = max(moves)
            out.update(objects_pos_max_m=round(worst[0], 5), objects_pos_max_of=worst[2],
                       objects_rot_max_rad=round(max(m[1] for m in moves), 5))
    return out


def image_diff(a, b) -> dict:
    """Mean absolute change (of 255) and the share of pixels whose largest channel change is over 2, for numpy
    images; the hash comparison is kept apart (compare(render_check="exact"))."""
    import numpy as np

    if a is None or b is None or getattr(a, "shape", None) != getattr(b, "shape", None):
        return {"same_shape": False}
    d = np.abs(np.asarray(a).astype(np.int16) - np.asarray(b).astype(np.int16))
    per_pixel = d.max(axis=-1) if d.ndim == 3 else d
    return {"same_shape": True, "mean": float(d.mean()), "frac": float((per_pixel > 2).mean()), "max": int(d.max()),
            "exact": bool(not d.any())}


# ---------------------------------------------------------------- targets

def swap_call(reply: str, name: str, kwargs: dict, defaults: dict) -> str | None:
    """The reply with its first tool call made the given call, the rest unchanged: the call's own key order kept,
    a new argument appended only when it is not the skill's default, an integer written as an integer where the
    reply had one; None when the reply has no tool call."""
    start = reply.find("<tool_call>")
    if start < 0:
        return None
    begin = start + len("<tool_call>")
    body = reply[begin:]
    lead = len(body) - len(body.lstrip())
    try:
        call, end = json.JSONDecoder().raw_decode(body.lstrip())
    except ValueError:
        return None
    old = call.get("arguments") if isinstance(call, dict) and isinstance(call.get("arguments"), dict) else {}

    def written(key: str, value):
        if isinstance(value, float) and value.is_integer() and isinstance(old.get(key), int) \
                and not isinstance(old.get(key), bool):
            return int(value)
        return round(value, 4) if isinstance(value, float) else value

    args = {}
    for key in old:
        if key in kwargs:
            args[key] = written(key, kwargs[key])
    for key, value in kwargs.items():
        if key not in old and not (key in defaults and defaults[key] == value):
            args[key] = written(key, value)
    new = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    tail = body.lstrip()[end:]
    return reply[:begin] + body[:lead] + new + tail
