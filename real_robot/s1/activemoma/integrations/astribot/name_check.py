"""What a detection is, as a vision-language model sees it.

SAM3 judges a name by the look in the image alone, without size or surroundings: at the start of one run it gave a yellow
folder at the edge of the view 0.78 for "yellow block", in another a highlighter on the carpet 0.40. The VLM served
beside the policy (scripts/astribot_serve_5090.sh: the base Qwen3-VL-8B) is shown the view with the candidate boxed and
the area round it enlarged, and asked first what the thing is, without the name (asked with the name, it said yes to the
folder too), then whether a thing so described is the named one (IS_IT below). On the
frames of three runs this left out the folder ("yellow plastic container lid", "yellow lamp shade") and the
highlighter, and kept every real block ("yellow LEGO brick ...", far off "small yellow rectangular object") and every
plate.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from typing import Any

import numpy as np

URL = os.environ.get("ASTRIBOT_VLM_URL", "http://127.0.0.1:8131/v1/chat/completions")
MODEL = os.environ.get("ASTRIBOT_VLM_MODEL", "base")
CROP_PX = 512  # the enlarged area's width: what was tried on those frames, 0.1-0.3 s a question
TIMEOUT_S = 30.0
# Asked for the kind of object, not only its colour: asked only what the thing is, the model's answer for the folder
# changed with the enlarged area 4 pixels larger ("yellow object on top of box", which could be anything yellow, then
# "yellow lamp shade"); asked so, its answers held for every candidate on those frames, three sizes of that area each.
# And its colour: asked only for the kind, the blue plate 4.6 m off at the start came back as a
# "circular electronic device" and was left out, three searches long; asked for the kind and its colour, "circular blue
# plastic lid" and "round blue plastic plate", kept (with the enlarged area 10 pixels larger, "round white plate with blue
# rim", not). The folder and the cup of the first two runs stayed left out at all three sizes ("yellow plastic ruler",
# "yellow plastic cup"), every real brick kept. Asked for the colour first, the folder became "yellow cardboard box corner"
# at one size and was kept. Still left out: the plate 33 by 11 pixels with the bricks beside it, "yellow bowl of food".
WHAT = ("The first image is a robot's camera view; the second is the area around the red box in it, enlarged. "
        "What object is inside the red box? Name the kind of object, not only its colour, and its colour, in at most six "
        "words.")
# Then, in words alone, whether the thing so described is the thing named. Asked whether it "could be" one:
# of the 49 candidates of two days' runs (what the model had called them, marked by hand), that kept 10 of the
# 26 that were not the thing named (the pantry's yellow backsplash as a "yellow block", which one run then drove
# towards; a yellow sponge, a package and a fruit as a LEGO brick) and left out 1 of the 23 that were. Asked whether it
# "is" one: 2 of the 26, and 2 of the 23 (a cube it calls pink from afar and red from near, as a "pink block"; a plate
# 4.6 m off that it had called a "circular electronic device", which neither wording keeps: there the first answer was
# what was wrong, and a better view asks again).
IS_IT = 'A camera shows a thing described as "{seen}". Is that thing a {name}? Answer with one word: yes or no.'
# What the view can tell of a thing seen from afar, with no depth on it. From 4 to 5 m a 5 cm cube is some
# ten pixels across, and what the model calls it is a guess that changes with the enlarged area: the green cube of one run
# "small green rectangular object", "green rectangular soap dish", "small rectangular green dish soap bottle";
# the purple one of another "square QR code sticker", "square coaster". IS_IT says no to each, the cubes are left
# out, and those runs found none from their start. What the model sees well it calls the same at every size of that
# area: the pantry's yellow backsplash, the plants down the corridor, a white wall, the carpet, the table, a cube from 3
# m. So when IS_IT says no of a thing seen from afar, the model is asked what it is at three more sizes of the enlarged
# area (AGAIN) and then, in words, whether its answers agree on the kind of object (AGREE). Agreeing, its no stands. Not
# agreeing, the view does not tell what the thing is: UNTOLD, neither the thing named nor left out for good, and search
# goes nearer to look again (skills.search). On 61 things and names marked by hand in five real frames
# of the robot: every large area of one colour left out (seven boxes on plants, the
# backsplash, carpet, wall, door, glass partition), the cubes from 4 and 5 m untold, from 3 m and 0.5 m taken; the two
# wrong were IS_IT's own yes ("green cube on blue plate" as a blue plate, a part of the backsplash as a yellow block).
# Of three wordings of AGREE on 19 sets of answers this one read 18 as a person does (the other two 17 and 18, one of
# them calling the row of plants not the same). No colour is asked (a path by the colour
# word, 35c51ae, took a plant for a green cube and a part of the backsplash for a yellow cube).
AGREE = ('A camera looked at one thing {n} times. Each time it was asked what the thing is, and the answers were: {listed}. '
         'Do the answers agree on what kind of object it is? Answer with one word: yes or no.')
AGAIN = (0.75, 1.25, 1.5)  # the enlarged area's width and height times these, for the further looks: what was tried
UNTOLD = "untold"  # the check's third answer
# What the model can see of a thing at all. It reads an image as tokens of TOKEN_PX by TOKEN_PX pixels
# (Qwen3-VL: patches of 16 pixels merged two by two; the served model's preprocessor_config.json and config.json), and
# the enlarged area is shown CROP_PX wide. A thing less than MIN_TOKENS of them across is one blob to it, a colour with
# no shape: what it then calls the thing is no ground for a "no", however often it says the same. In 19 runs of one day,
# six times the real green or purple cube, 11 to 16 pixels across from 4 to 5 m (1.1 to 1.6 tokens), was called
# "small green rectangular object" at all four sizes, IS_IT said no, the answers agreed, and the cube was left out for
# good; search then went to other table tops (96 s and 136 s in one run, 114 s and 122 s in two others). Tried
# offline on those and on 61 hand-marked things of earlier runs:
# the far real things kept went from 23 to 29 of 29, the hand-marked ones stayed 59 of 61 right (four small boxes on a
# plant, the carpet and the counter go from left out to "look from nearer", which was marked right for them too). Asking
# the model in words instead ("could it be one seen from close by", "does this name a kind of object") was worse on
# both sets (review_night/could_experiment.py, kind_experiment.py).
TOKEN_PX, MIN_TOKENS = 32, 2


def _image(img) -> dict[str, Any]:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


def _ask(content: list, max_tokens: int, url: str, model: str, timeout: float) -> str:
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as reply:
        return str(json.load(reply)["choices"][0]["message"]["content"]).strip()


def init_name_check(url: str = URL, model: str = MODEL, timeout: float = TIMEOUT_S):
    """A callable (rgb, box, name, around, far=False) -> (whether the model takes the thing in `box` (x0, y0, x1, y1) for
    `name`, or None when the model cannot be asked; what the model calls it, or why it could not be asked). `around`: the
    image area to show enlarged. With `far` (a thing with no depth on it), the first may also be UNTOLD: not the thing
    named as the model calls it, and either the enlarged area shows it less than MIN_TOKENS of the model's image tokens
    across, or its answers at other sizes of that area do not agree on what it is. The callable's
    `tells_far` says that it takes `far`. None with ASTRIBOT_NAME_CHECK=off (the tests)."""
    if os.environ.get("ASTRIBOT_NAME_CHECK", "on").strip().lower() in ("off", "0", "false", "no"):
        return None
    from PIL import Image, ImageDraw

    def check(rgb: np.ndarray, box: tuple[int, int, int, int], name: str, around: tuple[int, int, int, int],
              far: bool = False) -> tuple[bool | str | None, str]:
        try:
            x0, y0, x1, y1 = box
            full = Image.fromarray(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))
            ImageDraw.Draw(full).rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=(255, 0, 0), width=3)

            def what(area: tuple[int, int, int, int]) -> str:
                crop = full.crop(area)
                crop = crop.resize((CROP_PX, max(1, round(CROP_PX * crop.height / max(crop.width, 1)))), Image.BICUBIC)
                return _ask([_image(full), _image(crop), {"type": "text", "text": WHAT}], 20, url, model, timeout)

            seen = what(around)
            if _ask([{"type": "text", "text": IS_IT.format(seen=seen, name=name)}], 3, url, model, timeout).lower().startswith("yes"):
                return True, seen
            if not far:
                return False, seen
            shown = CROP_PX * (max(x1 - x0, y1 - y0) + 1) / max(around[2] - around[0], 1)  # the thing, in the enlarged area
            if shown < MIN_TOKENS * TOKEN_PX:
                return UNTOLD, f"{seen.rstrip('.')} (shown {shown / TOKEN_PX:.1f} of the model's image tokens across: too few to tell a kind)"
            cx, cy = (around[0] + around[2]) / 2, (around[1] + around[3]) / 2
            half_w, half_h = (around[2] - around[0]) / 2, (around[3] - around[1]) / 2
            answers = [seen] + [what((max(int(cx - f * half_w), 0), max(int(cy - f * half_h), 0),
                                      min(int(cx + f * half_w), full.width), min(int(cy + f * half_h), full.height)))
                                for f in AGAIN]
            listed = "; ".join('"' + a.rstrip(".") + '"' for a in answers)
            agree = _ask([{"type": "text", "text": AGREE.format(n=len(answers), listed=listed)}], 3, url, model, timeout)
            if agree.lower().startswith("yes"):
                return False, seen
            return UNTOLD, " | ".join(a.rstrip(".") for a in answers)
        except Exception as exc:  # the model's server down or slow: SAM3 alone decides, as before
            return None, f"{type(exc).__name__}: {exc}"

    check.tells_far = True
    return check


# Where what place let go lies, as the VLM sees the view: asked of real frames from the robot, it said "on plate" or
# "inside the plate" for each cube and block resting on a plate, and "left of plate", "above plate" (in the gripper),
# "below plate" (on the table in front), "on floor" for each that was not, nine of nine.
WHERE = "Where is the thing inside the red box, relative to the {target}? Answer in a few words."
ON = "Is the thing inside the red box resting on the {target}? Answer with one word: yes or no."


def init_on_check(url: str = URL, model: str = MODEL, timeout: float = TIMEOUT_S):
    """A callable (rgb, box, target) -> (whether the thing in `box` rests on `target` as the model sees the view, or None
    when the model cannot be asked; where the model says it lies relative to `target`, or why it could not be asked).
    None with ASTRIBOT_NAME_CHECK=off (the tests)."""
    if os.environ.get("ASTRIBOT_NAME_CHECK", "on").strip().lower() in ("off", "0", "false", "no"):
        return None
    from PIL import Image, ImageDraw

    def check(rgb: np.ndarray, box: tuple[int, int, int, int], target: str) -> tuple[bool | None, str]:
        try:
            x0, y0, x1, y1 = box
            full = Image.fromarray(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))
            ImageDraw.Draw(full).rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=(255, 0, 0), width=3)
            where = _ask([_image(full), {"type": "text", "text": WHERE.format(target=target)}], 20, url, model, timeout)
            on = _ask([_image(full), {"type": "text", "text": ON.format(target=target)}], 3, url, model, timeout)
            return on.lower().startswith("yes"), where.rstrip(".")
        except Exception as exc:  # the model's server down or slow: the depth check decides, as before
            return None, f"{type(exc).__name__}: {exc}"

    return check


# How many of a name lie on a target, as the VLM counts them: in one run the second brick landed against the first,
# the camera's masks of the two were taken for one, and place said "placement unconfirmed"; the policy then searched on to
# the end. On that run's frames the model counted the bricks on the plate right every time: none before any place, one after
# the first, two after the second (five frames).
COUNT = ("The first image is a robot's camera view; the second is the area around the red box in it, enlarged. How many "
         "{name}s are on the {target} inside the red box? Count each separate one. Answer with a number only.")


def init_count_check(url: str = URL, model: str = MODEL, timeout: float = TIMEOUT_S):
    """A callable (rgb, box, name, target) -> (how many `name` the model counts on `target` in `box`, or None when it
    cannot be asked or answers with no number; its answer, or why it could not be asked). None with
    ASTRIBOT_NAME_CHECK=off (the tests)."""
    if os.environ.get("ASTRIBOT_NAME_CHECK", "on").strip().lower() in ("off", "0", "false", "no"):
        return None
    from PIL import Image, ImageDraw

    def count(rgb: np.ndarray, box: tuple[int, int, int, int], name: str, target: str) -> tuple[int | None, str]:
        try:
            x0, y0, x1, y1 = box
            full = Image.fromarray(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))
            ImageDraw.Draw(full).rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=(255, 0, 0), width=3)
            pad = max(x1 - x0, y1 - y0) // 2  # the target and as much again round it
            crop = full.crop((max(0, x0 - pad), max(0, y0 - pad), min(full.width, x1 + pad), min(full.height, y1 + pad)))
            crop = crop.resize((CROP_PX, max(1, round(CROP_PX * crop.height / max(crop.width, 1)))), Image.BICUBIC)
            answer = _ask([_image(full), _image(crop), {"type": "text", "text": COUNT.format(name=name, target=target)}],
                          5, url, model, timeout)
            number = re.search(r"\d+", answer)
            return (int(number.group()) if number else None), answer
        except Exception as exc:  # the model's server down or slow: not counted, as before
            return None, f"{type(exc).__name__}: {exc}"

    return count


# Whether the task is done, as the VLM sees it: first what lies on the target, the target boxed and enlarged as for
# COUNT, in the model's own words; then the task line judged on those words alone. Asked of the whole view in one word,
# it said "not done" with both bricks on the plate in one run (two of four frames of that run wrong), and the
# policy checked on three more calls; asked so, it was right on ten of eleven frames of three runs
# (the other: the second brick looked orange, "two yellow" not met).
ON_TARGET = ("The first image is a robot's camera view; the second is the area around the red box in it, enlarged. Say "
             "briefly what lies on the {target} inside the red box, and how many of each.")
DONE = 'A robot\'s task: "{task}". What its camera shows on the {target}: "{seen}". Is the task complete? Answer with one ' \
       "word: yes or no."


# The task line judged on what the robot itself has put where in the run, in the names the policy gave the things. DONE
# goes by the words the model finds for what lies on the target, and those change with the view: the same two foam cubes were "two
# cubes" on the plate in one run (done: yes) and "two rectangular erasers: one green and one purple" in another.
# What the robot put down it knows by having done it; each is pointed at in the view and asked of with ON, no name said
# (skills._task_as_seen, _each_seen_on). Tried and left (21 cases from seven runs' logs): the record added to
# DONE's own question said "complete" after the first cube alone (8 of 21 wrong) or with one of them gone from the plate; asked in
# words whether the camera's description accounts for the things put there, the model did not take "erasers" for the cubes either.
BY_RECORD = ('A robot\'s task: "{task}". What the robot has put where in this run: {record}. Is the task complete? Answer '
             "with one word: yes or no.")


def init_record_check(url: str = URL, model: str = MODEL, timeout: float = TIMEOUT_S):
    """A callable (task, record) -> whether `task` is complete with the things of `record` ((object, target) pairs, in the
    policy's names) lying where the robot put them, as the model judges the task line; None when it cannot be asked.
    None with ASTRIBOT_NAME_CHECK=off (the tests)."""
    if os.environ.get("ASTRIBOT_NAME_CHECK", "on").strip().lower() in ("off", "0", "false", "no"):
        return None

    def check(task: str, record: list) -> bool | None:
        try:
            # How many of each lie where, counted here and said as a number. Said one by one ("the yellow cube on the
            # blue plate; the purple cube on the blue plate; the yellow cube on the blue plate") the model did not
            # count them (18 records for two- and three-cube task lines): "put the two yellow cubes and the
            # purple cube onto the blue plate" was complete with one yellow and the purple one put there and not
            # complete with all three, "put the three cubes ..." complete with two things named "cube"; said as
            # counts, 18 of 18 right, and 15 more records as before.
            counts: dict[tuple[str, str], int] = {}
            for thing, target in record:
                counts[(thing, target)] = counts.get((thing, target), 0) + 1
            said = "; ".join(f"{n} {thing}{'' if n == 1 else 's'} on the {target}" for (thing, target), n in counts.items())
            answer = _ask([{"type": "text", "text": BY_RECORD.format(task=task, record=said)}], 3, url, model, timeout)
            return answer.lower().startswith("yes")
        except Exception:  # the model's server down or slow: no word on it
            return None

    return check


def init_done_check(url: str = URL, model: str = MODEL, timeout: float = TIMEOUT_S):
    """A callable (rgb, box, target, task) -> (whether `task` looks done by what lies on `target` in `box`, or None when
    the model cannot be asked; what it says lies there, or why it could not be asked). None with
    ASTRIBOT_NAME_CHECK=off (the tests)."""
    if os.environ.get("ASTRIBOT_NAME_CHECK", "on").strip().lower() in ("off", "0", "false", "no"):
        return None
    from PIL import Image, ImageDraw

    def check(rgb: np.ndarray, box: tuple[int, int, int, int], target: str, task: str) -> tuple[bool | None, str]:
        try:
            x0, y0, x1, y1 = box
            full = Image.fromarray(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))
            ImageDraw.Draw(full).rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=(255, 0, 0), width=3)
            pad = max(x1 - x0, y1 - y0) // 2  # the target and as much again round it, as for COUNT
            crop = full.crop((max(0, x0 - pad), max(0, y0 - pad), min(full.width, x1 + pad), min(full.height, y1 + pad)))
            crop = crop.resize((CROP_PX, max(1, round(CROP_PX * crop.height / max(crop.width, 1)))), Image.BICUBIC)
            seen = " ".join(_ask([_image(full), _image(crop), {"type": "text", "text": ON_TARGET.format(target=target)}],
                                 80, url, model, timeout).split())
            answer = _ask([{"type": "text", "text": DONE.format(task=task, target=target, seen=seen)}], 3, url, model, timeout)
            return answer.lower().startswith("yes"), seen
        except Exception as exc:  # the model's server down or slow: no word on it, as before
            return None, f"{type(exc).__name__}: {exc}"

    return check

