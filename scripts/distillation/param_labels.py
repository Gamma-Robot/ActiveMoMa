#!/usr/bin/env python3
"""Verified skill parameterization, step 2: the teacher answers each state of param_rows.py --out again, told what the
executed runs there showed; the note goes only into the request, and the training row keeps the student's messages.
--kinds chooses the corrections (ActiveMoMa takes the three mousetrap kinds). Replies are cached per state
(<out>/replies), so a second run asks only what is missing; --limit asks a sample per kind first.

    PYTHONPATH=/workspace/ActiveMoMa python3 scripts/distillation/param_labels.py --out <dir> [--kinds ...] [--limit 10]
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import param_rows as rows_mod  # noqa: E402
from activemoma.utils.tool_calls import _parse, _split, tidy_tool_reply  # noqa: E402

D = Path("/data/activemoma")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FURNITURE = rows_mod.FURNITURE
LEAK = re.compile(r"\b(note|notes|simulator|simulation|simulated|private check|checked by|percent|executed runs?)\b|%", re.I)

NOTE_SHOES = """

[Private check, not part of the conversation. This state was checked by executing it in the simulator. The furniture last reported at [{x:.2f}, {y:.2f}] is not the hall tree: it is the long white wall unit along the corridor (or another look-alike), and a shoe put on it never counts toward the goal, even when place reports success. The hall tree stands at the end of the corridor, near x = -1.0, y = -0.2, with a low cabinet at its foot. So do not approach or place on the furniture at [{x:.2f}, {y:.2f}]. The skills remember only the last position found for a name, so to go to the hall tree first look for it again passing over that position, for example search(object_name="white cubby shelf", room="corridor", other_than=[[{x:.2f}, {y:.2f}]]); a position for the hall tree reported after that can be approached. If a shoe is in the gripper, keep it and carry it to the hall tree. Shoes already on the wall unit can stay there for now.
Write Progress and Thought as if you worked this out yourself from the task text, the reported positions and sizes, and the images: a position about 3.6 m along the corridor is the wall unit, the hall tree is at the far end. Do not mention this check, the simulator, or the word "note". Reply with one Progress, one Thought and one <tool_call>.]"""

NOTE_TRAPS = """

[Private check, not part of the conversation. This kind of placement was checked by executing it in the simulator. A release near the floor beside this sink mostly fails: the arm cannot get down there. A release at rim height over the basin (beyond above -0.3) lands in the basin or on the counter, which is not the floor. A release at rim height past the front edge of the counter works: place(target_name="sink", top=0.82, height=0.1, beyond=-0.35) dropped the trap onto the floor right beside the sink in 10 of 11 runs. So if a mousetrap is in the gripper and the sink is in reach, reply with that call (beyond between -0.3 and -0.4, sideways 0 unless an earlier report shows a trap lying just there). The arm reaches it from any stance that has the sink in view. place may then report that the trap "landed beside sink" with a position whose height is about 0.01: that means it is on the floor beside the sink, as the task wants.
Write Progress and Thought as if you worked this out yourself from the reports and the images: a release at rim height in front of the counter lets the trap drop to the floor beside the sink. Do not mention this check, the simulator, counts of runs or the word "note". Reply with one Progress, one Thought and one <tool_call>.]"""


def note_of(state: dict) -> str:
    if state["kind"] == "shoes_wrong_furniture":
        x, y, _ = state["detail"]["position"]
        return NOTE_SHOES.format(x=x, y=y)
    return NOTE_TRAPS


def request_of(sample: dict, note: str) -> list[dict]:
    """The student's messages with their images inlined in order, the note at the end of the last user turn."""
    images = iter(sample.get("images", []))
    out = []
    for m in sample["messages"][:-1]:
        text = rows_mod.text_of(m["content"])
        if "<image>" not in text:
            out.append({"role": m["role"], "content": text})
            continue
        parts = []
        for k, piece in enumerate(text.split("<image>")):
            if k:
                path = Path(next(images))
                mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"}})
            if piece:
                parts.append({"type": "text", "text": piece})
        out.append({"role": m["role"], "content": parts})
    last = out[-1]
    assert last["role"] == "user", last["role"]
    if isinstance(last["content"], str):
        last["content"] += note
    else:
        last["content"].append({"type": "text", "text": note})
    return out


def ask(url: str, messages: list[dict]) -> tuple[str | None, str | None, float]:
    body = {"model": "gpt-6-astra", "messages": messages, "max_tokens": 20480, "reasoning_effort": "medium"}
    t0, error = time.time(), None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with HTTP.open(request, timeout=900) as reply:
                return json.load(reply)["choices"][0]["message"]["content"], None, round(time.time() - t0, 1)
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}"
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)[:500]
        time.sleep(30 * (attempt + 1))
    return None, error, round(time.time() - t0, 1)


def near(p, q, radius: float = 1.0) -> bool:
    return ((float(p[0]) - float(q[0])) ** 2 + (float(p[1]) - float(q[1])) ** 2) ** 0.5 < radius


def judge(state: dict, sample: dict, reply: str | None) -> tuple[str | None, str]:
    """(the tidied target, "") for a reply that does what the note says, else (None, why not)."""
    text = reply or ""
    if text.count("Progress:") != 1 or text.count("Thought:") != 1:
        return None, "Progress/Thought blocks"
    if LEAK.search(text):
        return None, "mentions the check"
    calls = _split(text)
    if not calls:
        return None, "no tool call"
    try:
        name, args = _parse(calls[0][1])
    except (ValueError, KeyError, TypeError):
        return None, "malformed tool call"
    if not isinstance(name, str) or not isinstance(args, dict):
        return None, "malformed tool call"
    if name == "done":
        return None, "done()"
    if state["kind"] == "shoes_wrong_furniture":
        wrong = state["detail"]["position"]
        if name in ("approach", "place"):
            target = args.get("object_name") if name == "approach" else args.get("target_name")
            if target in FURNITURE:
                pos = rows_mod.last_position(sample, target)
                if pos is None or not rows_mod.is_rack(pos[0], pos[1]):
                    return None, f"{name} on furniture not known to be the hall tree"
        if name in ("find", "search") and args.get("object_name") in FURNITURE:
            other = args.get("other_than")
            points = [] if other is None else ([other] if other and not isinstance(other[0], (list, tuple)) else other)
            try:
                passed = any(near(p, wrong) for p in points)
            except (TypeError, ValueError, IndexError):
                passed = False
            if not passed:
                return None, f"{name} without passing over the wrong furniture"
    elif name == "place" and args.get("target_name") == "sink":
        try:
            top, beyond, height = float(args.get("top")), float(args.get("beyond", 0.0)), float(args.get("height", 0.1))
        except (TypeError, ValueError):
            return None, "place settings not numbers"
        if not (0.75 <= top <= 0.85 and -0.42 <= beyond <= -0.28 and 0.03 <= height <= 0.3):
            return None, f"place settings top {top} beyond {beyond} height {height}"
    return tidy_tool_reply(text), ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, default=D / "sft/mix_decision")
    ap.add_argument("--out", type=Path, default=D / "sft/param_labels")
    ap.add_argument("--url", default="http://127.0.0.1:8112/chat/completions")
    ap.add_argument("--kinds", nargs="*", default=["shoes_wrong_furniture", "traps_sink_low", "traps_sink_default_top", "traps_sink_basin"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cache = args.out / "replies"
    cache.mkdir(parents=True, exist_ok=True)
    states = [json.loads(x) for x in (args.out / "states.jsonl").read_text().splitlines()]
    states = [s for s in states if s["kind"] in args.kinds]
    samples = {}
    wanted = {s["rows"][0]: s["state"] for s in states}
    with (args.mix / "train.jsonl").open() as f:
        for i, line in enumerate(f):
            if i in wanted:
                samples[wanted[i]] = json.loads(line)
    if args.limit:
        random.seed(11)
        picked = []
        for kind in args.kinds:
            pool = [s for s in states if s["kind"] == kind]
            picked += random.sample(pool, min(args.limit, len(pool)))
        states = picked
    todo = [s for s in states if not (cache / f"{s['state']}.json").exists()]
    print(f"{len(states)} states, {len(todo)} to ask", flush=True)

    def one(s: dict) -> dict:
        reply, error, seconds = ask(args.url, request_of(samples[s["state"]], note_of(s)))
        row = {"state": s["state"], "kind": s["kind"], "reply": reply, "error": error, "seconds": seconds}
        if reply is not None:
            (cache / f"{s['state']}.json").write_text(json.dumps(row))
        return row

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(one, todo):
            done += 1
            if done % 25 == 0 or row["reply"] is None:
                print(f"{time.strftime('%H:%M:%S')} asked {done}/{len(todo)}, last {row['seconds']} s {row['error'] or ''}"[:300], flush=True)
    verdict, names = Counter(), Counter()
    shown = Counter()
    for s in states:
        path = cache / f"{s['state']}.json"
        if not path.exists():
            verdict[s["kind"], "no reply"] += 1
            continue
        row = json.loads(path.read_text())
        target, why = judge(s, samples[s["state"]], row["reply"])
        verdict[s["kind"], "used" if target else why] += 1
        if target:
            name, _ = _parse(_split(target)[0][1])
            names[s["kind"], name] += 1
        if args.limit and shown[s["kind"]] < args.limit:
            shown[s["kind"]] += 1
            old = rows_mod.text_of(samples[s["state"]]["messages"][-1]["content"])
            print(f"--- {s['kind']} {row['seconds']} s\n  OLD: {re.sub(chr(10), ' ', old)[:300]}\n  NEW [{why or 'used'}]: {re.sub(chr(10), ' ', row['reply'] or '')[:520]}")
    print("verdicts", {f"{k[0]}: {k[1]}": v for k, v in sorted(verdict.items())})
    print("calls", {f"{k[0]}: {k[1]}": v for k, v in sorted(names.items())})


if __name__ == "__main__":
    main()
