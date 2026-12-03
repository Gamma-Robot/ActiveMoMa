#!/usr/bin/env python3
"""Verified skill parameterization, step 1: the rows of the verified decision's mix whose parameters the executed runs
refute. On mousetraps, a place on the sink released near the floor (the arm mostly cannot get there) or from rim height
over the basin or counter (the trap lands there, not on the floor); a release from rim height past the counter's front
edge is what the runs support and is kept. On shoes, a place or approach on furniture other than the hall tree.
Read-only unless --out, which writes one line per distinct state with the rows it stands for.

    python3 scripts/distillation/param_rows.py [--mix <mix dir>] [--out <dir>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

D = Path("/data/activemoma")
FURNITURE = ("white cubby shelf", "white low cabinet")
# Hall tree: reports cluster at x about -1, y from -1 to 0 (149 training episodes); the long wall unit at x about -1, y 3 to 4; other furniture at x above 2.
REPORT = {n: re.compile(re.escape(n) + r"[^\[\n]{0,60}\bat \[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]") for n in FURNITURE}
CALL = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.S)


def is_rack(x: float, y: float) -> bool:
    return -2.3 <= x <= 0.3 and -1.7 <= y <= 1.5


def text_of(content) -> str:
    return content if isinstance(content, str) else " ".join(p.get("text", "") for p in content if isinstance(p, dict))


def label(sample: dict) -> dict | None:
    m = CALL.search(text_of(sample["messages"][-1]["content"]))
    if not m:
        return None
    try:
        call = json.loads(m.group(1))
    except ValueError:
        return None
    return call if isinstance(call, dict) and isinstance(call.get("arguments"), dict) else None


def task_of(sample: dict) -> str | None:
    head = " ".join(text_of(m["content"]) for m in sample["messages"][:2])
    if "hall tree" in head and "sneaker" in head:
        return "shoes"
    if "mousetrap" in head:
        return "mousetraps"
    return None


def last_position(sample: dict, name: str) -> tuple[float, float, float] | None:
    """The last position the tool outputs reported for this name (user turns only: an assistant's own words do not move the skill's memory)."""
    found = None
    for m in sample["messages"][:-1]:
        if m["role"] != "user":
            continue
        for hit in REPORT[name].finditer(text_of(m["content"])):
            found = tuple(float(v) for v in hit.groups())
    return found


def classify(sample: dict) -> tuple[str, dict] | None:
    """(kind, details) for a row the corrected labels replace, else None."""
    task = task_of(sample)
    call = label(sample)
    if task is None or call is None:
        return None
    args = call["arguments"]
    if task == "shoes" and call.get("name") in ("approach", "place"):
        name = args.get("object_name") if call["name"] == "approach" else args.get("target_name")
        if name not in FURNITURE:
            return None
        pos = last_position(sample, name)
        if pos is None:
            return "shoes_unknown", {"call": call["name"], "name": name}
        if is_rack(pos[0], pos[1]):
            return None
        return "shoes_wrong_furniture", {"call": call["name"], "name": name, "position": pos}
    if task == "mousetraps" and call.get("name") == "place" and args.get("target_name") == "sink":
        top = args.get("top")
        try:
            top = None if top is None else float(top)
        except (TypeError, ValueError):
            top = None
        if top is None:
            return "traps_sink_default_top", {"args": args}
        if top <= 0.05:
            return "traps_sink_low", {"args": args}
        # From rim height: past the counter's front edge the trap lands on the floor; over the basin or counter (beyond above about -0.28) it does not (frames).
        try:
            beyond = float(args.get("beyond", 0.0))
        except (TypeError, ValueError):
            beyond = 0.0
        return ("traps_sink_high", {"args": args}) if beyond <= -0.28 else ("traps_sink_basin", {"args": args})
    return None


def state_key(sample: dict) -> str:
    body = {"messages": sample["messages"][:-1], "images": [Path(p).name for p in sample.get("images", [])]}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, default=D / "sft/mix_decision")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    metas = [json.loads(x) for x in (args.mix / "meta.jsonl").read_text().splitlines()]
    kinds, parts, calls, states = Counter(), defaultdict(Counter), Counter(), defaultdict(lambda: {"rows": []})
    tasks = Counter()
    lines = (args.mix / "train.jsonl").open()
    for i, (line, meta) in enumerate(zip(lines, metas)):
        sample = json.loads(line)
        tasks[task_of(sample)] += 1
        got = classify(sample)
        if got is None:
            continue
        kind, detail = got
        kinds[kind] += 1
        part = Path(meta["part"]).name
        if part == "V":
            part = Path(meta["part"]).parent.name + "/V"
        parts[part][kind] += 1
        calls[kind, detail.get("call", "place")] += 1
        s = states[state_key(sample)]
        s["rows"].append(i)
        s.update(kind=kind, detail=detail)
    print("rows per task", dict(tasks))
    print("rows per kind", dict(kinds))
    print("by call", {f"{k[0]}/{k[1]}": v for k, v in calls.items()})
    print("distinct states", Counter(s["kind"] for s in states.values()))
    for part, c in sorted(parts.items()):
        print(f"  {part:42s} {dict(c)}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "states.jsonl").open("w") as out:
            for key, s in states.items():
                out.write(json.dumps({"state": key, **s}) + "\n")
        print("wrote", args.out / "states.jsonl")


if __name__ == "__main__":
    main()
