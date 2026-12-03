#!/usr/bin/env python3
"""Verified skill parameterization, step 3: the verified decision's mix row by row, where every row of a state that
param_labels.py asked takes the teacher's new reply as its last message; every other line is copied byte for byte, so
the order and the training shuffle stay the same. A reply the checks refuse falls back to a fixed one (--fallback), so
that no refuted label stays. The result is read back and checked.

    PYTHONPATH=/workspace/ActiveMoMa python3 scripts/distillation/build_mix_param.py --labels <param_labels.py out> --out <mix dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import param_labels as labels  # noqa: E402
import param_rows as rows_mod  # noqa: E402
from activemoma.utils.tool_calls import _parse, _split  # noqa: E402

D = Path("/data/activemoma")
KINDS = ("shoes_wrong_furniture", "traps_sink_low", "traps_sink_default_top", "traps_sink_basin")


def fallback(state: dict, sample: dict) -> str:
    """Refused replies: for shoes a search passing over the wrong furniture; for traps the same reply with the settings the runs support."""
    old = rows_mod.text_of(sample["messages"][-1]["content"])
    if state["kind"] == "shoes_wrong_furniture":
        x, y, _ = state["detail"]["position"]
        return ("Progress: The furniture reported along the corridor is the long wall unit, not the hall tree.\n"
                f"Thought: The hall tree is at the far end of the corridor, so I'll search for it and pass over the unit at [{x:.2f}, {y:.2f}].\n"
                + '<tool_call>' + json.dumps({"name": "search", "arguments": {"object_name": "white cubby shelf", "room": "corridor", "other_than": [[x, y]]}}) + '</tool_call>')
    head = old[:old.index("<tool_call>")].rstrip() if "<tool_call>" in old else ""
    return head + '\n<tool_call>' + json.dumps({"name": "place", "arguments": {"target_name": "sink", "top": 0.82, "height": 0.1, "beyond": -0.35, "sideways": 0.0}}) + '</tool_call>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, default=D / "sft/mix_decision")
    ap.add_argument("--labels", type=Path, default=D / "sft/param_labels")
    ap.add_argument("--out", type=Path, default=D / "sft/mix_param")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    states = [json.loads(x) for x in (args.labels / "states.jsonl").read_text().splitlines()]
    states = [s for s in states if s["kind"] in KINDS]
    source_lines = (args.mix / "train.jsonl").read_text().splitlines()
    metas = (args.mix / "meta.jsonl").read_text().splitlines()
    assert len(source_lines) == len(metas)
    new_target, verdict, names, falls = {}, Counter(), Counter(), []
    for s in states:
        sample = json.loads(source_lines[s["rows"][0]])
        path = args.labels / "replies" / f"{s['state']}.json"
        if not path.exists():
            raise SystemExit(f"no reply for state {s['state']} ({s['kind']}): run param_labels.py again")
        reply = json.loads(path.read_text())["reply"]
        target, why = labels.judge(s, sample, reply)
        source = "teacher"
        if target is None:
            target, source = labels.tidy_tool_reply(fallback(s, sample)), "fallback"
            falls.append({"state": s["state"], "kind": s["kind"], "why": why, "reply": reply, "target": target})
        verdict[s["kind"], source if source == "teacher" else f"fallback: {re.sub(r'[-0-9.]+', '#', why)[:60]}"] += 1
        name, _ = _parse(_split(target)[0][1])
        names[s["kind"], name] += 1
        for row in s["rows"]:
            new_target[row] = (target, s["kind"], source)
    args.out.mkdir(parents=True)
    changed = Counter()
    with (args.out / "train.jsonl").open("w") as train, (args.out / "meta.jsonl").open("w") as meta:
        for i, (line, m) in enumerate(zip(source_lines, metas)):
            if i not in new_target:
                train.write(line + "\n")
                meta.write(m + "\n")
                continue
            target, kind, source = new_target[i]
            sample = json.loads(line)
            old = sample["messages"][-1]
            assert old["role"] == "assistant"
            sample["messages"][-1] = {**old, "content": target}
            row = json.loads(m)
            row["v2c"] = {"kind": kind, "source": source}
            train.write(json.dumps(sample) + "\n")
            meta.write(json.dumps(row) + "\n")
            changed[kind] += 1
    with (args.out / "fallbacks.jsonl").open("w") as f:
        for x in falls:
            f.write(json.dumps(x) + "\n")
    # read it back
    a, b = source_lines, (args.out / "train.jsonl").read_text().splitlines()
    assert len(a) == len(b), (len(a), len(b))
    diff = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        diff += 1
        assert i in new_target, f"row {i} differs but was not asked"
        p, q = json.loads(x), json.loads(y)
        assert p["images"] == q["images"] and p["messages"][:-1] == q["messages"][:-1], f"row {i}: more than the label differs"
        for img in q["images"]:
            assert Path(img).exists(), img
    digest = hashlib.sha256((args.out / "train.jsonl").read_bytes()).hexdigest()
    parts = json.loads((args.mix / "parts.json").read_text())
    report = {"source_mix": str(args.mix), "samples": len(b), "rows_changed": dict(changed), "rows_different": diff, "states": len(states),
              "verdicts": {f"{k[0]}: {k[1]}": v for k, v in sorted(verdict.items())}, "calls": {f"{k[0]}: {k[1]}": v for k, v in sorted(names.items())}, "train_sha256": digest}
    (args.out / "parts.json").write_text(json.dumps({**parts, "train_sha256": digest, "v2c": report}, indent=1))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
