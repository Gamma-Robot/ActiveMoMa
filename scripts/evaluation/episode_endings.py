#!/usr/bin/env python3
"""How episodes end, per model run and task: the task completed (the runtime ends an episode as soon
as the task is complete), done() before completion, or the episode stopped otherwise (its call or simulation-step
budget, a time limit). done() can only come before completion here, so its precision is 0 for every model; the main
table reports the premature done() rate instead, and splits it by the final reply's wording into a claimed success
and giving up (a keyword heuristic: GIVE_UP; check a sample by hand before quoting the split).

The episode ended with done() when the first tool call of its last reply was done (the harness runs only the first).

    python3 scripts/evaluation/episode_endings.py .../formal/teacher_eval .../formal/student_base_eval
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

TRIAL_DIR = re.compile(r"trial_(\d+)_sandboxrc_(-?\d+)_reward_([\d.]+)_taskcompleted_(\d)$")
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def latest_trials(root: Path) -> list[Path]:
    """One directory per trial, the newest it left (as export_sft_dataset.latest_trials)."""
    newest = {}
    for d in root.rglob("trial_*"):
        m = TRIAL_DIR.match(d.name)
        if m and d.is_dir() and (d / "model_calls.json").exists():
            key = (d.parent, int(m.group(1)))
            if key not in newest or (d / "model_calls.json").stat().st_mtime > \
                    (newest[key] / "model_calls.json").stat().st_mtime:
                newest[key] = d
    return [newest[k] for k in sorted(newest)]


GIVE_UP = re.compile(r"\b(cannot|can't|can not|unable|incomplete|not (?:be )?(?:fully )?complete|could not|"
                     r"couldn't|not possible|impossible|stuck|give up|not fully)\b", re.I)


def ending(trial: Path) -> tuple[str, float]:
    m = TRIAL_DIR.match(trial.name)
    score = float(m.group(3))
    if m.group(4) == "1":
        return "completed", score
    paths = sorted((trial / "model_calls").glob("call_*.json"))
    reply = json.loads(paths[-1].read_text()).get("content") or "" if paths else ""
    first = TOOL_CALL.search(reply)
    try:
        name = json.loads(first.group(1)).get("name") if first else None
    except ValueError:
        name = None
    if name != "done":
        return "stopped otherwise", score
    text = reply.split("<tool_call>", 1)[0]
    return ("done: gave up" if GIVE_UP.search(text) else "done: claimed success"), score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", type=Path, nargs="+", help="a run's directory holding <task>/... episodes")
    args = parser.parse_args()
    for root in args.roots:
        rows = defaultdict(Counter)
        scores = defaultdict(list)
        for trial in latest_trials(root):
            task = trial.relative_to(root).parts[0]
            kind, score = ending(trial)
            rows[task][kind] += 1
            if kind.startswith("done"):
                scores[kind].append(score)
        total = Counter()
        for c in rows.values():
            total.update(c)
        n = sum(total.values())
        premature = total["done: claimed success"] + total["done: gave up"]
        print(f"== {root}: {n} episodes; premature done() {premature} ({premature / n:.0%}): claimed success "
              f"{total['done: claimed success']}, gave up {total['done: gave up']}; completed {total['completed']}; "
              f"stopped otherwise {total['stopped otherwise']}")
        for kind, s in sorted(scores.items()):
            print(f"   mean score at {kind}: {sum(s) / len(s):.2f} (n {len(s)})")
        for task in sorted(rows):
            print(f"   {task}: {dict(rows[task])}")


if __name__ == "__main__":
    main()
