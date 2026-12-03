"""Helpers of the replan-target labels and plans (giveup_labels.py, plan_giveup.py, build_mix_target.py): which
collection record of a point is its last attempt, the newest trial of a run, the kind of a replan and what it gained,
and the scenes of the decision test, which training leaves out. Copied unchanged from the collection scripts.
"""
import json
from pathlib import Path

from probe_answer import infrastructure_error

DECISION_TEST = Path("/data/activemoma/decision_test/groups.jsonl")
SCALE = 9 / 2


def last_attempt(records: list[dict]) -> int:
    """build_recover_data.last_attempt: the line where the episode's last attempt starts (a run again after a timeout appends with no marker)."""
    start = 0
    for k in range(1, len(records)):
        for key in ("decision_call_index", "block"):
            before, now = records[k - 1].get(key), records[k].get(key)
            if isinstance(before, int) and isinstance(now, int) and now <= before:
                start = k
    return start


def newest_trial(episode: Path) -> Path | None:
    trials = [p for p in episode.rglob("trial_*") if (p / "model_calls").is_dir()]
    return max(trials, key=lambda p: (sum(1 for _ in (p / "model_calls").glob("call_*.json")), p.stat().st_mtime)) if trials else None


def reward_of(run: dict) -> float | None:
    """The rule above; None when the branch failed on the infrastructure anywhere (probe_answer.infrastructure_error: also a GraspNet or SAM3
    failure inside a skill, which returns rc 1)."""
    br = run.get("branch") or {}
    if br.get("infrastructure") or br.get("final_score") is None or run.get("score_before") is None:
        return None
    if any(step.get("code") and infrastructure_error(step) for step in br.get("steps", [])):
        return None
    return round(max(-1.0, min(1.0, (float(br["final_score"]) - float(run["score_before"])) * SCALE)), 6)


def giveup_kind(call: dict | None, subject: str) -> str:
    """What a reply does at an unreachable tree, for the stats: retry (approach the tree again), another_tree, lawn, basket, release, place_tree, other, no_call."""
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return "no_call"
    name, args = call["name"], call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    target = str(args.get("object_name") or args.get("target_name") or "").lower()
    if name == "release":
        return "release"
    if name == "place":
        return "place_lawn" if "lawn" in target else "place_tree" if "tree" in target else "place_other"
    if name == "approach" and target == str(subject).lower():
        return "retry"
    if "lawn" in target:
        return "lawn"
    if "tree" in target:
        return "another_tree" if args.get("other_than") is not None else "tree_search"
    if "basket" in target:
        return "basket"
    return "other"


def test_scenes() -> set[tuple[str, int]]:
    """The decision test's scenes (task, instance): its groups' own"""
    rows = [json.loads(line) for line in DECISION_TEST.read_text().splitlines() if line.strip()]
    return {(g["task"], int(g["instance"])) for g in rows}
