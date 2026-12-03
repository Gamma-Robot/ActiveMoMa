"""Verified replan target, step 1: plans of the Easter-egg collection for controller_recover.py (entry run_giveup.sh,
no teacher): training instances, the least used first; never a development, public test or unseen instance, nor a
scene of the decision test; door-free.

    python3 scripts/distillation/plan_giveup.py --name <name> --host <machine> --graspnet-url <url> --episodes 24 [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import plan_recover as pr
from target_common import test_scenes


def plan_instances(name: str) -> set[int]:
    """The instances of plan_<name>.json."""
    return {int(j["instance"]) for j in json.loads((pr.HERE / f"plan_{name}.json").read_text())["jobs"]}


def pick(n: int, seed: int, exclude_plans: tuple[str, ...] = ()) -> list[int]:
    """Easter-egg training instances (plan_recover.choose), minus the scenes of the decision test, instance 0 and the
    instances of the plans in exclude_plans."""
    bad = {i for t, i in test_scenes() if t == "eggs"} | {0}
    for name in exclude_plans:
        bad |= plan_instances(name)
    k = n
    while True:
        try:
            ids = [i for i in pr.choose("eggs", k, "train", seed) if i not in bad]
        except SystemExit as exc:  # k is past the pool: take the whole pool (plan_recover.choose says how large it is)
            size = int(re.search(r"only (\d+) training instances", str(exc)).group(1))
            ids = [i for i in pr.choose("eggs", size, "train", seed) if i not in bad]
            if len(ids) < n:
                raise SystemExit(f"eggs: only {len(ids)} training instances left for {n}") from exc
        if len(ids) >= n:
            return ids[:n]
        k += n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--host", choices=["train-server", "train-server-2"], required=True)
    ap.add_argument("--model", required=True, help="the student that drives the episodes")
    ap.add_argument("--policy-url", default="http://127.0.0.1:8210/v1/chat/completions")
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-runs", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--max-points", type=int, default=6)
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--graspnet-url", required=True)
    ap.add_argument("--exclude-plan", action="append", default=[], help="leave out the instances of plan_<name>.json (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = pr.HERE / f"plan_{args.name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a plan is written once")
    ids, source = pick(args.episodes, args.seed, tuple(args.exclude_plan)), "train"
    jobs = []
    for i in ids:
        cfg = pr.config("eggs", i, source)
        root = pr.DATA / f"outputs/vlna_edge/{pr.TAG}/{args.name}/eggs/instance_{i:03d}"
        jobs.append({"id": f"{args.name}_eggs_{i:03d}", "group": "giveup", "task": "eggs", "instance": i, "root": str(root),
                     "log": str(pr.DATA / f"logs/{pr.TAG}/{args.name}_eggs_{i:03d}.log"),
                     "args": ["--mode", "collect", "--task", "eggs", "--samples", str(args.samples), "--sample-temperature", "1.0",
                              "--max-runs", str(args.max_runs), "--horizon", str(args.horizon), "--runtime", str(pr.TMP.parent),
                              "--probe-out", str(root / "probes"), "--max-points", str(args.max_points), "--seed", str(args.seed),
                              "--sam3-url", args.sam3_url, "--graspnet-url", args.graspnet_url, "--", "--config-path", str(cfg), "--model", args.model,
                              "--server-url", args.policy_url, "--temperature", "0", "--max-tokens", "2048", "--record-video", "False",
                              "--output-dir", str(root / "episode")]})
    print("eggs", len(ids), ids)
    if args.dry_run:
        return
    plan = {"tag": pr.TAG, "name": args.name, "model": args.model, "mode": "giveup", "entry": "run_giveup.sh", "teacher": False, "order": "alternate",
            "host": args.host, "prepared_utc": datetime.now(timezone.utc).isoformat(), "excluded_plans": args.exclude_plan, "jobs": jobs}
    out.write_text(json.dumps(plan, indent=1) + "\n")
    print(len(jobs), "jobs ->", out)


if __name__ == "__main__":
    main()
