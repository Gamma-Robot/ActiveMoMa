"""Plan of the collection of failure states: a student drives training episodes; at each of its failure states the
teacher proposes retries and a replan, and the retries are executed from the saved state (recover_probes.py). Writes
plan_<name>.json beside this file, for controller_recover.py.

Instances, --per-task per task (by default shoes, Easter eggs and mousetraps): training instances, the least used
first (--source train), or instances that no draw took (--source fresh); their configs are written here
(tasks.config_text). Never a development, public test or unseen instance; Easter eggs door-free.

    python3 scripts/distillation/plan_recover.py --name <name> --model <student> \\
        --policy-url http://127.0.0.1:<port>/v1/chat/completions --dry-run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = HERE.parent
sys.path.insert(0, str(TMP / "evaluation"))
from tasks import DEV, TASKS, all_ids, config_text, door_free_eggs, tests, training  # noqa: E402

DATA = Path("/data/activemoma")
TAG = "recover"
HARD_TASKS = ("shoes", "eggs", "mousetraps")
# plans of earlier collections (relative to the repository), whose instances this one uses last
EARLIER: list[str] = []


def usage() -> tuple[Counter, set[tuple[str, int]]]:
    """(task, instance) -> student-policy plans that ran it; and the ones any plan ran"""
    student, any_plan = Counter(), set()
    paths = [TMP / p for p in EARLIER] + sorted(HERE.glob("plan_*.json"))
    for path in paths:
        if not path.exists():  # a listed plan that was never written
            continue
        plan = json.loads(path.read_text())
        for job in plan["jobs"]:
            key = (job["task"], int(job["instance"]))
            any_plan.add(key)
            if plan.get("model") != "base":
                student[key] += 1
    return student, any_plan


def excluded() -> dict[str, set[int]]:
    """the public test and unseen instances, per task (DEV leaves out the development ranges)"""
    return {task: set(ids) for task, ids in tests().items()}


def choose(task: str, n: int, source: str, seed: int) -> list[int]:
    student, any_plan = usage()
    rng = random.Random(f"{seed}|{task}")
    train = training()[task]
    test = excluded()
    if source == "train":
        pool = sorted(i for i in train if i not in test.get(task, set()))
        if task == "eggs":
            pool = sorted(set(pool) & door_free_eggs())
        rng.shuffle(pool)

        def tier(i: int) -> tuple[int, int]:
            return 0 if (task, i) not in any_plan else 1 if not student[(task, i)] else 2, student[(task, i)]

        if len(pool) < n:
            raise SystemExit(f"{task}: only {len(pool)} training instances for {n}")
        return sorted(pool, key=tier)[:n]  # sorted() is stable: the shuffled order breaks ties
    pool = [i for i in all_ids(TASKS[task][1]) if i not in DEV and i not in test.get(task, set()) and i not in train
            and (task, i) not in any_plan]
    if task == "eggs":
        doorfree = door_free_eggs()
        pool = [i for i in pool if i in doorfree]
    if len(pool) < n:
        raise SystemExit(f"{task}: only {len(pool)} fresh instances for {n}")
    return sorted(rng.sample(sorted(pool), n))


def config(task: str, i: int) -> Path:
    path = HERE / "configs" / f"recover_{task}_{i:03d}.yaml"
    text = config_text(TASKS[task][0], i)
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True, help="the student that drives the episodes, e.g. sft")
    parser.add_argument("--policy-url", required=True,
                        help="a server of --model; with --samples it must sample (round2's serve_student_r2.sh)")
    parser.add_argument("--sample-url", help="default: --policy-url (must sample: hf_server_sample.py)")
    parser.add_argument("--tasks", nargs="+", default=list(HARD_TASKS))
    parser.add_argument("--per-task", type=int, default=30)
    parser.add_argument("--source", choices=["train", "fresh"], default="train")
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--host", choices=["train-server", "train-server-2"], default="train-server",
                        help="the machine whose controller runs the plan (its teacher URL must answer there)")
    parser.add_argument("--teacher-url", default="http://127.0.0.1:8111/chat/completions",
                        help="an OpenAI-compatible chat-completions endpoint for the teacher; a relay that serves the same API is expected at http://127.0.0.1:8112/chat/completions")
    parser.add_argument("--teacher-model", default="gpt-6-astra")
    parser.add_argument("--teacher-effort", default="medium")
    parser.add_argument("--max-points", type=int, default=8)
    parser.add_argument("--gap", type=int, default=2)
    parser.add_argument("--max-grid", type=int, default=8)
    parser.add_argument("--max-runs", type=int, default=10, help="executions per recovery point")
    parser.add_argument("--samples", type=int, default=4,
                        help="the student's samples per recovery point (round 2's sampling server; 0: none)")
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument("--keep-going", action="store_true", help="run each episode to its end after the last probe")
    parser.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    parser.add_argument("--graspnet-url", default="http://127.0.0.1:8129")
    parser.add_argument("--dry-run", action="store_true", help="print the choice, write nothing")
    args = parser.parse_args()
    out = HERE / f"plan_{args.name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a plan is written once")
    unknown = sorted(set(args.tasks) - set(TASKS))
    assert not unknown, f"no such task: {unknown}"
    test = excluded()
    per_task, chosen = [], {}
    for task in args.tasks:
        ids = choose(task, args.per_task, args.source, args.seed)
        bad = [i for i in ids if i in test.get(task, set()) or i in DEV]  # as the earlier probe plans checked
        assert not bad, f"{task}: development or test instances {bad}"
        if args.source == "train":
            outside = sorted(set(ids) - training()[task])
            assert not outside, f"{task}: not training instances {outside}"
        if task == "eggs":
            outside = sorted(set(ids) - door_free_eggs())
            assert not outside, f"eggs instances with the basket behind a door: {outside}"
        chosen[task] = ids
        jobs = []
        for i in ids:  # a dry run writes no config
            cfg = Path(f"<config of {task} {i}>") if args.dry_run else config(task, i)
            root = DATA / f"outputs/vlna_edge/{TAG}/{args.name}/{task}/instance_{i:03d}"
            jobs.append({
                "id": f"{args.name}_{task}_{i:03d}", "group": "collect", "task": task, "instance": i,
                "root": str(root), "log": str(DATA / f"logs/{TAG}/{args.name}_{task}_{i:03d}.log"),
                "args": ["--mode", "collect", "--task", task, "--teacher-url", args.teacher_url,
                         "--teacher-model", args.teacher_model, "--teacher-effort", args.teacher_effort,
                         "--max-teacher-fixes", "3", "--gap", str(args.gap), "--max-grid", str(args.max_grid),
                         "--max-runs", str(args.max_runs),
                         "--samples", str(args.samples), "--sample-temperature", str(args.sample_temperature),
                         *(["--sample-url", args.sample_url] if args.sample_url else []),
                         *(["--keep-going"] if args.keep_going else []),
                         "--runtime", str(TMP.parent), "--probe-out", str(root / "probes"),
                         "--max-points", str(args.max_points), "--seed", str(args.seed),
                         "--sam3-url", args.sam3_url, "--graspnet-url", args.graspnet_url, "--",
                         "--config-path", str(cfg), "--model", args.model, "--server-url", args.policy_url,
                         "--temperature", "0", "--max-tokens", "2048", "--record-video", "False",
                         "--output-dir", str(root / "episode")]})
        per_task.append(jobs)
    student, any_plan = usage()

    def earlier(task: str, i: int) -> str:  # the earlier probe plans that ran the instance
        return "-" if (task, i) not in any_plan else f"student{student[(task, i)]}" if student[(task, i)] else "base"

    for task, ids in chosen.items():
        print(task, " ".join(f"{i}:{earlier(task, i)}" for i in ids))
    if args.dry_run:
        return
    width = max(len(g) for g in per_task)
    jobs = [g[k] for k in range(width) for g in per_task if k < len(g)]
    plan = {"tag": TAG, "name": args.name, "model": args.model, "mode": "collect", "order": "alternate",
            "source": args.source, "host": args.host, "prepared_utc": datetime.now(timezone.utc).isoformat(),
            "jobs": jobs}
    out.write_text(json.dumps(plan, indent=1) + "\n")
    print(len(jobs), "jobs ->", out)


if __name__ == "__main__":
    main()
