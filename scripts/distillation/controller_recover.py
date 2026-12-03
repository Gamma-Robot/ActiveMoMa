"""The queue of a collection (plan_<name>.json from plan_recover.py or plan_giveup.py): one process per episode,
run_recover.sh or the plan's entry. Starts are --stagger seconds apart, at most `slots` simulators per GPU (--slots-file,
read again every round; USER_CAPS holds limits per machine), and none while the teacher does not answer (teacher_health.py). An episode is done when its log has the runner's "Trial N
took" line; one whose restore differed from the saved state (void.json) or whose teacher failed repeatedly
(teacher_failed.json) is left for inspection, never rerun. A restarted queue adopts the jobs it left running.

    python3 scripts/distillation/controller_recover.py --plan <name> --slots-file <slots.json>     # in tmux: start_recover.sh
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/workspace/ActiveMoMa")
sys.path.insert(0, str(HERE.parent / "distillation"))
import teacher_health  # noqa: E402

USER_CAPS = {"train-server": {0: 3, 4: 0, 5: 2, 6: 0, 7: 0}, "train-server-2": {}}  # the user's limits per GPU


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False


def cgroup_usage_s() -> float:
    """CPU seconds the container has used (cgroup v2 cpu.stat)."""
    for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
        if line.startswith("usage_usec "):
            return int(line.split()[1]) / 1e6
    raise RuntimeError("no usage_usec in cpu.stat")


def option(job: dict, flag: str) -> str:
    return job["args"][job["args"].index(flag) + 1]


def read_slots(path: Path, host: str) -> dict[int, int]:
    slots = {int(g): int(n) for g, n in json.loads(path.read_text()).items()}
    caps = USER_CAPS[host]
    over = {g: n for g, n in slots.items() if not 0 <= g <= 7 or n > caps.get(g, n)}
    if over:
        raise ValueError(f"over the user's caps on {host} {caps}: {over}")
    return slots


def status_of(job: dict) -> str:
    """void, failed_teacher, done or failed, from the episode's probe directory and log."""
    log = Path(job["log"]).read_text(errors="replace") if Path(job["log"]).exists() else ""
    probes = Path(option(job, "--probe-out"))
    if (probes / "void.json").exists():
        return "void"
    if (probes / "teacher_failed.json").exists():
        return "failed_teacher"
    return "done" if re.search(r"^Trial \d+ took", log, re.M) else "failed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, help="plan name: plan_<name>.json")
    parser.add_argument("--slots-file", type=Path, required=True, help="JSON {gpu: max simulators}, read every round")
    parser.add_argument("--stagger", type=float, default=180)
    parser.add_argument("--max-cores", type=float, default=100, help="the container's own busy cores (quota 128)")
    args = parser.parse_args()
    plan = json.loads((HERE / f"plan_{args.plan}.json").read_text())
    host = plan.get("host", "train-server")
    here = Path("/root/.activemoma_host").read_text().strip() if Path("/root/.activemoma_host").exists() else None
    if here is not None and here != host:
        raise SystemExit(f"the plan is for {host}, this machine is {here}")
    slots = read_slots(args.slots_file, host)
    last_usage = (time.monotonic(), cgroup_usage_s())
    cores = float("inf")
    # a plan without a teacher (the replan-target collection: "teacher": false) has nothing to wait for
    teacher = None if plan.get("teacher") is False else (option(plan["jobs"][0], "--teacher-url"), option(plan["jobs"][0], "--teacher-model"))
    entry = plan.get("entry", "run_recover.sh")
    healthy, checked, said_unhealthy = teacher is None, 0.0, 0.0
    state_path = HERE / f"queue_state_{args.plan}.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for j in plan["jobs"]:
        state.setdefault(j["id"], {"status": "pending"})

    def save() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_path)

    running = {jid for jid, row in state.items() if row["status"] == "running" and alive(row.get("pid", -1))}
    for jid, row in state.items():  # running without a live process: ended while no controller watched
        if row["status"] == "running" and jid not in running:
            row["status"] = "check"
    last_start = time.time() if running else 0.0
    save()
    jobs = {j["id"]: j for j in plan["jobs"]}
    procs = {}  # the processes this controller started, polled so that finished ones are reaped
    while True:
        for proc in procs.values():
            proc.poll()
        for jid in [j for j in running if not alive(state[j]["pid"])] + \
                   [j for j, row in state.items() if row["status"] == "check"]:
            status = status_of(jobs[jid])
            state[jid].update(status=status, ended=now())
            running.discard(jid)
            print(now(), jid, status, flush=True)
            save()
        pending = [j for j in plan["jobs"] if state[j["id"]]["status"] == "pending"]
        if not pending and not running:
            print(now(), "queue done", flush=True)
            return
        try:
            slots = read_slots(args.slots_file, host)
        except (ValueError, OSError) as exc:  # a half-written or refused file: keep the last slots
            print(now(), "slots file not used:", exc, flush=True)
        t, used = time.monotonic(), cgroup_usage_s()
        if t - last_usage[0] >= 10:  # busy cores over the last round (no start before the first measurement)
            cores = (used - last_usage[1]) / (t - last_usage[0])
            last_usage = (t, used)
        free = [gpu for gpu, cap in slots.items() if sum(1 for jid in running if state[jid].get("gpu") == gpu) < cap]
        if pending and free and time.time() - last_start >= args.stagger and cores < args.max_cores:
            if teacher is not None and time.time() - checked >= 300:  # asked only when an episode could start
                healthy, why, _ = teacher_health.check(*teacher)
                checked = time.time()
                if not healthy and time.time() - said_unhealthy >= 600:
                    print(now(), "the teacher does not answer, no start:", why, flush=True)
                    said_unhealthy = time.time()
            for gpu in free if healthy else ():
                job = pending[0]
                argv = [str(HERE / entry), str(gpu), job["log"], *job["args"]]
                proc = subprocess.Popen(argv, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)
                procs[job["id"]] = proc
                state[job["id"]].update(status="running", gpu=gpu, pid=proc.pid, started=now())
                running.add(job["id"])
                last_start = time.time()
                print(now(), "start", job["id"], "gpu", gpu, "busy cores", round(cores, 1), flush=True)
                save()
                break
        time.sleep(20)


if __name__ == "__main__":
    main()
