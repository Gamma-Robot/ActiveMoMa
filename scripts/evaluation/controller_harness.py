"""Queue of one evaluation run (runs/<name>/manifest.json, written by prepare_unseen.py): a policy on the run's
instances through the launcher (activemoma/envs/launch.py) with the run's configs, one process per instance.

Before every start a student's adapter is checked against the manifest's hashes; a student's server must be up and serve the manifest's adapter under the run's
model name, GPT-6's endpoint must answer; the student's model name counts as a vision model. From the repository root
(REPO), in tmux:
    python3 scripts/evaluation/controller_harness.py <run name>
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = None  # runs/<name>, set in __main__
REPO = Path("/workspace/ActiveMoMa")
DATA = Path("/data/activemoma")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def identity(pid):
    try:
        tail = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if tail[0] in {"Z", "X"}:
            return None
        return tail[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def completed(log):
    path = Path(log)
    return ({int(x) for x in re.findall(r"Trial\s+(\d+)\s+took", path.read_text(errors="replace"))}
            if path.exists() else set())


def verify_hashes(root, hashes):
    bad = [name for name, digest in hashes.items()
           if not (root / name).is_file() or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
    if bad:
        raise RuntimeError(f"Frozen source mismatch: {bad[:5]}")


def server_ready(plan):
    """GPT-6: the 8111 gateway answers. A student: its server is up and serves the manifest's adapter (or, without
    one, some model) under the run's model name."""
    try:
        if plan["policy"] == "gpt6":
            with HTTP.open("http://127.0.0.1:8111/health", timeout=5) as reply:
                return json.load(reply).get("status") == "ok"
        port = plan["port"]
        with HTTP.open(f"http://127.0.0.1:{port}/health", timeout=5) as reply:
            if json.load(reply).get("ready") is not True:
                return False
        with HTTP.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as reply:
            roots = {m["id"]: m.get("root") for m in json.load(reply)["data"]}
        return plan["model"] in roots and (plan["adapter"] is None or roots[plan["model"]] == plan["adapter"])
    except Exception:
        return False


def verify_all(plan):
    if plan["adapter"] is not None:
        verify_hashes(Path(plan["adapter"]), plan["adapter_sha256"])


def env_for(gpu, model):
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(
        OMNIGIBSON_GPU_ID=str(gpu),
        B1K_PYTHON=str(REPO / "activemoma/third_party/b1k/.venv/bin/python"),
        OMNIGIBSON_DATA_PATH=str(DATA / "b1k_datasets"),
        ACTIVEMOMA_LLM_TIMEOUT_S="600",
        ACTIVEMOMA_EXTRA_VLM_MODELS=model,
        no_proxy="*", NO_PROXY="*", http_proxy="", https_proxy="", HTTP_PROXY="", HTTPS_PROXY="", ALL_PROXY="",
        all_proxy="",
    )
    return env


def one_job(job_id, gpu):
    plan = read(RUN / "manifest.json")
    job = next(x for x in plan["jobs"] if x["id"] == job_id)
    log = Path(job["log"])
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("x") as stream:
            proc = subprocess.Popen(job["argv"], cwd=REPO, env=env_for(gpu, plan["model"]), stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT)
            rc = proc.wait()
        actual = completed(log)
        result = {"returncode": rc, "finalized": sorted(actual), "ended_utc": now(),
                  "valid": rc == 0 and actual == set(job["instances"])}
    except Exception as exc:
        result = {"valid": False, "error": repr(exc), "ended_utc": now()}
    atomic(RUN / "results" / (job_id + ".json"), result)


class Queue:
    def __init__(self):
        self.plan = read(RUN / "manifest.json")
        if self.plan.get("status") != "final":
            raise RuntimeError("The plan is not final")
        verify_all(self.plan)
        self.state_path = RUN / "queue_state.json"
        self.state = read(self.state_path) if self.state_path.exists() else {
            "created_utc": now(), "last_start": 0, "jobs": {j["id"]: {"status": "pending"} for j in self.plan["jobs"]}}
        self.handles = {}
        self.last_message = None
        (RUN / "results").mkdir(exist_ok=True)

    def save(self):
        self.state["updated_utc"] = now()
        atomic(self.state_path, self.state)

    def event(self, name, **data):
        row = dict(utc=now(), event=name, **data)
        with (RUN / "events.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def wait_message(self, message):
        if message != self.last_message:
            self.event("waiting", reason=message)
            self.last_message = message
        self.state["waiting_reason"] = message
        self.save()

    def reap(self):
        for job in self.plan["jobs"]:
            row = self.state["jobs"][job["id"]]
            if row["status"] not in ("running", "launching"):
                continue
            result_path = RUN / "results" / (job["id"] + ".json")
            if result_path.exists():
                result = read(result_path)
                row.update(status="completed" if result["valid"] else "stuck", result=result)
                if job["id"] in self.handles:
                    self.handles.pop(job["id"]).wait()
                self.event("job_finished", job=job["id"], status=row["status"])
            elif row["status"] == "launching" or identity(row["pid"]) != row["start_token"]:
                row.update(status="stuck", error="Exited without a completion receipt; inspect before retrying.")
                self.event("job_stuck", job=job["id"])
        self.save()

    def start(self, job, gpu):
        if time.time() - self.state["last_start"] < self.plan["stagger_seconds"]:
            return False
        if Path(job["log"]).exists():
            raise RuntimeError(f"Refusing duplicate output {job['log']}")
        cfg = Path(job["argv"][job["argv"].index("--config-path") + 1])
        if hashlib.sha256(cfg.read_bytes()).hexdigest() != job["config_sha256"]:
            raise RuntimeError(f"Configuration changed: {cfg}")
        verify_all(self.plan)
        row = self.state["jobs"][job["id"]]
        row.update(status="launching", gpu=gpu, started_utc=now())
        self.save()
        proc = subprocess.Popen([sys.executable, str(HERE / "controller_harness.py"), "--job", RUN.name, job["id"],
                                 str(gpu)],
                                cwd=REPO, stdin=subprocess.DEVNULL, start_new_session=True)
        row.update(status="running", pid=proc.pid, start_token=identity(proc.pid))
        self.handles[job["id"]] = proc
        self.state["last_start"] = time.time()
        self.save()
        self.event("job_started", job=job["id"], gpu=gpu, pid=proc.pid)
        return True

    def tick(self):
        self.reap()
        rows, jobs = self.state["jobs"], self.plan["jobs"]
        if all(rows[j["id"]]["status"] in ("completed", "stuck") for j in jobs):
            stuck = [j["id"] for j in jobs if rows[j["id"]]["status"] == "stuck"]
            self.event("queue_done", episodes=len(jobs), stuck=stuck)
            self.state["phase"] = "done"
            self.save()
            return False
        running = [r for r in rows.values() if r["status"] in ("running", "launching")]
        if len(running) >= self.plan["concurrency"]:
            self.wait_message(f"{len(running)} running, the queue's concurrency")
            return True
        if not server_ready(self.plan):
            self.wait_message("the policy's server is not ready, or serves another adapter")
            return True
        for kind in self.plan["kind_order"]:
            members = [j for j in jobs if j["kind"] == kind]
            active = sum(rows[j["id"]]["status"] in ("running", "launching") for j in members)
            if active >= self.plan["kind_caps"][kind]:
                continue
            pending = [j for j in members if rows[j["id"]]["status"] == "pending"]
            if not pending:
                continue
            for gpu in sorted(self.plan["gpu_caps"], key=lambda g: sum(r.get("gpu") == int(g) for r in running)):
                used = sum(r.get("gpu") == int(gpu) for r in running)
                if used < self.plan["gpu_caps"][gpu] and self.start(pending[0], int(gpu)):
                    return True
            self.wait_message(f"{kind}: no GPU slot yet ({len(running)} running)")
            return True
        self.wait_message(f"nothing to start ({len(running)} running)")
        return True

    def run(self):
        with (RUN / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                while self.tick():
                    time.sleep(30)
            except Exception as exc:
                self.state.update(phase="stopped", error=repr(exc))
                self.save()
                self.event("queue_stopped", error=repr(exc))
                raise


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--job":
        RUN = HERE / "runs" / sys.argv[2]
        one_job(sys.argv[3], int(sys.argv[4]))
    else:
        RUN = HERE / "runs" / sys.argv[1]
        Queue().run()
