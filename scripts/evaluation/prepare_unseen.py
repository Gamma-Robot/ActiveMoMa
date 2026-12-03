"""Evaluation runs on the unseen instances: a manifest for scripts/evaluation/controller_harness.py, the queue runner of
the evaluation rows.

The set is the 20 unseen instances per task of instances.json (drawn with seed 20261028 from instances that no training
or development run used). Every policy starts through the launcher (activemoma/envs/launch.py) with
per-instance configs written once under configs/ (tasks.config_text: the task's config with the instance):
  --policy gpt6: the teacher, GPT-6 Astra through an OpenAI-compatible endpoint on port 8111, reasoning medium,
      max_tokens 20480;
  --policy local --model NAME --port P --adapter DIR: a student, the 8B with a LoRA adapter, greedy, max_tokens 2048;
      the adapter's files are hashed;
  --policy base --port P: the 8B base model (the server's adapter disabled), greedy, max_tokens 2048;
  --policy sft --port P --adapter DIR: the SFT student, served under the name "sft"; the adapter's files are hashed.

Outputs under /data/activemoma/outputs/vlna_edge/unseen/<name>_eval. From the repository root (REPO):
    python3 scripts/evaluation/prepare_unseen.py --name unseen_gpt6 --set heldout --policy gpt6 --gpu-caps 0:2 1:2
    python3 scripts/evaluation/controller_harness.py unseen_gpt6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/workspace/ActiveMoMa")
DATA = Path("/data/activemoma")
TMP = REPO / "scripts"
RUNS = TMP / "evaluation/runs"
TAG = "unseen"
sys.path.insert(0, str(HERE))
from tasks import TASKS, config_text  # noqa: E402

BUDGET = {task: budget for task, (_b, _a, budget, _n) in TASKS.items()}

TEACHER = ["--model", "gpt-6-astra", "--server-url", "http://127.0.0.1:8111/chat/completions", "--temperature", "0",
           "--max-tokens", "20480", "--record-video", "False", "--reasoning-effort", "medium"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def instance_sets(name: str) -> dict[str, list[int]]:
    assert name == "heldout", name
    return json.loads((HERE / "instances.json").read_text())["instances"]


def config(set_name: str, task: str, i: int) -> Path:
    """The instance's config, written once; a second row of the set checks it is unchanged."""
    path = HERE / "configs" / f"{set_name}_{task}_{i:03d}.yaml"
    text = config_text(TASKS[task][0], i)
    if path.exists():
        assert path.read_text() == text, f"{path} differs from the config of instance {i}"
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="run name: runs/<name> and outputs <name>_eval")
    parser.add_argument("--set", choices=["heldout"], required=True)
    parser.add_argument("--policy", choices=["local", "gpt6", "base", "sft"], required=True)
    parser.add_argument("--model", help="local: the served model name")
    parser.add_argument("--port", type=int, help="local: the server's port")
    parser.add_argument("--adapter", type=Path, help="local: the LoRA checkpoint the server must serve")
    parser.add_argument("--tasks", nargs="+", help="default: every task of the set")
    parser.add_argument("--gpu-caps", nargs="+", required=True, help="gpu:max simulators")
    parser.add_argument("--concurrency", type=int, help="default: the sum of the GPU caps")
    parser.add_argument("--stagger", type=int, help="seconds between starts (default 60)")
    args = parser.parse_args()
    caps = {g: int(n) for g, n in (c.split(":") for c in args.gpu_caps)}
    run = RUNS / args.name
    if (run / "manifest.json").exists():
        raise SystemExit(f"{run}/manifest.json exists; a run is prepared once")
    entry = REPO / "activemoma/envs/launch.py"
    group = f"{args.name}_eval"
    adapter = adapter_sha = None
    if args.policy == "local":
        assert args.model and args.port and args.adapter, "--policy local needs --model, --port and --adapter"
        model = args.model
        adapter = args.adapter.resolve()
        files = sorted(p.name for p in adapter.iterdir() if p.name.startswith("adapter_"))
        assert "adapter_model.safetensors" in files, files
        adapter_sha = {name: sha(adapter / name) for name in files}
        policy = ["--model", model, "--server-url", f"http://127.0.0.1:{args.port}/v1/chat/completions",
                  "--temperature", "0", "--max-tokens", "2048", "--record-video", "False"]
    elif args.policy == "base":
        assert args.port, "--policy base needs --port"
        model = "base"
        policy = ["--model", model, "--server-url", f"http://127.0.0.1:{args.port}/v1/chat/completions",
                  "--temperature", "0", "--max-tokens", "2048", "--record-video", "False"]
    elif args.policy == "sft":
        assert args.port and args.adapter, "--policy sft needs --port and --adapter"
        model = "sft"
        adapter = args.adapter.resolve()
        files = sorted(p.name for p in adapter.iterdir() if p.name.startswith("adapter_"))
        assert "adapter_model.safetensors" in files, files
        adapter_sha = {name: sha(adapter / name) for name in files}
        policy = ["--model", model, "--server-url", f"http://127.0.0.1:{args.port}/v1/chat/completions",
                  "--temperature", "0", "--max-tokens", "2048", "--record-video", "False"]
    else:
        model = "gpt-6-astra"
        policy = TEACHER
    sets = instance_sets(args.set)
    tasks = args.tasks or list(sets)
    jobs = []
    for task in tasks:
        for i in sets[task]:
            cfg = config(args.set, task, i)
            out = DATA / f"outputs/vlna_edge/{TAG}/{group}/{task}/instance_{i:03d}"
            argv = ["scripts/setup/b1k_h100_run.sh", str(entry), "--config-path", str(cfg), *policy,
                    "--output-dir", str(out)]
            jobs.append({"id": f"{args.name}_{task}_{i:03d}", "kind": group, "task": task, "instances": [i],
                         "budget": BUDGET[task], "config_sha256": sha(cfg),
                         "argv": argv,
                         "log": str(DATA / f"logs/{TAG}/{group}/{task}/instance_{i:03d}.log")})
    # tasks interleaved, so that partial results cover every task
    order = sorted(jobs, key=lambda j: ([x["id"] for x in jobs if x["task"] == j["task"]].index(j["id"]),
                                        tasks.index(j["task"])))
    concurrency = args.concurrency or sum(caps.values())
    plan = {"status": "final", "prepared_utc": datetime.now(timezone.utc).isoformat(), "name": args.name,
            "group": group, "set": args.set, "shading": "basic", "policy": args.policy,
            "model": model, "port": args.port, "entry": str(entry),
            "adapter": None if adapter is None else str(adapter), "adapter_sha256": adapter_sha,
            "kind_order": [group], "kind_caps": {group: concurrency}, "concurrency": concurrency,
            "gpu_caps": caps, "stagger_seconds": args.stagger or 60, "jobs": order}
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(len(order), "jobs in", run, "; first", [j["id"] for j in order[:6]], "caps", caps, "concurrency",
          concurrency)


if __name__ == "__main__":
    main()
