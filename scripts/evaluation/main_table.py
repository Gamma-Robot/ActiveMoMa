#!/usr/bin/env python3
"""The main table: the rows' scores on their runs' instances, per task and over the tasks, paired on the instances every
row has finished. A row is NAME=GROUP/MODEL under the output root. An episode counts only with a valid completion
receipt (the queue's results/<job id>.json: exit code 0 and the runner's "Trial N took" line), with the score of its
newest trial directory; how episodes end comes from episode_endings.py.

    python3 scripts/evaluation/main_table.py --root /data/activemoma/outputs/vlna_edge/unseen <name>=<group>/<model> ...
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from episode_endings import ending

ROOT = Path("/data/activemoma/outputs/vlna_edge/formal")
REPO = Path(__file__).resolve().parents[2]
TMP = REPO / "scripts"  # the folders of the pipeline sit under scripts/
RUNS = TMP / "evaluation/runs"  # the controllers' runs: <name>/manifest.json and <name>/results/<job id>.json
TASKS = ("soda", "radio", "three_cans", "shoes", "eggs", "mousetraps")
TRIAL = re.compile(r"reward_([\d.]+)_taskcompleted_(\d)$")
INSTANCE = re.compile(r"instance_(\d+)")
# the runner's lines (activemoma/envs/runner.py and trial.py)
TOOK = re.compile(r"Trial\s+(\d+)\s+took")  # the trial ran to its end: the controllers' receipt test
FAILED = re.compile(r"Trial\s+\d+\s+raised\s+\S+; counted as failed")  # a non-timeout exception
TIMED_OUT = re.compile(r"Trial\s+\d+\s+timed out (?!\(attempt)")  # the last attempt timed out (not "... Retrying")
# summary.txt of a trial's final save (trial._build_log_lines); a code block's save holds only the program, and a
# timed-out last attempt's starts with "Trial N timed out after"
FINAL = ("-" * 100 + "\nGenerated program:\n", "\n\n\nEnvironment response:\n  Sandbox failed: ")


def newest(episode: Path) -> Path | None:
    """the episode's newest trial directory"""
    trials = [t for t in episode.glob("trial_*") if TRIAL.search(t.name)]
    return max(trials, key=lambda p: p.stat().st_mtime) if trials else None


def final_save(trial: Path) -> bool:
    try:
        text = (trial / "summary.txt").read_text(errors="replace")
    except OSError:
        return False
    return text.startswith(FINAL[0]) and FINAL[1] in text


@functools.lru_cache(maxsize=None)
def jobs(manifest: Path) -> tuple[tuple[dict, Path], ...]:
    """the manifest's one-instance jobs, each with the episode directory it writes: its --output-dir with the model
    inserted, where launch.py writes the trials (runner._setup_output_dir)"""
    plan = json.loads(manifest.read_text())
    out = []
    for job in (plan.get("jobs") if isinstance(plan, dict) else None) or []:
        try:
            argv = job["argv"]
            out_dir = Path(argv[argv.index("--output-dir") + 1])
            model = argv[argv.index("--model") + 1].replace("/", "_")
            if "id" not in job or len(job["instances"]) != 1:
                continue
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            continue  # not an episode's job
        out.append((job, Path(os.path.normpath(out_dir.parent / model / out_dir.name))))
    return tuple(out)


def row_jobs(manifest: Path, root: Path, group: str, model: str) -> list[tuple[dict, Path]]:
    """the manifest's jobs writing episodes of the row (ROOT/GROUP/<task>/MODEL/instance_NNN)"""
    top = Path(os.path.abspath(root / group))
    return [(job, ep) for job, ep in jobs(manifest) if ep.parent.parent.parent == top and ep.parent.name == model]


def manifest_of(root: Path, group: str, model: str) -> Path | None:
    """the row's manifest: runs/<name>/manifest.json for GROUP <name>_eval (prepare_unseen writes
    them there), else the one manifest of the repository's folders (*/) with jobs writing the row's
    episodes; None if there is none"""
    named = RUNS / group.removesuffix("_eval") / "manifest.json"
    if named.exists():
        if not row_jobs(named, root, group, model):
            raise SystemExit(f"{named} has no job writing to {root / group}/<task>/{model}: --root or MODEL?")
        return named
    found = []
    for path in sorted(TMP.glob("*/manifest.json")):
        try:
            if row_jobs(path, root, group, model):
                found.append(path)
        except (OSError, ValueError):
            continue  # not a queue's manifest
    if len(found) > 1:
        raise SystemExit(f"{group}/{model}: several manifests write its episodes ({', '.join(map(str, found))}); "
                         "name its own with --manifest")
    return found[0] if found else None


def receipt(manifest: Path, job: dict) -> str | None:
    """None for a valid completion receipt (results/<job id>.json beside the manifest, written by the controller when
    the job's process ended: exit code 0 and "Trial N took" in its log for exactly the job's instances), else why not"""
    try:
        got = json.loads((manifest.parent / "results" / f"{job['id']}.json").read_text())
    except OSError:
        return "no receipt"
    except ValueError:
        return "unreadable receipt"
    if isinstance(got, dict) and got.get("valid") is True:
        return None
    if isinstance(got, dict) and "returncode" in got:
        return f"invalid receipt (exit code {got['returncode']}, finalized {got.get('finalized')})"
    return "invalid receipt"


def log_dir(root: Path, group: str) -> Path | None:
    """the row's logs, where the controllers write them (activemoma_data/logs/<tag>/GROUP for the output root
    activemoma_data/outputs/vlna_edge/<tag>); None if there are none"""
    root = Path(os.path.abspath(root))
    if (root.parent.name, root.parent.parent.name) != ("vlna_edge", "outputs"):
        return None
    logs = root.parent.parent.parent / "logs" / root.name / group
    return logs if logs.is_dir() else None


def unreceipted(episode: Path, instance: int, log: Path | None) -> str | None:
    """the check of an episode without a manifest, the strictest its directory and log (None: the row has no logs)
    allow: None if it passes, else why not"""
    if not (episode / "aaa_done_flag").exists():
        return "no aaa_done_flag"
    trial = newest(episode)
    if trial is None:
        return "no trial directory"
    if log is not None:
        try:
            text = log.read_text(errors="replace")
        except OSError:
            return "no log"
        if FAILED.search(text):
            return "log: counted as failed"
        if TIMED_OUT.search(text):
            return "log: last attempt timed out"
        took = {int(n) for n in TOOK.findall(text)}
        if took != {instance}:
            return f'log: "Trial N took" for {sorted(took)}' if took else 'log: no "Trial N took"'
    if not final_save(trial):
        return "newest trial directory not the trial's final save"
    return None


def episodes(root: Path, group: str, model: str, task: str, manifest: Path | None
             ) -> tuple[dict[int, Path], dict[int, str]]:
    """instance -> its newest trial directory, for the row's episodes of the task with a valid completion receipt (the
    manifest's; without one, those passing unreceipted); instance -> why each other episode is left out"""
    here = Path(os.path.abspath(root / group / task / model))
    counted, excluded = {}, {}
    if manifest is not None:
        for job, episode in jobs(manifest):
            if episode.parent != here:
                continue
            i = job["instances"][0]
            why = receipt(manifest, job)
            trial = None if why else newest(episode)
            if why is None and trial is None:
                why = "valid receipt, no trial directory"
            if why:
                excluded[i] = why
            else:
                counted[i] = trial
        others, why_other = list(here.glob("instance_*")), "not a job of the manifest"
    else:
        logs = log_dir(root, group)
        for episode in here.glob("instance_*"):
            m = INSTANCE.fullmatch(episode.name)
            if not m:
                continue
            i = int(m.group(1))
            why = unreceipted(episode, i, None if logs is None else logs / task / f"{episode.name}.log")
            if why:
                excluded[i] = why
            else:
                counted[i] = newest(episode)
        others = list((logs / task).glob("instance_*.log")) if logs is not None else []
        why_other = "log, no episode directory"
    for path in others:  # what the row's directories hold beyond its manifest's jobs, or its logs beyond its episodes
        m = INSTANCE.fullmatch(path.name.removesuffix(".log"))
        if m and int(m.group(1)) not in counted and int(m.group(1)) not in excluded:
            excluded[int(m.group(1))] = why_other
    return counted, excluded


def finished(root: Path, group: str, model: str, task: str, manifest: Path | None = None) -> dict[int, Path]:
    """instance -> its newest trial directory, for the episodes with a valid completion receipt (episodes; the row's
    manifest found by manifest_of unless given)"""
    return episodes(root, group, model, task, manifest or manifest_of(root, group, model))[0]


def score(trial: Path) -> tuple[float, int]:
    m = TRIAL.search(trial.name)
    return float(m.group(1)), int(m.group(2))


def interval(diffs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", nargs="+", help="NAME=GROUP/MODEL; the first row is the reference")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tasks", nargs="+", default=TASKS, help="e.g. tidy for the unseen task")
    parser.add_argument("--manifest", action="append", default=[], metavar="NAME=PATH",
                        help="a row's manifest where it is not found (its receipts in results/ beside it); repeatable")
    args = parser.parse_args()
    rows = []
    for spec in args.rows:
        name, path = spec.split("=", 1)
        group, model = path.split("/", 1)
        rows.append((name, group, model))
    given = dict(spec.split("=", 1) for spec in args.manifest)
    if set(given) - {name for name, _, _ in rows}:
        raise SystemExit(f"--manifest for no row: {sorted(set(given) - {name for name, _, _ in rows})}")
    manifests = {}
    for name, group, model in rows:
        manifests[name] = Path(given[name]) if name in given else manifest_of(args.root, group, model)
        if name in given and not row_jobs(manifests[name], args.root, group, model):
            raise SystemExit(f"{given[name]} has no job writing to {args.root / group}/<task>/{model}")
    counted = {name: {} for name, _, _ in rows}  # name -> task -> instance -> newest trial directory
    excluded = {name: {} for name, _, _ in rows}  # name -> task -> instance -> why it is left out
    for name, group, model in rows:
        for task in args.tasks:
            counted[name][task], excluded[name][task] = episodes(args.root, group, model, task, manifests[name])
    print("rows (an episode counts only with a valid completion receipt):")
    for name, group, model in rows:
        if manifests[name] is not None:
            how = f"the receipts of {shown(manifests[name])}"
        else:
            logs = log_dir(args.root, group)
            how = (f"no manifest, checked by its logs ({logs}) and directories" if logs
                   else "no manifest and no logs, checked by its directories")
        out = {}
        for task in args.tasks:
            for i, why in sorted(excluded[name][task].items()):
                out.setdefault(why, {}).setdefault(task, []).append(i)
        print(f"   {name} {group}/{model}: {how}; {sum(len(c) for c in counted[name].values())} counted, "
              f"{sum(len(e) for e in excluded[name].values())} excluded")
        for why, ids in out.items():
            print(f"      excluded, {why}: " + "; ".join(f"{t} " + " ".join(map(str, v)) for t, v in ids.items()))
        stale = [f"{task} {i}" for task in args.tasks for i, t in sorted(counted[name][task].items())
                 if not final_save(t)]
        if stale:
            print("      counted, but the newest trial directory is not the trial's final save (the score of an "
                  "earlier save?): " + ", ".join(stale))
    if any(m is None for m in manifests.values()):
        print('   (without a manifest: aaa_done_flag; in the log "Trial N took" for the instance and no "counted as '
              "failed\" or last time-out; the newest trial directory the trial's final save)")
    ref = rows[0][0]
    all_diffs = {name: [] for name, _, _ in rows[1:]}
    totals = {name: [] for name, _, _ in rows}
    for task in args.tasks:
        trials = {name: counted[name][task] for name, _, _ in rows}
        common = sorted(set.intersection(*(set(t) for t in trials.values())))
        if not common:
            print(f"{task:11s} n=0   " + "  ".join(f"{n}: {len(t)} finished" for n, t in trials.items()))
            continue
        scores = {n: [score(trials[n][i]) for i in common] for n in trials}
        line = f"{task:11s} n={len(common):2d}"
        for name in trials:
            s = scores[name]
            totals[name] += [x for x, _ in s]
            line += f" | {name} {statistics.mean(x for x, _ in s):.2f} ({sum(c for _, c in s)} full)"
        for name in all_diffs:
            diffs = [a[0] - b[0] for a, b in zip(scores[name], scores[ref], strict=True)]
            all_diffs[name] += diffs
            lo, hi = interval(diffs)
            line += f" | {name}-{ref} {statistics.mean(diffs):+.2f} [{lo:+.2f}, {hi:+.2f}]"
        print(line)
    if all(totals.values()):
        line = f"{'all':11s} n={len(totals[ref]):2d}"
        for name, t in totals.items():
            line += f" | {name} {statistics.mean(t):.2f}"
        for name, diffs in all_diffs.items():
            lo, hi = interval(diffs)
            line += f" | {name}-{ref} {statistics.mean(diffs):+.2f} [{lo:+.2f}, {hi:+.2f}]"
        print(line)
    print("episode endings (all finished episodes of each row):")
    for name, group, model in rows:
        kinds = Counter()
        for task in args.tasks:
            for trial in counted[name][task].values():
                kinds[ending(trial)[0]] += 1
        n = sum(kinds.values())
        if n:
            print(f"   {name}: {n} episodes; claimed success {kinds['done: claimed success']} "
                  f"({kinds['done: claimed success'] / n:.0%}), gave up {kinds['done: gave up']}, "
                  f"completed {kinds['completed']}, stopped otherwise {kinds['stopped otherwise']}")


if __name__ == "__main__":
    main()
