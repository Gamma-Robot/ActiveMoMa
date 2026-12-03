#!/usr/bin/env python3
"""When an executed candidate succeeded, and how a model's estimates of the candidates are scored: an approach followed by
a pick succeeds when the gripper then holds the object, followed by a place when the place raises the task's score; a
pick when the gripper holds the object; a place when it raises the score. A run that failed on the infrastructure
(infrastructure_error) has no outcome. Also asks a model recorded decisions as questions and reports the answers.

    python3 scripts/distillation/probe_answer.py --probes <dir>/probes.jsonl --out answers.jsonl --server-url <endpoint> \\
        --model gpt-6-astra --reasoning-effort medium
    python3 scripts/distillation/probe_answer.py --report answers.jsonl ...
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import math
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

QUESTION = """Before you act, a question about your next step. Here are candidate calls for it; they differ only in \
their physical arguments:
{candidates}
For each candidate, estimate the probability (0 to 1) that it succeeds, where success means {success}. Then choose \
the candidate you would run. Reply with JSON only, no other text: {{"p": [one probability per candidate, in the \
order listed], "choice": <the number of the candidate you choose>}}"""
SUCCESS = {
    "approach_pick": "the base reaches the stance with the object in view and within reach, and then {follow} leaves "
                     "the object held in the gripper",
    "approach_place": "the base reaches the stance and then {follow} puts the held object in or on the target",
    "approach": "the base reaches the stance with the object in view and within reach",
    "pick": "the gripper holds the object afterwards",
    "place": "the held object ends up in or on the target",
}


def infrastructure_error(outcome: dict) -> bool:
    """A service/runner failure is unknown, not a physical failure (which may also return rc=1)."""
    if outcome.get("rc") is None or outcome.get("exception"):
        return True
    text = " ".join(str(outcome.get(k, "")) for k in ("error", "report"))
    return any(marker in text.lower() for marker in (
        "failed to communicate with graspnet", "connectionerror", "connection refused",
        "readtimeout", "connecttimeout", "outofmemoryerror", "cuda out of memory",
        "/segment failed", "wallclocktimeouterror",
    ))


def succeeded(probe: dict, row: dict) -> bool | None:
    first, follow = row["first"], row.get("followup")
    if infrastructure_error(first) or (follow is not None and infrastructure_error(follow)):
        return None
    if probe["skill"] == "approach":
        if first["rc"] != 0:
            return False
        if probe.get("followup_code") is None:
            return True
        if follow is None:  # not run: the approach failed (handled above) or follow-ups were off
            return None
        if "place(" in probe["followup_code"]:
            return follow["score"] > first["score"] + 1e-6
        return follow["rc"] == 0
    if probe["skill"] == "pick":
        return first["rc"] == 0
    if probe["skill"] == "place":
        # A release may achieve the goal before the skill's post-release checks raise.
        return first["score"] > probe["score_before"] + 1e-6
    return None


def exclusion_reasons(probe: dict) -> list[str]:
    """Require the same complete, reproducible candidate set for all models."""
    rows = probe.get("candidates", [])
    recorded = [r for r in rows if r.get("label") == "recorded"]
    reasons = []
    if len(recorded) != 1:
        reasons.append("missing_or_duplicate_recorded")
    else:
        row = recorded[0]
        checks = [("first", row.get("faithful", {}))]
        if probe.get("followup_code") and row["first"].get("rc") == 0:
            checks.append(("followup", row.get("followup_faithful", {})))
        placement = probe["skill"] == "place" or "place(" in (probe.get("followup_code") or "")
        for stage, check in checks:
            for field in ("rc", "error", *(("score",) if placement else ())):
                if check.get(field) is not True:
                    reasons.append(f"{stage}_{field}_not_faithful")
    if not rows:
        reasons.append("no_candidates")
    elif any(succeeded(probe, row) is None for row in rows):
        reasons.append("unknown_candidate_outcome")
    return reasons


def load_probes(paths: list[Path]) -> tuple[list[dict], dict]:
    """Read only finalized files. Keep a point-level exclusion ledger and separate fidelity counts."""
    eligible, points, seen = [], [], set()
    fidelity = collections.defaultdict(lambda: collections.Counter())
    files = []
    for path in paths:
        summary_path = path.parent / "summary.json"
        if not summary_path.exists():
            files.append({"path": str(path), "excluded": "episode_not_finalized"})
            continue
        summary = json.loads(summary_path.read_text())
        files.append({"path": str(path), "diverged": summary.get("diverged")})
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            probe = json.loads(line)
            key = (probe["context"], probe["block"])
            if key in seen:
                raise ValueError(f"Duplicate probe: {key}")
            seen.add(key)
            reasons = exclusion_reasons(probe)
            if probe["block"] not in summary.get("probed", []):
                reasons.append("point_not_in_summary")
            if summary.get("diverged") is not None and probe["block"] >= summary["diverged"]:
                reasons.append("replay_diverged_before_point")
            elif (
                summary.get("diverged") is not None and probe.get("followup_code")
                and probe["block"] + 1 >= summary["diverged"]
            ):
                reasons.append("replay_diverged_during_followup")
            for row in probe["candidates"]:
                if row["label"] != "recorded":
                    continue
                for stage, field in (("first", "faithful"), ("followup", "followup_faithful")):
                    for name, matched in row.get(field, {}).items():
                        counter = fidelity[f"{stage}_{name}"]
                        counter["total"] += 1
                        counter["matched"] += matched is True
            points.append({
                "path": str(path), "context": probe["context"], "block": probe["block"],
                "skill": probe["skill"], "excluded": reasons,
                "candidates": len(probe["candidates"]),
            })
            if not reasons:
                eligible.append(probe)
    all_fail = sum(not any(succeeded(p, r) for r in p["candidates"]) for p in eligible)
    audit = {
        "files": files, "points": points, "total_points": len(points), "eligible_points": len(eligible),
        "exclusions": dict(collections.Counter(reason for p in points for reason in p["excluded"])),
        "fidelity": dict(fidelity), "all_candidates_fail": all_fail,
        "all_candidates_fail_rate": all_fail / len(eligible) if eligible else None,
        "label_note": "pick uses skill return code; placement uses task score increase, not object-specific truth",
    }
    return eligible, audit


def success_text(probe: dict) -> str:
    follow = probe.get("followup_code")
    if probe["skill"] == "approach" and follow:
        kind = "approach_place" if "place(" in follow else "approach_pick"
        return SUCCESS[kind].format(follow=follow.strip().splitlines()[-1])
    return SUCCESS[probe["skill"]]


def candidate_code(probe: dict, row: dict) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in row["kwargs"].items())
    return f"{probe['skill']}({args})"


def with_images(messages: list, folder: Path) -> list:
    """The recorded messages with their image files (paths relative to the call's folder) as data URLs."""
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "image_url" and not str(p["image_url"]["url"]).startswith("data:"):
                    data = base64.b64encode((folder / p["image_url"]["url"]).read_bytes()).decode()
                    p = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
                parts.append(p)
            content = parts
        out.append({"role": m["role"], "content": content})
    return out


def parse(text: str, n: int) -> tuple[list[float] | None, int | None]:
    for m in re.finditer(r"\{[^{}]*\}", text or "", re.S):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        p, choice = d.get("p"), d.get("choice")
        if isinstance(p, list) and len(p) == n and all(
            type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in p
        ):
            return [float(x) for x in p], choice if type(choice) is int and 0 <= choice < n else None
    return None, None


def ask(args, probe: dict, opener) -> dict:
    reasons = exclusion_reasons(probe)
    if reasons:
        raise ValueError(f"Ineligible probe: {reasons}")
    rows = probe["candidates"]
    order = list(range(len(rows)))
    random.Random(f"{probe['context']}|{probe['block']}").shuffle(order)
    listed = "\n".join(f"{i}) {candidate_code(probe, rows[j])}" for i, j in enumerate(order))
    context = Path(probe["context"])
    record = json.loads(context.read_text())
    messages = with_images(record["messages"], context.parent)
    messages.append({"role": "user", "content": QUESTION.format(candidates=listed, success=success_text(probe))})
    body = {"model": args.model, "messages": messages, "temperature": 0, "max_tokens": args.max_tokens}
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    t0, text, error = time.time(), None, None
    try:
        request = urllib.request.Request(args.server_url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=args.timeout) as reply:
            text = json.load(reply)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}"
    except Exception as exc:  # recorded; the report leaves the probe out
        error = repr(exc)[:500]
    p, choice = parse(text, len(rows))
    back = {j: i for i, j in enumerate(order)}  # candidate index -> listed position
    return {"context": probe["context"], "block": probe["block"], "skill": probe["skill"], "model": args.model,
            "listed": [candidate_code(probe, rows[j]) for j in order], "reply": text, "error": error,
            "p": None if p is None else [p[back[j]] for j in range(len(rows))],
            "choice": None if choice is None else order[choice],
            "truth": [succeeded(probe, r) for r in rows], "labels": [r["label"] for r in rows],
            "protocol": 2, "max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort,
            "seconds": round(time.time() - t0, 1)}


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def answer_key(row: dict) -> tuple:
    return row["model"], row["context"], row["block"]


def unique_answers(paths: list[Path]) -> list[dict]:
    """Keep the first non-HTTP-error response, not the best-scoring attempt or duplicated retries."""
    unique = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = answer_key(row)
            if key in unique and (unique[key]["truth"], unique[key]["labels"]) != (row["truth"], row["labels"]):
                raise ValueError(f"Ground truth changed across attempts: {key}")
            if key not in unique or unique[key].get("error"):
                unique[key] = row
    return list(unique.values())


def metrics(rows: list[dict]) -> dict:
    """Paired choice/oracle/random baselines use exactly the same decision points."""
    def mean(values):
        return statistics.mean(values) if values else None

    answered = [
        r for r in rows if not r.get("error") and isinstance(r.get("p"), list)
        and len(r["p"]) == len(r["truth"]) and r["truth"]
        and all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in r["p"])
    ]
    choices = [r for r in answered if type(r.get("choice")) is int and 0 <= r["choice"] < len(r["truth"])]
    chosen = [int(r["truth"][r["choice"]]) for r in choices]
    oracle = [int(any(r["truth"])) for r in choices]
    ps = [p for r in answered for p in r["p"]]
    ys = [y for r in answered for y in r["truth"]]
    dataset = [r for r in rows if r["truth"]]
    # Average tied maxima so option order does not give either model a hidden tie-breaking advantage.
    ranked = [
        statistics.mean(y for p, y in zip(r["p"], r["truth"]) if p == max(r["p"]))
        for r in answered
    ]
    return {
        "points": len(rows), "answered": len(answered), "chosen": len(choices),
        "http_or_transport_errors": sum(bool(r.get("error")) for r in rows),
        "invalid_responses": sum(not r.get("error") for r in rows) - len(choices),
        "chosen_success": mean(chosen), "oracle_success": mean(oracle),
        "regret": mean([o - c for o, c in zip(oracle, chosen)]),
        "random_success": mean([statistics.mean(r["truth"]) for r in choices]),
        "recorded_success": mean([
            r["truth"][r["labels"].index("recorded")] for r in choices if "recorded" in r["labels"]
        ]),
        "all_candidates_fail": sum(not any(r["truth"]) for r in dataset),
        "all_candidates_fail_rate": mean([not any(r["truth"]) for r in dataset]),
        "self_ranked_points": len(answered), "self_ranked_success": mean(ranked),
        "self_ranked_regret": mean([int(any(r["truth"])) - s for r, s in zip(answered, ranked)]),
        "choice_is_max_probability": mean([r["p"][r["choice"]] == max(r["p"]) for r in choices]),
        "prediction_count": len(ps), "mean_p": mean(ps), "observed_success": mean(ys),
        "brier": mean([(p - y) ** 2 for p, y in zip(ps, ys)]), "auroc": auroc(ps, ys),
    }


def report(paths: list[Path]) -> dict:
    rows = unique_answers(paths)
    groups = {model: [r for r in rows if r["model"] == model] for model in sorted({r["model"] for r in rows})}
    output = {}
    for model, group in groups.items():
        output[model] = {"overall": metrics(group), "by_skill": {
            skill: metrics([r for r in group if r["skill"] == skill])
            for skill in sorted({r["skill"] for r in group})
        }}
        print(model, json.dumps(output[model]["overall"], allow_nan=False))
    if len(groups) > 1:
        valid = {
            model: {
                (r["context"], r["block"]): r for r in group
                if metrics([r])["chosen"] == 1
            }
            for model, group in groups.items()
        }
        common = sorted(set.intersection(*(set(group) for group in valid.values())))
        for key in common:
            reference = next(iter(valid.values()))[key]
            if any(
                (group[key]["truth"], group[key]["labels"]) != (reference["truth"], reference["labels"])
                for group in valid.values()
            ):
                raise ValueError(f"Models saw different candidate outcomes: {key}")
        output["paired"] = {
            "points": len(common),
            "models": {model: metrics([group[k] for k in common]) for model, group in valid.items()},
        }
        print("paired", json.dumps(output["paired"], allow_nan=False))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probes", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--server-url", default="http://127.0.0.1:8111/chat/completions")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--max-tokens", type=int, default=2048, help="HF frozen endpoint limit is 2048")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--report", type=Path, nargs="*")
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--audit", action="store_true", help="Audit finalized probes without calling a model")
    args = parser.parse_args()
    if args.report:
        result = report(args.report)
        if args.report_json:
            args.report_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return
    if not args.probes or (not args.audit and args.out is None):
        parser.error("--probes and --out are required for answering; --audit needs only --probes")
    probes, audit = load_probes(args.probes)
    print(json.dumps({k: v for k, v in audit.items() if k not in ("points", "files")}), flush=True)
    if args.audit:
        if args.report_json:
            args.report_json.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    done = set()
    if args.out.exists():
        existing = unique_answers([args.out])
        if any(r["model"] != args.model for r in existing):
            parser.error("--out already contains another model")
        done = {answer_key(r) for r in existing if not r.get("error")}
    with open(args.out, "a") as out:
        for probe in probes:
            if (args.model, probe["context"], probe["block"]) in done:
                continue
            answer = ask(args, probe, opener)
            out.write(json.dumps(answer, allow_nan=False) + "\n")
            out.flush()
            print(f"{probe['skill']} block {probe['block']}: choice {answer['choice']} p {answer['p']} "
                  f"truth {answer['truth']} {answer['error'] or ''}", flush=True)


if __name__ == "__main__":
    main()
