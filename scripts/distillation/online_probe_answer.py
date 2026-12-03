#!/usr/bin/env python3
"""Asks a model a collection's decisions as questions and scores the answers: the model sees the student's input at a
decision and the candidate calls in a shuffled order, and gives each one's chance of success and a choice; the ground
truth is each candidate's success rate over its executions, judged as probe_answer.py judges a run. Its helpers
(run_success, with_question, followup) are shared by the collections.

    python3 scripts/distillation/online_probe_answer.py --root <collection root> --out answers.jsonl \\
        --server-url <endpoint> --model gpt-6-astra --reasoning-effort medium
    python3 scripts/distillation/online_probe_answer.py --report answers.jsonl ... --root <collection root>
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from online_probes import PLACES, call_code
from probe_answer import QUESTION, SUCCESS, auroc, infrastructure_error, parse, with_images

HAND_OFF = re.compile(r"(pick|place)\((?:object|target)_name='([^']+)'\)$")


def followup(probe: dict) -> str | None:
    """The follow-up an approach probe is judged by. Probes recorded before the hand-off rule of online_probes.PLACES
were followed by a pick of a place (an empty-handed approach to a sink) or a place onto a
    thing (holding one shoe, approaching another); such a follow-up prepares nothing, and the approach is judged by
    itself, from its own recorded outcome."""
    code = probe.get("followup_code")
    hand_off = HAND_OFF.match(code or "") if probe["skill"] == "approach" else None
    if hand_off and (hand_off.group(1) == "pick") == (hand_off.group(2) in PLACES):
        return None
    return code


def run_success(probe: dict, run: dict) -> bool | None:
    """As probe_answer.succeeded: a placement counts by the task's score, not by the skill's report."""
    first, follow = run["first"], run.get("followup")
    if infrastructure_error(first) or (follow is not None and infrastructure_error(follow)):
        return None  # an exception, or a service failure reported as a skill error (e.g. GraspNet unreachable)
    if probe["skill"] == "approach":
        if first["rc"] != 0:
            return False
        code = followup(probe)
        if not code:
            return True
        if follow is None:  # online_probes.py runs the follow-up after every successful approach
            return None
        if "place(" in code:
            return follow["score"] > first["score"] + 1e-6
        return follow["rc"] == 0
    if probe["skill"] == "pick":
        return first["rc"] == 0
    if probe["skill"] == "place":
        return first["score"] > probe["score_before"] + 1e-6
    return None


def candidate_rates(probe: dict) -> list[tuple[dict, float, int]]:
    """(candidate, success rate, runs counted) for every candidate with at least one counted run."""
    out = []
    for cand in probe["candidates"]:
        hits = [s for s in (run_success(probe, r) for r in cand["runs"]) if s is not None]
        if hits:
            out.append((cand, sum(hits) / len(hits), len(hits)))
    return out


def with_question(messages: list[dict], question: str) -> list[dict]:
    """The prompt with the question appended to its last user message, after a blank line. One user turn, not two:
    ms-swift merges two user messages in a row into one while the chat template keeps them apart, so a separate
    turn would be trained on other tokens than it is asked with. Shared by this
    script and the probes."""
    messages = copy.deepcopy(messages)
    last = next(m for m in reversed(messages) if m["role"] == "user")
    if isinstance(last["content"], str):
        last["content"] += "\n\n" + question
    else:
        last["content"].append({"type": "text", "text": "\n\n" + question})
    return messages


# The question for the moves online_probes.py --escapes executes at a dead end: approaches from other stances, each
# followed by the policy's own call (or, at a dead-end approach, by the hand-off it prepares).
ESCAPE_QUESTION = """Before you act, a question about your next step, {call}. From where the robot stands now, it may \
not work with any setting of its physical arguments. Here are moves to another stance instead:
{candidates}
For each move, estimate the probability (0 to 1) that it succeeds, where success means {success}. Then choose the \
move you would make. Reply with JSON only, no other text: {{"p": [one probability per move, in the order listed], \
"choice": <the number of the move you choose>}}"""


def success_text(probe: dict) -> str:
    follow = followup(probe)
    of = probe.get("escape_of") if probe.get("kind") == "escape" else None
    if of and of["skill"] != "approach":  # the policy's call itself, without the harness print its block may carry
        follow = call_code(of["skill"], of["kwargs"])
    if probe["skill"] == "approach" and follow:
        return SUCCESS["approach_place" if "place(" in follow else "approach_pick"].format(follow=follow)
    return SUCCESS[probe["skill"]]


def question_text(probe: dict, listed: list[str]) -> str:
    """The probe's question with its candidates listed in the given order: QUESTION, or ESCAPE_QUESTION for the moves
    of a dead end."""
    candidates = "\n".join(f"{i}) {c}" for i, c in enumerate(listed))
    if probe.get("kind") == "escape":
        of = probe["escape_of"]
        return ESCAPE_QUESTION.format(call=call_code(of["skill"], of["kwargs"]), candidates=candidates,
                                      success=success_text(probe))
    return QUESTION.format(candidates=candidates, success=success_text(probe))


def trial_dir(root: Path) -> Path | None:
    """The episode's trial directory: the newest one under <root>/ holding model_calls.json."""
    trials = [p for p in root.rglob("trial_*") if (p / "model_calls.json").exists()]
    return max(trials, key=lambda p: (p / "model_calls.json").stat().st_mtime) if trials else None


def load(root: Path, kinds: tuple[str, ...] = ("probe",)) -> list[dict]:
    """Every probe of every finished episode under root (an episode is finished when its runner wrote aaa_done_flag).
    kinds: "probe" for the decisions themselves; "escape" for the moves to another stance executed at a dead end
    (online_probes.py --escapes), with the id of their decision plus "|escape"."""
    probes = []
    for path in sorted(root.rglob("probes/probes.jsonl")):
        episode = path.parent.parent
        if not any(episode.rglob("aaa_done_flag")):
            continue
        trial = trial_dir(episode)
        for line in path.read_text().splitlines():
            probe = json.loads(line)
            kind = probe.get("kind", "probe")
            if kind not in kinds:
                continue
            context = None if trial is None else trial / "model_calls" / f"call_{probe['call_index']:02d}.json"
            probe.update(id=f"{episode.relative_to(root)}|{probe['block']}" + ("|escape" if kind == "escape" else ""),
                         episode=str(episode), context=str(context) if context is not None and context.exists() else None)
            probes.append(probe)
    return probes


def ask(args, probe: dict, opener) -> dict:
    rated = candidate_rates(probe)
    order = list(range(len(rated)))
    random.Random(probe["id"]).shuffle(order)
    # every candidate as its bare call, the policy's own too (its block may carry a harness note)
    listed = [call_code(probe["skill"], rated[j][0]["kwargs"]) for j in order]
    context = Path(probe["context"])
    question = question_text(probe, listed)
    messages = with_question(with_images(json.loads(context.read_text())["messages"], context.parent), question)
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
    p, choice = parse(text, len(rated))
    back = {j: i for i, j in enumerate(order)}
    return {"id": probe["id"], "skill": probe["skill"], "model": args.model, "listed": listed, "reply": text,
            "error": error, "p": None if p is None else [p[back[j]] for j in range(len(rated))],
            "choice": None if choice is None else order[choice],
            "rates": [r for _, r, _ in rated], "runs": [n for _, _, n in rated],
            "labels": [c["label"] for c, _, _ in rated], "seconds": round(time.time() - t0, 1)}


# Skill failures that no setting of the physical arguments can avoid: the state the policy reached, or its call, is
# wrong (the target unseen, nothing held, the object metres away), as the frozen skills.py words them.
STATE_FAILURES = re.compile(
    r"not detected in view|detected only with low confidence|no room called|gripper already holds|no grasp candidates "
    r"for|is no longer in the gripper|the gripper is empty|not in view; approach it first", re.I)
# A call whose argument names something absent in this state (the policy asked for grasp candidate 1 when GraspNet
# offered one): it tells nothing about what the state allows.
INVALID_ARGUMENT = re.compile(r"there is no grasp candidate \d", re.I)
FAR = re.compile(r"the object (\d+(?:\.\d+)?) m from the base")
REACH_M = 1.2  # skills.py: beyond it nothing is in the arm's reach


def state_failure(outcome: dict) -> bool:
    text = f"{outcome.get('error', '')} {outcome.get('report', '')}"
    far = FAR.search(text)
    return bool(STATE_FAILURES.search(text) or (far and float(far.group(1)) > REACH_M))


def failure_cause(probe: dict) -> str | None:
    """For a probe where no candidate succeeded: 'state' when its failures are ones no argument setting can avoid
    (state_failure), apart from calls with an invalid argument, else 'physical' (within the tested grid nothing
    works); None when something succeeded."""
    rated = candidate_rates(probe)
    if not rated or max(r for _, r, _ in rated) > 0:
        return None
    firsts = [run["first"] for cand, _, _ in rated for run in cand["runs"] if run_success(probe, run) is False]
    telling = [f for f in firsts if not INVALID_ARGUMENT.search(f"{f.get('error', '')} {f.get('report', '')}")]
    return "state" if telling and all(state_failure(f) for f in telling) else "physical"


def probe_stats(probes: list[dict]) -> dict:
    """Facts of the probes themselves, independent of any model: reproducibility and how often nothing works, split
    into the policy's own doing (a state or call no argument setting can rescue) and the skill's physical limits."""
    repeated = agree = 0
    best, policy, mean, all_fail = [], [], [], 0
    causes = collections.Counter(failure_cause(p) for p in probes)
    for probe in probes:
        rated = candidate_rates(probe)
        if not rated:
            continue
        for cand, _, _ in rated:
            hits = [s for s in (run_success(probe, r) for r in cand["runs"]) if s is not None]
            if len(hits) >= 2:
                repeated += 1
                agree += len(set(hits)) == 1
        rates = [r for _, r, _ in rated]
        best.append(max(rates))
        mean.append(statistics.mean(rates))
        all_fail += max(rates) == 0
        policy += [r for c, r, _ in rated if c["label"] == "policy"]
    n = len(best)
    return {"probes": n, "repeated_candidates": repeated,
            "repeat_agreement": round(agree / repeated, 3) if repeated else None,
            "best_option": round(statistics.mean(best), 3) if n else None,
            "random_option": round(statistics.mean(mean), 3) if n else None,
            "policy_own_choice": round(statistics.mean(policy), 3) if policy else None,
            "all_fail_share": round(all_fail / n, 3) if n else None,
            "all_fail_state": causes["state"], "all_fail_physical": causes["physical"]}


def metrics(rows: list[dict]) -> dict:
    answered = [r for r in rows if r["p"] is not None and r["choice"] is not None]
    chosen = [r["rates"][r["choice"]] for r in answered]
    regret = [max(r["rates"]) - r["rates"][r["choice"]] for r in answered]
    ps = [p for r in answered for p in r["p"]]
    ys = [y for r in answered for y in r["rates"]]
    return {"questions": len(rows), "answered": len(answered),
            "errors": sum(1 for r in rows if r["error"]), "malformed": sum(1 for r in rows if not r["error"]
                                                                             and r["p"] is None),
            "chosen_success": round(statistics.mean(chosen), 3) if chosen else None,
            "regret_to_best": round(statistics.mean(regret), 3) if regret else None,
            "mean_p": round(statistics.mean(ps), 3) if ps else None,
            "mean_actual": round(statistics.mean(ys), 3) if ys else None,
            "brier": round(statistics.mean((p - y) ** 2 for p, y in zip(ps, ys)), 3) if ps else None,
            "auroc": None if not ps else auroc(ps, [y >= 0.5 for y in ys])}


def report(paths: list[Path], root: Path | None, kind: str = "probe") -> None:
    if root is not None:
        probes = load(root, (kind,))
        print("probes:", json.dumps(probe_stats(probes)))
        for skill in ("approach", "pick", "place"):
            sel = [p for p in probes if p["skill"] == skill]
            if sel:
                print(f"  {skill}:", json.dumps(probe_stats(sel)))
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        print(f"== {path.name}:", json.dumps(metrics(rows)))
        for skill in ("approach", "pick", "place"):
            sel = [r for r in rows if r["skill"] == skill]
            if sel:
                print(f"  {skill}:", json.dumps(metrics(sel)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="online probes root (searched recursively)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--server-url", default="http://127.0.0.1:8111/chat/completions")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--report", type=Path, nargs="*")
    parser.add_argument("--kind", choices=("probe", "escape"), default="probe",
                        help="the decisions, or the moves to another stance at dead ends (online_probes.py --escapes)")
    args = parser.parse_args()
    if args.report is not None:
        report(args.report, args.root, args.kind)
        return
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    done = set()
    if args.out.exists():  # resume: a question answered without a transport error is never asked again
        done = {r["id"] for r in map(json.loads, args.out.read_text().splitlines()) if not r["error"]}
    with open(args.out, "a") as out:
        for probe in load(args.root, (args.kind,)):
            if probe["id"] in done or probe["context"] is None or not candidate_rates(probe):
                continue
            answer = ask(args, probe, opener)
            out.write(json.dumps(answer) + "\n")
            out.flush()
            print(f"{probe['id']} {probe['skill']}: choice {answer['choice']} rates {answer['rates']} "
                  f"{answer['error'] or ''}", flush=True)


if __name__ == "__main__":
    main()
