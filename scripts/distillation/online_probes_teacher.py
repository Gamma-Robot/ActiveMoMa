#!/usr/bin/env python3
"""Candidates the teacher proposes: at a decision of the student's episode the teacher sees exactly the student's input
and proposes --proposals other settings of the same call (the same skill and target, other physical parameters); the
student's own call and the proposals are executed from the saved state (online_probes.py). Where none works, the
teacher is told what each did and proposes --refine more; a proposal that worked once is run again. The collection of
failure states (recover_probes.py) builds on this protocol.
"""

from __future__ import annotations

import ast
import functools
import inspect
import json
import math
import random
import signal
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import online_probes
from online_probe_answer import candidate_rates, followup, run_success, with_question
from probe_answer import SUCCESS


def success_text(name: str, follow: str | None) -> str:
    if name == "approach" and follow:
        return SUCCESS["approach_place" if "place(" in follow else "approach_pick"].format(follow=follow)
    return SUCCESS[name]


SUBJECT = {"approach": "object_name", "pick": "object_name", "place": "target_name"}
# the physical arguments a proposal may set, with the values a call can sensibly take (others are dropped as invalid);
# a string argument (support) takes a name or None
PHYSICAL = {
    "approach": {"distance": (0.2, 1.5), "angle": (-180.0, 180.0), "support": None, "standoff": (0.05, 1.0),
                 "shift": (-1.0, 1.0)},
    "pick": {"grasp": (0, 9)},
    "place": {"height": (-0.3, 0.6), "top": (0.0, 2.5), "beyond": (-1.0, 1.0), "sideways": (-1.0, 1.0)},
}
ARGS = {
    "approach": "distance and angle for an object on the floor; support (the furniture it stands on), standoff and "
                "shift for an object on furniture",
    "pick": "grasp",
    "place": "height, top, beyond and sideways",
}
FORMAT = ('Reply with JSON only, no other text: {{"calls": [{{"arguments": {{<every argument of the call>}}, '
          '"idea": "<a few words>"}}, ...]}}')
PROPOSE = ("Before you act, a question about your next step, {call}. Propose {n} other settings of this call that you "
           "expect to succeed from where the robot is now, where success means {success}. Keep the skill and its "
           "{subject} ({value!r}); choose its physical arguments ({args}) from what you see, what happened so far and "
           "the skill's documentation. Make the {n} settings clearly different from each other and from {call}, so "
           "that each tests a different idea. " + FORMAT)
REFINE = ("Before you act, a question about your next step, {call}. From where the robot is now, these settings of it "
          "were tried and none succeeded (success means {success}):\n{tried}\nPropose {n} other settings of this call, "
          "different from all of these, that you expect to succeed. Keep the skill and its {subject} ({value!r}); "
          "choose its physical arguments ({args}). Make them clearly different from each other. " + FORMAT)
EXPERIENCE = ("Notes from earlier executions of {skill} on {value!r} in this task, in other scenes or earlier in this "
              "one, each run in the simulator (the scenes differ, so take them as hints, not rules):\n{lines}\n\n")
EXPERIENCE_STEP = {"distance": 0.05, "angle": 15.0, "standoff": 0.05, "shift": 0.1, "height": 0.05, "top": 0.05,
                   "beyond": 0.1, "sideways": 0.1}
MEMORY_ROOT = Path("/data/activemoma/outputs/vlna_edge/online_probes_teacher")
MEMORY: dict[str, tuple[float, list[dict]]] = {}  # task -> (read at, probe records)
OPTS = {"teacher_url": None, "teacher_model": None, "teacher_effort": "medium", "teacher_max_tokens": 16384,
        "teacher_timeout": 900.0, "proposals": 4, "refine": 3, "max_approach": 4, "max_pick": 0, "max_place": 3,
        "probe_out": None, "keep_going": False, "no_memory": False}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STASH: list[tuple[str, dict]] = []  # the candidates the next Prober.probe executes (online_probes.candidates)


def defaults_of(api, name: str) -> dict:
    return {p.name: p.default for p in inspect.signature(getattr(api, name)).parameters.values()
            if p.default is not inspect.Parameter.empty}


def setting(name: str, defaults: dict, kwargs: dict) -> tuple:
    """The arguments that make a difference: an approach uses distance and angle on the floor, standoff and shift
    at a support (a proposal that changes only the unused pair is the same call)."""
    full = {**defaults, **kwargs}
    args = list(PHYSICAL[name])
    if name == "approach":
        args = ["support", "standoff", "shift"] if full.get("support") else ["support", "distance", "angle"]
    return tuple(None if full.get(a) is None else (round(float(full[a]), 4) if isinstance(full[a], (int, float))
                                                    else full[a]) for a in args)


def memory_records(task: str) -> list[dict]:
    """Every probe record of the task under MEMORY_ROOT (all plans), read again after 10 minutes."""
    hit = MEMORY.get(task)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    records = []
    for path in MEMORY_ROOT.glob(f"*/{task}/instance_*/probes/probes.jsonl"):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                records.append(json.loads(line))
            except ValueError:  # a line being written
                continue
    MEMORY[task] = (time.time(), records)
    return records


def experience(task: str, name: str, kwargs: dict, defaults: dict, good: int = 5, bad: int = 4) -> str:
    """EXPERIENCE for this skill and subject: the best settings that worked (rate, runs) and the settings tried most
    often without a success (at least two runs); empty when there is nothing to tell."""
    subject = kwargs.get(SUBJECT[name])
    stats: dict[tuple, list] = {}  # rounded setting -> [successes, runs]
    for record in memory_records(task):
        if record.get("skill") != name or (record.get("kwargs") or {}).get(SUBJECT[name]) != subject:
            continue
        for cand in record.get("candidates", []):
            full = {**defaults, **(cand.get("kwargs") or {})}
            args = list(PHYSICAL[name]) if name != "approach" else (
                ["support", "standoff", "shift"] if full.get("support") else ["distance", "angle"])
            key = tuple((a, round(round(float(full[a]) / EXPERIENCE_STEP[a]) * EXPERIENCE_STEP[a], 3)
                         if isinstance(full.get(a), (int, float)) and not isinstance(full.get(a), bool)
                         and a in EXPERIENCE_STEP else full.get(a)) for a in args)
            for run in cand.get("runs", []):
                ok = run_success(record, run)
                if ok is not None:
                    s = stats.setdefault(key, [0, 0])
                    s[0] += ok
                    s[1] += 1
    worked = sorted((k for k, v in stats.items() if v[0]), key=lambda k: (-stats[k][0] / stats[k][1], -stats[k][1]))
    failed = sorted((k for k, v in stats.items() if not v[0] and v[1] >= 2), key=lambda k: -stats[k][1])
    code = lambda k: online_probes.call_code(name, {SUBJECT[name]: subject, **{a: v for a, v in k if v is not None}})
    lines = [f"- worked: {code(k)}: {stats[k][0]} of {stats[k][1]} runs" for k in worked[:good]] + \
        [f"- did not work: {code(k)}: 0 of {stats[k][1]} runs" for k in failed[:bad]]
    return EXPERIENCE.format(skill=name, value=subject, lines="\n".join(lines)) if lines else ""


def ask(messages: list[dict]) -> tuple[str | None, str | None, float]:
    body = {"model": OPTS["teacher_model"], "messages": messages, "max_tokens": OPTS["teacher_max_tokens"]}
    if OPTS["teacher_effort"]:
        body["reasoning_effort"] = OPTS["teacher_effort"]
    t0, error = time.time(), None
    for attempt in range(3):  # transport failures only; an answer, usable or not, is never asked again
        try:
            request = urllib.request.Request(OPTS["teacher_url"], data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with HTTP.open(request, timeout=OPTS["teacher_timeout"]) as reply:
                return json.load(reply)["choices"][0]["message"]["content"], None, round(time.time() - t0, 1)
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}"
        except Exception as exc:
            error = repr(exc)[:500]
        time.sleep(30 * (attempt + 1))
    return None, error, round(time.time() - t0, 1)


def decode(text: str | None):
    if not text:
        return None
    body = text[text.find("{"):text.rfind("}") + 1]
    for attempt in (body, body.replace("true", "True").replace("false", "False").replace("null", "None")):
        try:
            return json.loads(attempt) if attempt is body else ast.literal_eval(attempt)
        except (ValueError, SyntaxError):
            continue
    return None


def proposals(reply: str | None, name: str, kwargs: dict, defaults: dict, seen: list[tuple], n: int
              ) -> tuple[list[dict], list[dict]]:
    """The first n valid, new settings of the reply: the policy's call with the proposed physical arguments (the
    subject is the policy's); and the dropped ones with the reason."""
    parsed = decode(reply)
    calls = parsed.get("calls") if isinstance(parsed, dict) else None
    kept, dropped = [], []
    for raw in calls if isinstance(calls, list) else []:
        args = raw.get("arguments", raw) if isinstance(raw, dict) else None
        if not isinstance(args, dict):
            dropped.append({"raw": raw, "why": "not an argument dict"})
            continue
        kw, why = dict(kwargs), None
        for arg, value in args.items():
            if arg == SUBJECT[name] or arg not in PHYSICAL[name]:
                continue  # the subject stays the policy's; unknown arguments are left out
            bounds = PHYSICAL[name][arg]
            if value is None or (bounds is None and isinstance(value, str)):
                kw[arg] = value
            elif bounds is not None and isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and math.isfinite(value) and bounds[0] <= value <= bounds[1]:
                kw[arg] = int(value) if arg == "grasp" else round(float(value), 3)
            else:
                why = f"{arg}={value!r} is not a valid value"
                break
        key = setting(name, defaults, kw)
        if why is None and key in seen:
            why = "same setting as the policy's or an earlier one"
        if why is not None:
            dropped.append({"raw": raw, "why": why})
            continue
        if len(kept) < n:
            seen.append(key)
            kept.append(kw)
    return kept, dropped


def outcome(record: dict, cand: dict) -> str:
    """What the candidate's first counted run did, in the words of the skills (for REFINE)."""
    follow = followup(record)
    for run in cand["runs"]:
        if run_success(record, run) is None:
            continue
        first, second = run["first"], run.get("followup")
        if first["rc"] != 0:
            return f"failed: {first.get('error') or 'error'}"
        if record["skill"] == "place":
            return (f"ran ({first.get('report') or 'no report'}), but the held object did not end up in or on the "
                    "target")
        if second is not None and second.get("rc") != 0:
            return f"the base got there, then {follow} failed: {second.get('error') or 'error'}"
        if second is not None:
            return f"the base got there and {follow} ran ({second.get('report') or 'no report'}), without success"
        return "did not succeed"
    return "no usable run"


def stashed(api, name: str, kwargs: dict) -> list[tuple[str, dict]]:
    """online_probes.candidates while a round runs: what TeacherProber put there."""
    return list(STASH)


class TeacherProber(online_probes.Prober):
    def __init__(self, args):
        super().__init__(args)
        self.counted_trial, self.counts = None, Counter()

    def chosen(self, name: str) -> bool:
        if self.counted_trial != self.trial:  # a new episode
            self.counted_trial, self.counts = self.trial, Counter()
        if self.counts[name] >= OPTS[f"max_{name}"]:
            return False
        rng = random.Random(f"{self.trial}|{self.blocks}|{self.args.seed}")
        if rng.random() >= (self.args.prob_place if name == "place" else self.args.prob):
            return False
        self.counts[name] += 1
        return True

    def spent(self) -> bool:
        return self.counted_trial == self.trial and all(self.counts[s] >= OPTS[f"max_{s}"]
                                                        for s in ("approach", "pick", "place"))

    def wrap(self, base) -> None:
        """online_probes.Prober.wrap, then: after a step that leaves every budget spent, the trial's step limit is
        the steps taken, so the trial loop ends the episode as out of budget before its next model call."""
        super().wrap(base)
        prober, inner = self, base.step

        @functools.wraps(inner)
        def step(env, action):
            result = inner(env, action)
            low = env.low_level_env
            if not OPTS["keep_going"] and prober.spent() and getattr(low, "trial_step_limit", None) is not None \
                    and low.trial_step_limit > low._step_count:
                low.trial_step_limit = low._step_count
                print(f"TEACHER every probe budget spent after block {prober.blocks}: the episode ends", flush=True)
            return result

        base.step = step

    def teacher(self, env, record_base: dict, question: str, round_name: str, name: str, kwargs: dict,
                defaults: dict, seen: list[tuple], n: int) -> list[dict]:
        """Ask the teacher; its time is probing time (the trial's deadline and alarm move on by it)."""
        from activemoma.llm.client import CALL_LOG

        reply, error, seconds = ask(with_question(CALL_LOG[-1]["messages"], question))
        if getattr(env, "trial_deadline", None) is not None:
            env.trial_deadline += seconds
        remaining = signal.alarm(0)
        if remaining:
            signal.alarm(remaining + int(seconds) + 1)
        kept, dropped = proposals(reply, name, kwargs, defaults, seen, n)
        row = {**record_base, "round": round_name, "model": OPTS["teacher_model"], "effort": OPTS["teacher_effort"],
               "question": question, "reply": reply, "error": error, "seconds": seconds, "proposals": kept,
               "dropped": dropped}
        with open(Path(OPTS["probe_out"]) / "proposals.jsonl", "a") as log:
            log.write(json.dumps(row, default=str) + "\n")
        print(f"TEACHER {round_name} {name}: {len(kept)} proposals, {len(dropped)} dropped, {seconds} s "
              f"{error or ''}", flush=True)
        return kept

    def last_record(self) -> dict:
        lines = (self.out / "probes.jsonl").read_text().splitlines()
        return json.loads(lines[-1])

    def round(self, env, base_step, action: str, name: str, kwargs: dict, cands: list[tuple[str, dict]],
              repeat_share: float | None = None) -> dict:
        STASH[:] = cands
        share = self.args.grid_repeat_share
        if repeat_share is not None:
            self.args.grid_repeat_share = repeat_share
        try:
            super().probe(env, base_step, action, name, kwargs)
        finally:
            self.args.grid_repeat_share = share
            STASH.clear()
        return self.last_record()

    def probe(self, env, base_step, action: str, name: str, kwargs: dict) -> None:
        from activemoma.llm.client import CALL_LOG

        api = next(a for a in env._apis.values() if hasattr(a, "approach"))
        if name == "place" and not getattr(api, "_held", None):  # nothing in the gripper: no setting can work
            self.counts[name] -= 1
            print(f"TEACHER place with an empty gripper at block {self.blocks}: not probed", flush=True)
            return
        defaults = defaults_of(api, name)
        base = {"trial": self.trial, "block": self.blocks, "call_index": len(CALL_LOG) - 1, "skill": name,
                "kwargs": kwargs}
        notes = "" if OPTS["no_memory"] else experience(Path(OPTS["probe_out"]).parent.parent.name, name, kwargs,
                                                        defaults)
        follow = online_probes.follow_up(api, name, kwargs)
        words = {"call": online_probes.call_code(name, kwargs), "success": success_text(name, follow),
                 "subject": SUBJECT[name], "value": kwargs.get(SUBJECT[name]), "args": ARGS[name]}
        seen = [setting(name, defaults, kwargs)]
        proposed = self.teacher(env, base, notes + PROPOSE.format(n=OPTS["proposals"], **words), "propose", name,
                                kwargs, defaults, seen, OPTS["proposals"])
        first = self.round(env, base_step, action, name, kwargs,
                           [("policy", kwargs)] + [("teacher", kw) for kw in proposed])
        records = [first]
        if first.get("dead_end") and OPTS["refine"] > 0:
            tried = "\n".join(f"- {c['code']}: {outcome(first, c)}" for c in first["candidates"])
            more = self.teacher(env, base, notes + REFINE.format(n=OPTS["refine"], tried=tried, **words), "refine",
                                name, kwargs, defaults, seen, OPTS["refine"])
            if more:
                records.append(self.round(env, base_step, action, name, kwargs, [("refine", kw) for kw in more]))
        once = [cand for record in records for cand, rate, runs in candidate_rates(record)
                if cand["label"] in ("teacher", "refine") and runs == 1 and rate > 0]
        if once:
            self.round(env, base_step, action, name, kwargs, [("confirm", c["kwargs"]) for c in once],
                       repeat_share=0.0)


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    ours, rest = argv[:split], argv[split:]
    keep, i = [], 0
    while i < len(ours):  # this wrapper's options; the others go to online_probes.py
        flag = ours[i].lstrip("-").replace("-", "_")
        if flag in ("keep_going", "no_memory"):
            OPTS[flag] = True
            i += 1
            continue
        if flag in OPTS and flag != "probe_out":
            OPTS[flag] = ours[i + 1] if OPTS[flag] is None or isinstance(OPTS[flag], str) else \
                type(OPTS[flag])(ours[i + 1])
            i += 2
            continue
        if flag == "probe_out":
            OPTS["probe_out"] = ours[i + 1]
        keep.append(ours[i])
        i += 1
    assert OPTS["teacher_url"] and OPTS["teacher_model"] and OPTS["probe_out"], \
        "--teacher-url, --teacher-model, --probe-out"
    Path(OPTS["probe_out"]).mkdir(parents=True, exist_ok=True)
    online_probes.candidates = stashed  # Prober.probe looks both up in its module at call time
    online_probes.Prober = TeacherProber
    sys.argv = [sys.argv[0], *keep, *rest]
    online_probes.main()


if __name__ == "__main__":
    main()
