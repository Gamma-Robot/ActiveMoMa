#!/usr/bin/env python3
"""The teacher-proposal probes of online_probes_teacher.py with the student's own samples as a second source of
candidates (--samples replies at --sample-temperature, from --sample-url: scripts/serving/hf_server_sample.py), the teacher
checked before an episode starts (teacher_health.py) and its errors bounded (--max-teacher-errors). The collection of
failure states takes its sampling and its handling of the teacher from here.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import online_probes  # noqa: E402
import online_probes_teacher as r1  # noqa: E402
import teacher_health  # noqa: E402
from online_probe_answer import candidate_rates, followup, run_success, with_question  # noqa: E402
from probe_answer import SUCCESS  # noqa: E402

# scripts/v3c_data.py's corrected wording: a place counts when the task's score rises, an approach judged by itself
# when the call returns without an error (online_probe_answer.run_success), and where each task needs its objects
NEW_PLACE = "the release raises the task's score (the held object ends up where the task needs it: {end})"
NEW_APPROACH = "the approach call returns without an error (the base gets to a stance near the object)"
NEW_APPROACH_PICK = "the approach call returns without an error and then {follow} leaves the object held in the gripper"
TASK_END = {"mousetraps": "on the floor next to or under the sink", "eggs": "on the lawn next to the tree",
            "shoes": "touching the target and off the floor", "three_cans": "inside the trash can",
            "soda": "inside the trash can"}
OPTS = r1.OPTS  # one dict: TeacherProber's methods read the budgets from it
OPTS.update({"task": None, "samples": 3, "sample_temperature": 1.0, "sample_top_p": 1.0, "sample_max_tokens": 2048,
             "sample_url": None, "policy_model": None, "max_teacher_errors": 3, "teacher_wait": 600.0,
             "no_memory": True})
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def success_r2(task: str, name: str, follow: str | None) -> str:
    if name == "place":
        return NEW_PLACE.format(end=TASK_END[task])
    if name == "approach" and follow and "pick(" in follow:
        return NEW_APPROACH_PICK.format(follow=follow)
    if name == "approach":
        return NEW_APPROACH
    return SUCCESS[name]


def outcome(record: dict, cand: dict) -> str:
    """What the candidate's first counted run did, in the words of the skills (for REFINE); r1.outcome with the
    corrected wording for a place."""
    if record["skill"] != "place":
        return r1.outcome(record, cand)
    for run in cand["runs"]:
        if run_success(record, run) is None:
            continue
        first = run["first"]
        if first["rc"] != 0:
            return f"failed: {first.get('error') or 'error'}"
        return f"ran ({first.get('report') or 'no report'}), but the release did not raise the task's score"
    return "no usable run"


def ask(messages: list[dict]) -> tuple[str | None, str | None, float, dict]:
    """r1.ask, also returning what the endpoint said about the answer (effort sent, usage with reasoning tokens)."""
    body = {"model": OPTS["teacher_model"], "messages": messages, "max_tokens": OPTS["teacher_max_tokens"]}
    if OPTS["teacher_effort"]:
        body["reasoning_effort"] = OPTS["teacher_effort"]
    meta = {"effort_sent": body.get("reasoning_effort")}
    t0, error = time.time(), None
    for attempt in range(3):  # transport failures only; an answer, usable or not, is never asked again
        try:
            request = urllib.request.Request(OPTS["teacher_url"], data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with HTTP.open(request, timeout=OPTS["teacher_timeout"]) as reply:
                data = json.load(reply)
            meta.update(usage=data.get("usage"), response_model=data.get("model"), response_id=data.get("id"))
            return data["choices"][0]["message"]["content"], None, round(time.time() - t0, 1), meta
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}"
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)[:500]
        time.sleep(30 * (attempt + 1))
    return None, error, round(time.time() - t0, 1), meta


def call_of(text: str | None) -> dict | None:
    """The tool call of a reply (scripts/v3c_data.py call_of)."""
    start = (text or "").find("<tool_call>")
    if start < 0:
        return None
    try:
        call, _ = json.JSONDecoder().raw_decode(text[start + len("<tool_call>"):].lstrip())
    except ValueError:
        return None
    return call if isinstance(call, dict) else None


def sample_call(reply: str | None, name: str, kwargs: dict, params: set[str]) -> tuple[dict | None, str]:
    """A sample's arguments if it calls this skill on this object or target with the skill's argument names, else
    (None, why not)."""
    call = call_of(reply)
    if call is None:
        return None, "no tool call"
    if call.get("name") != name:
        return None, f"other skill ({call.get('name')})"
    args = call.get("arguments")
    if not isinstance(args, dict):
        return None, "arguments are not a dict"
    subject = r1.SUBJECT[name]
    if args.get(subject) != kwargs.get(subject):
        return None, f"other {subject} ({args.get(subject)!r})"
    unknown = sorted(a for a in args if a not in params)
    if unknown:
        return None, f"arguments the skill does not take: {unknown}"
    return dict(args), ""


def sample(messages: list[dict], seed: int) -> tuple[str | None, str | None, float]:
    """One sampled reply of the policy to its own prompt."""
    body = {"model": OPTS["policy_model"], "messages": messages, "temperature": OPTS["sample_temperature"],
            "top_p": OPTS["sample_top_p"], "max_tokens": OPTS["sample_max_tokens"], "seed": seed}
    t0, error = time.time(), None
    for attempt in range(2):
        try:
            request = urllib.request.Request(OPTS["sample_url"], data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with HTTP.open(request, timeout=600) as reply:
                return json.load(reply)["choices"][0]["message"]["content"], None, round(time.time() - t0, 1)
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}"
            if exc.code == 400:  # a request the server refuses: asking again gives the same
                break
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)[:500]
        time.sleep(10 * (attempt + 1))
    return None, error, round(time.time() - t0, 1)


def move_deadline(env, seconds: float) -> None:
    """Probing time is not the policy's: the trial's deadline and alarm move on by it (as online_probes.py does)."""
    if getattr(env, "trial_deadline", None) is not None:
        env.trial_deadline += seconds
    remaining = signal.alarm(0)
    if remaining:
        signal.alarm(remaining + int(seconds) + 1)


class Round2Prober(r1.TeacherProber):
    def __init__(self, args):
        super().__init__(args)
        self.errors = 0  # teacher errors in a row

    def teacher(self, env, record_base: dict, question: str, round_name: str, name: str, kwargs: dict,
                defaults: dict, seen: list[tuple], n: int) -> tuple[list[dict], str | None]:
        """Ask the teacher; (the proposals kept, the transport error if it never answered)."""
        from activemoma.llm.client import CALL_LOG

        reply, error, seconds, meta = ask(with_question(CALL_LOG[-1]["messages"], question))
        move_deadline(env, seconds)
        kept, dropped = r1.proposals(reply, name, kwargs, defaults, seen, n) if error is None else ([], [])
        row = {**record_base, "round": round_name, "model": OPTS["teacher_model"], "url": OPTS["teacher_url"],
               "effort": OPTS["teacher_effort"], **meta, "question": question, "reply": reply, "error": error,
               "seconds": seconds, "proposals": kept, "dropped": dropped}
        with open(Path(OPTS["probe_out"]) / "proposals.jsonl", "a") as log:
            log.write(json.dumps(row, default=str) + "\n")
        reasoning = ((meta.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        print(f"TEACHER {round_name} {name}: {len(kept)} proposals, {len(dropped)} dropped, {seconds} s, "
              f"reasoning tokens {reasoning} {error or ''}", flush=True)
        return kept, error

    def answered(self, error: str | None) -> None:
        """Count teacher errors in a row; at --max-teacher-errors the episode ends with an error."""
        if error is None:
            self.errors = 0
            return
        self.errors += 1
        if self.errors >= OPTS["max_teacher_errors"]:
            (Path(OPTS["probe_out"]) / "teacher_failed.json").write_text(json.dumps(
                {"utc": datetime.now(timezone.utc).isoformat(), "trial": self.trial, "block": self.blocks,
                 "errors_in_a_row": self.errors, "last_error": error}) + "\n")
            raise RuntimeError(f"TEACHER failed {self.errors} times in a row (last: {error}); the episode ends")

    def samples(self, env, record_base: dict, name: str, kwargs: dict, defaults: dict,
                known: dict[tuple, str]) -> list[dict]:
        """--samples sampled replies of the policy to the decision's prompt; returns the new settings of this call,
        each to be run once (known: setting -> the label of the candidate that has it, extended here)."""
        from activemoma.llm.client import CALL_LOG

        api = next(a for a in env._apis.values() if hasattr(a, "approach"))
        params = set(inspect.signature(getattr(api, name)).parameters)
        messages = CALL_LOG[-1]["messages"]
        rows, new, t0 = [], [], time.time()
        for k in range(OPTS["samples"]):
            seed = int(hashlib.sha256(f"{self.trial}|{self.blocks}|{k}|{self.args.seed}".encode()).hexdigest()[:8], 16)
            reply, error, seconds = sample(messages, seed)
            call, why = (None, "no reply") if reply is None else sample_call(reply, name, kwargs, params)
            if call is not None:
                key = r1.setting(name, defaults, call)
                if key in known:
                    why = f"same setting as {known[key]}"
                else:
                    known[key], why = f"student_sample {k}", "run"
                    new.append(call)
            rows.append({"k": k, "seed": seed, "reply": reply, "error": error, "seconds": seconds, "call": call,
                         "why": why})
        move_deadline(env, time.time() - t0)
        row = {**record_base, "round": "sample", "model": OPTS["policy_model"], "url": OPTS["sample_url"],
               "temperature": OPTS["sample_temperature"], "top_p": OPTS["sample_top_p"], "top_k": None,
               "samples": rows, "run": len(new)}
        with open(Path(OPTS["probe_out"]) / "samples.jsonl", "a") as log:
            log.write(json.dumps(row, default=str) + "\n")
        print(f"SAMPLES {name}: {len(new)} new of {len(rows)} ({', '.join(r['why'] for r in rows)})", flush=True)
        return new

    def probe(self, env, base_step, action: str, name: str, kwargs: dict) -> None:
        from activemoma.llm.client import CALL_LOG

        api = next(a for a in env._apis.values() if hasattr(a, "approach"))
        held = getattr(api, "_held", None)
        if name == "place" and not held:  # nothing in the gripper: no setting can work
            self.counts[name] -= 1
            print(f"TEACHER place with an empty gripper at block {self.blocks}: not probed", flush=True)
            return
        if name == "approach" and held:  # judged by a default place, which the data builder drops (review B4)
            self.counts[name] -= 1
            print(f"TEACHER approach while holding {held[0]!r} at block {self.blocks}: not probed", flush=True)
            return
        defaults = r1.defaults_of(api, name)
        base = {"trial": self.trial, "block": self.blocks, "call_index": len(CALL_LOG) - 1, "skill": name,
                "kwargs": kwargs}
        follow = online_probes.follow_up(api, name, kwargs)
        words = {"call": online_probes.call_code(name, kwargs), "success": success_r2(OPTS["task"], name, follow),
                 "subject": r1.SUBJECT[name], "value": kwargs.get(r1.SUBJECT[name]), "args": r1.ARGS[name]}
        seen = [r1.setting(name, defaults, kwargs)]
        proposed, error = self.teacher(env, base, r1.PROPOSE.format(n=OPTS["proposals"], **words), "propose", name,
                                       kwargs, defaults, seen, OPTS["proposals"])
        if error is not None:  # no proposals: nothing to compare, the budget comes back
            self.counts[name] -= 1
            print(f"TEACHER no answer at block {self.blocks}: not probed ({self.errors + 1} in a row)", flush=True)
            self.answered(error)
            return
        self.answered(None)
        first = self.round(env, base_step, action, name, kwargs,
                           [("policy", kwargs)] + [("teacher", kw) for kw in proposed])
        records = [first]
        if OPTS["samples"] > 0:
            known: dict[tuple, str] = {}
            for cand in first["candidates"]:
                known.setdefault(r1.setting(name, defaults, cand["kwargs"]), cand["label"])
            new = self.samples(env, base, name, kwargs, defaults, known)
            if new:
                self.round(env, base_step, action, name, kwargs, [("student_sample", kw) for kw in new],
                           repeat_share=0.0)
        if first.get("dead_end") and OPTS["refine"] > 0:
            tried = "\n".join(f"- {c['code']}: {outcome(first, c)}" for c in first["candidates"])
            more, error = self.teacher(env, base, REFINE_R2.format(n=OPTS["refine"], tried=tried, **words), "refine",
                                       name, kwargs, defaults, seen, OPTS["refine"])
            self.answered(error)
            if more:
                records.append(self.round(env, base_step, action, name, kwargs, [("refine", kw) for kw in more]))
        once = [cand for record in records for cand, rate, runs in candidate_rates(record)
                if cand["label"] in ("teacher", "refine") and runs == 1 and rate > 0]
        if once:
            self.round(env, base_step, action, name, kwargs, [("confirm", c["kwargs"]) for c in once],
                       repeat_share=0.0)


REFINE_R2 = r1.REFINE  # same question; its tried lines use outcome() above


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    ours, rest = argv[:split], argv[split:]
    keep, i = [], 0
    while i < len(ours):  # this wrapper's options; the others go to online_probes.py
        flag = ours[i].lstrip("-").replace("-", "_")
        if flag in ("keep_going", "no_memory"):  # round 2 has no memory: --no-memory changes nothing
            OPTS[flag] = True
            i += 1
            continue
        if flag == "sim_marker":  # for the CPU and GPU pickers' SIM_MARKERS only
            i += 2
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
    assert OPTS["task"] in TASK_END, f"--task one of {sorted(TASK_END)}"
    model = rest[rest.index("--model") + 1]
    OPTS["policy_model"] = OPTS["policy_model"] or model
    assert OPTS["policy_model"] == model, "the samples come from the policy itself"
    OPTS["sample_url"] = OPTS["sample_url"] or rest[rest.index("--server-url") + 1]
    out = Path(OPTS["probe_out"])
    out.mkdir(parents=True, exist_ok=True)
    ok, why, said = teacher_health.wait(OPTS["teacher_url"], OPTS["teacher_model"], OPTS["teacher_wait"])
    sampling = None
    if OPTS["samples"] > 0:
        base = OPTS["sample_url"].rsplit("/v1/chat/completions", 1)[0]
        try:
            with HTTP.open(base + "/health", timeout=10) as reply:
                sampling = json.load(reply)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            sampling = {"error": repr(exc)[:300]}
    (out / "teacher_endpoint.json").write_text(json.dumps(
        {"utc": datetime.now(timezone.utc).isoformat(), "url": OPTS["teacher_url"], "model": OPTS["teacher_model"],
         "effort_sent": OPTS["teacher_effort"], "answers": ok, "why": why, "said": said,
         "sample_url": OPTS["sample_url"], "sample_server": sampling}, default=str) + "\n")
    if not ok:
        print(f"TEACHER not answering after {OPTS['teacher_wait']:.0f} s ({why}): the episode does not start",
              flush=True)
        sys.exit(3)
    if OPTS["samples"] > 0 and not (sampling or {}).get("sampling"):
        print(f"the student server at {OPTS['sample_url']} does not sample ({sampling}): the episode does not start",
              flush=True)
        sys.exit(3)
    online_probes.candidates = r1.stashed  # Prober.probe looks both up in its module at call time
    online_probes.Prober = Round2Prober
    sys.argv = [sys.argv[0], *keep, *rest]
    online_probes.main()


if __name__ == "__main__":
    main()
