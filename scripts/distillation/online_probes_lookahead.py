#!/usr/bin/env python3
"""Candidates judged by what they lead to: at a decision of the student's episode the teacher proposes other next steps
(any skill, object or room); the student's reply and each proposal run from the saved state, each followed by
--horizon more calls of the student, and a candidate is judged by the score and the failed calls at the end (better()).
Its branch() also runs the continuations of the replan-target collection (giveup_probes.py).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import random
import re
import signal
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import online_probes
import online_probes_teacher
from online_probe_answer import with_question

# chances and spacing set after the smoke test: lower than the first ones, so that a budget of 8 decisions is
# spread over the episode instead of spent in its first calls
OPTS = {"teacher_url": None, "teacher_model": None, "teacher_effort": "medium", "policy_url": None,
        "policy_model": None, "horizon": 5, "proposals": 3, "gap": 3, "p_recovery": 0.6, "p_search": 0.3,
        "p_place": 0.5, "p_carry": 0.4, "probe_out": None, "keep_going": False}
FLAGS = {"keep_going"}
SEARCH = {"search", "find", "go_to"}
PLACE = {"place", "release"}
SEPARATOR = re.compile(r"^\s*=====\s*$", re.M)
PROPOSE = ("Before you act, a question about your next step. Your reply would make this call:\n{call}\n{situation}"
           "Propose {n} other next steps that you expect to get the task further over the next few calls, from where "
           "the robot is now and with what the tools have reported so far: for example search a room not searched yet, "
           "find, approach or pick another object, approach the same one from another stance, or put the held object "
           "somewhere else. Each one is a complete reply in the usual format (Progress, Thought and exactly one "
           "<tool_call>), clearly different from each other and from the call above. Separate the replies with a line "
           "holding only =====, and write nothing else.")
SITUATION = {"recovery": "The call before it failed (its error is above).\n", "search": "",
             "place": "The robot holds {held}.\n", "carry": "The robot holds {held}.\n"}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LAUNCH = {"multi_turn_prompt": None, "history_images": 3, "temperature": 0.0, "max_tokens": 2048}


def signature(code: str | None) -> tuple | None:
    call = online_probes.tool_call(code or "")
    return None if call is None else (call[0], tuple(sorted((k, repr(v)) for k, v in call[1].items())))


def trimmed(reply: str) -> str:
    """A proposal as a reply of the policy's: up to its first tool call's closing tag."""
    end = reply.find("</tool_call>")
    return reply[:end + len("</tool_call>")].strip() if end >= 0 else reply.strip()


def question_sha(messages: list[dict]) -> str:
    text = [m["content"] if isinstance(m["content"], str) else
            [p.get("text") for p in m["content"] if p.get("type") == "text"] for m in messages]
    return hashlib.sha256(json.dumps(text).encode()).hexdigest()


def policy(messages: list[dict]) -> tuple[str | None, str | None, float]:
    """One greedy reply of the policy, the request activemoma.llm.client.query_model sends for a local model."""
    body = {"model": OPTS["policy_model"], "temperature": LAUNCH["temperature"], "max_tokens": LAUNCH["max_tokens"],
            "messages": messages}
    t0, error = time.time(), None
    for attempt in range(3):
        try:
            request = urllib.request.Request(OPTS["policy_url"], data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with HTTP.open(request, timeout=900) as reply:
                return json.load(reply)["choices"][0]["message"]["content"], None, round(time.time() - t0, 1)
        except Exception as exc:
            error = repr(exc)[:500]
            time.sleep(10 * (attempt + 1))
    return None, error, round(time.time() - t0, 1)


def better(a: dict, b: dict) -> bool:
    """Branch summary a did better than b: a higher score after the branch, or the same with fewer failed calls."""
    if a["final_score"] is None or b["final_score"] is None:
        return False
    if a["final_score"] > b["final_score"] + 1e-6:
        return True
    return abs(a["final_score"] - b["final_score"]) <= 1e-6 and a["failed"] < b["failed"]


def mean_branch(branches: list[dict]) -> dict:
    scores = [b["final_score"] for b in branches if b["final_score"] is not None]
    return {"final_score": sum(scores) / len(scores) if scores else None,
            "failed": sum(b["failed"] for b in branches) / max(1, len(branches))}


def restorer(env):
    """online_probes.Prober.probe's snapshot of the current state and its restore protocol (copied, as that method
    keeps them inside); returns restore(), which gives the seconds each part took."""
    import omnigibson as og

    low = env.low_level_env
    holders = [env, low, *env._apis.values()] + ([low.env] if getattr(low, "env", None) is not None else [])
    snap = {"og": copy.deepcopy(og.sim.dump_state(serialized=False)),
            "py": [online_probes.plain_state(o) for o in holders],
            "contacts": copy.deepcopy(og.sim.contact_sensor._pairs),
            "usd": online_probes.scene_transform_state(low),
            "dynamics": online_probes.articulation_dynamics_state(low)}

    def restore() -> dict:
        marks = [("start", time.monotonic())]
        og.sim.load_state(copy.deepcopy(snap["og"]), serialized=False)
        marks.append(("load", time.monotonic()))
        og.sim.stop()
        marks.append(("stop", time.monotonic()))
        online_probes.restore_scene_transforms(og.sim, snap["usd"])
        marks.append(("usd", time.monotonic()))
        og.sim.play()
        marks.append(("play", time.monotonic()))
        og.sim.load_state(copy.deepcopy(snap["og"]), serialized=False)
        for obj, state in zip(holders, snap["py"], strict=True):
            online_probes.set_plain_state(obj, state)
        og.sim.contact_sensor._pairs = copy.deepcopy(snap["contacts"])
        marks.append(("reload", time.monotonic()))
        online_probes.restore_articulation_dynamics(low, snap["dynamics"])
        marks.append(("dynamics", time.monotonic()))
        online_probes.finish_restore(og.sim, low)
        marks.append(("hold", time.monotonic()))
        return {name: round(t - marks[i][1], 2) for i, (name, t) in enumerate(marks[1:])}

    return restore


def run(env, base_step, code: str) -> tuple[dict, tuple[str, str, str | None]]:
    """Execute one block as the trial loop does (render after it); the record, and the stdout, stderr and image the
    next feedback turn is built from."""
    from activemoma.integrations.base_api import TASK_DONE_SENTINEL
    from activemoma.utils.launch_utils import _get_visual_feedback

    low = env.low_level_env
    api = next(a for a in env._apis.values() if hasattr(a, "approach"))
    t1, steps0 = time.time(), low._step_count
    raw = ("", "", None)
    try:
        _, reward, _, _, info = base_step(env, code)
        image, _ = _get_visual_feedback(env)
        stdout, stderr = info.get("stdout", ""), info.get("stderr", "")
        raw = (stdout, stderr, image)
        out = {"rc": info["sandbox_rc"], "score": float(reward), "completed": bool(info.get("task_completed")),
               "done": info["sandbox_rc"] == 0 and TASK_DONE_SENTINEL in stdout,
               "terminated": "terminated episode" in stderr, "error": online_probes.error_line(stderr),
               "report": (stdout.strip().splitlines() or [""])[-1][-300:]}
    except Exception:  # an infrastructure failure, not a skill's: kept apart from the outcomes
        out = {"rc": None, "exception": traceback.format_exc()[-1500:]}
    held = getattr(api, "_held", None)
    out.update(held=held[0] if held else None, steps=low._step_count - steps0, seconds=round(time.time() - t1, 1))
    return out, raw


class LookaheadProber(online_probes.Prober):
    def __init__(self, args):
        super().__init__(args)
        self.last_failed, self.last_point = False, -10 ** 6

    def kind(self, name: str, held: str | None) -> str | None:
        """The decision's kind (KINDS), if it is probed: within --max-points, --gap calls after the last one, at the
        kind's chance; never the first call or done()."""
        if self.points >= self.args.max_points or name == "done" or self.blocks == 0 \
                or self.blocks - self.last_point < OPTS["gap"]:
            return None
        if self.last_failed:
            kind = "recovery"
        elif name in SEARCH:
            kind = "search"
        elif name in PLACE and held:
            kind = "place"
        elif name == "approach" and held:
            kind = "carry"
        else:
            return None
        rng = random.Random(f"{self.trial}|{self.blocks}|{self.args.seed}|lookahead")
        return kind if rng.random() < OPTS[f"p_{kind}"] else None

    def moved(self, env, seconds: float) -> None:
        """Probing time is not the policy's: the trial's deadline and alarm move on by it."""
        if getattr(env, "trial_deadline", None) is not None:
            env.trial_deadline += seconds
        remaining = signal.alarm(0)
        if remaining:
            signal.alarm(remaining + int(seconds) + 1)

    def propose(self, env, base: dict, messages: list[dict], code: str, kind: str, held: str | None) -> list[str]:
        question = PROPOSE.format(call=code.strip().splitlines()[-1], n=OPTS["proposals"],
                                  situation=SITUATION[kind].format(held=held))
        text, error, seconds = online_probes_teacher.ask(with_question(messages, question))
        self.moved(env, seconds)
        kept, dropped, seen = [], [], {signature(code)}
        from activemoma.utils.launch_utils import _extract_code

        for part in SEPARATOR.split(text or ""):
            part = trimmed(part)
            if not part:
                continue
            blocks = _extract_code(part, require_tool_call=True)
            sig = signature(blocks[0] if blocks else None)
            if sig is None:
                dropped.append({"reply": part, "why": "no valid tool call"})
            elif sig in seen:
                dropped.append({"reply": part, "why": "same call as the policy's or an earlier proposal"})
            elif len(kept) < OPTS["proposals"]:
                seen.add(sig)
                kept.append(part)
        with open(Path(OPTS["probe_out"]) / "proposals.jsonl", "a") as log:
            log.write(json.dumps({**base, "model": OPTS["teacher_model"], "effort": OPTS["teacher_effort"],
                                  "question": question, "reply": text, "error": error, "seconds": seconds,
                                  "kept": kept, "dropped": dropped}, default=str) + "\n")
        print(f"LOOKAHEAD teacher {kind}: {len(kept)} proposals, {len(dropped)} dropped, {seconds} s {error or ''}",
              flush=True)
        return kept

    def branch(self, env, base_step, messages: list[dict], reply: str) -> dict:
        """The reply executed, then --horizon more calls of the policy, as the trial loop would make them."""
        from activemoma.utils.launch_utils import _build_chat_feedback_turn, _extract_code, keep_last_images
        from activemoma.utils.tool_calls import TOOL_CALL_CLOSING

        conversation = messages + [{"role": "assistant", "content": reply}]
        steps, t0 = [], time.time()
        for j in range(OPTS["horizon"] + 1):
            blocks = _extract_code(reply, require_tool_call=True)
            code = blocks[0] if blocks else None
            if code is None:
                steps.append({"reply": reply if j else None, "code": None, "rc": None, "error": "no code"})
                break
            out, (stdout, stderr, image) = run(env, base_step, code)
            steps.append({"reply": reply if j else None, "code": code, **out})
            if out["rc"] is None or out.get("completed") or out.get("done") or out.get("terminated") \
                    or j == OPTS["horizon"]:
                break
            feedback = _build_chat_feedback_turn(
                LAUNCH["multi_turn_prompt"].format(executed_code=code, console_stdout=stdout, console_stderr=stderr),
                image, None, closing=TOOL_CALL_CLOSING)
            prompt = keep_last_images(conversation + [feedback], LAUNCH["history_images"])
            reply, error, _ = policy(prompt)
            if reply is None:
                steps.append({"reply": None, "code": None, "rc": None, "error": f"policy: {error}"})
                break
            conversation = prompt + [{"role": "assistant", "content": reply}]
        scores = [s["score"] for s in steps if s.get("score") is not None]
        return {"steps": steps, "final_score": scores[-1] if scores else None,
                "failed": sum(1 for s in steps if s.get("rc") not in (0, None)),
                "infrastructure": any(s.get("rc") is None for s in steps), "seconds": round(time.time() - t0, 1)}

    def lookahead(self, env, base_step, action: str, name: str, kwargs: dict, kind: str, held: str | None) -> None:
        from activemoma.llm.client import CALL_LOG

        low = env.low_level_env
        t0 = time.time()
        decision = CALL_LOG[-1]
        messages, reply0 = decision["messages"], decision.get("content") or ""
        base = {"trial": self.trial, "block": self.blocks, "call_index": len(CALL_LOG) - 1, "kind": kind,
                "skill": name, "kwargs": kwargs}
        proposals = self.propose(env, base, messages, action, kind, held)
        if not proposals:  # nothing to compare with: not counted, the episode goes on
            return
        restore = restorer(env)

        def branch(reply: str) -> dict:
            restore_s = restore()
            if getattr(low, "trial_step_limit", None) is not None:
                low.trial_step_limit = 10 ** 9  # the branch is not the policy's budget; the last restore resets it
            return {**self.branch(env, base_step, messages, reply), "restore_s": restore_s}

        rows = [{"label": "policy", "reply": reply0, "branches": [branch(reply0)]}]
        for reply in proposals:
            rows.append({"label": "teacher", "reply": reply, "branches": [branch(reply)]})
        valid = [r for r in rows[1:] if not r["branches"][0]["infrastructure"]]
        best = None
        for row in valid:
            if best is None or better(row["branches"][0], best["branches"][0]):
                best = row
        confirmed = False
        if best is not None and not rows[0]["branches"][0]["infrastructure"] \
                and better(best["branches"][0], rows[0]["branches"][0]):
            rows[0]["branches"].append(branch(reply0))
            best["branches"].append(branch(best["reply"]))
            confirmed = True
        final_restore_s = restore()
        elapsed = time.time() - t0
        self.moved(env, elapsed)
        for row in rows:
            row["summary"] = mean_branch(row["branches"])
        record = {**base, "question_sha256": question_sha(messages), "score_before": self.last_score,
                  "held_before": held, "horizon": OPTS["horizon"], "candidates": rows, "confirmed": confirmed,
                  "final_restore_s": final_restore_s, "protocol": online_probes.PROTOCOL, **self.receipts,
                  "seconds": round(elapsed, 1)}
        with open(self.out / "lookahead.jsonl", "a") as log:
            log.write(json.dumps(record, default=str) + "\n")
        self.points += 1
        self.last_point = self.blocks
        print(f"LOOKAHEAD {self.blocks} {kind} {name}: " + " | ".join(
            f"{r['label']} {r['summary']['final_score']} ({r['summary']['failed']:.1f} failed)" for r in rows)
              + f" {round(elapsed)} s", flush=True)

    def wrap(self, base) -> None:
        prober, step0, reset0 = self, base.step, base.reset

        @functools.wraps(reset0)
        def reset(env, *a, **kw):
            options = kw.get("options") or {}
            prober.trial, prober.points, prober.blocks, prober.last_score = options.get("trial"), 0, 0, 0.0
            prober.last_failed, prober.last_point = False, -10 ** 6
            return reset0(env, *a, **kw)

        @functools.wraps(step0)
        def step(env, action):
            if not prober.installed:
                prober.install(env)
            call = online_probes.tool_call(action)
            if call:
                api = next(a for a in env._apis.values() if hasattr(a, "approach"))
                held = api._held[0] if getattr(api, "_held", None) else None
                kind = prober.kind(call[0], held)
                if kind:
                    try:
                        prober.lookahead(env, step0, action, call[0], call[1], kind, held)
                    except Exception:  # a broken probe leaves the simulator in an unknown state: record, end
                        with open(prober.out / "probe_errors.log", "a") as log:
                            log.write(f"trial {prober.trial} block {prober.blocks}\n{traceback.format_exc()}\n")
                        raise
            result = step0(env, action)
            prober.blocks += 1
            prober.last_score = float(result[1])
            prober.last_failed = bool((result[4].get("stderr") or "").strip())
            low = env.low_level_env
            if not OPTS["keep_going"] and prober.points >= prober.args.max_points \
                    and getattr(low, "trial_step_limit", None) is not None and low.trial_step_limit > low._step_count:
                low.trial_step_limit = low._step_count
                print(f"LOOKAHEAD all {prober.points} decisions probed after block {prober.blocks}: the episode ends",
                      flush=True)
            return result

        base.reset, base.step = reset, step


def launch_settings(rest: list[str]) -> None:
    """The trial's feedback template, image pruning and sampling, from the launch arguments and the config."""
    import yaml

    value = lambda flag, default: rest[rest.index(flag) + 1] if flag in rest else default
    LAUNCH["temperature"] = float(value("--temperature", 0.0))
    LAUNCH["max_tokens"] = int(value("--max-tokens", 2048))
    config = yaml.safe_load(Path(value("--config-path", "")).read_text())

    def find(node, key):
        if isinstance(node, dict):
            if key in node:
                return node[key]
            for v in node.values():
                if (found := find(v, key)) is not None:
                    return found
        return None

    LAUNCH["multi_turn_prompt"] = find(config, "multi_turn_prompt")
    LAUNCH["history_images"] = int(config.get("history_images") or 3)
    assert LAUNCH["multi_turn_prompt"] and config.get("chat_history") and config.get("reply_format") == "tool_call", \
        "a tool-call config with chat history"


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    ours, rest = argv[:split], argv[split:]
    keep, i = [], 0
    while i < len(ours):  # this wrapper's options; the others go to online_probes.py
        flag = ours[i].lstrip("-").replace("-", "_")
        if flag in FLAGS:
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
    assert OPTS["teacher_url"] and OPTS["teacher_model"] and OPTS["policy_url"] and OPTS["policy_model"] \
        and OPTS["probe_out"], "--teacher-url, --teacher-model, --policy-url, --policy-model, --probe-out"
    for key in ("teacher_url", "teacher_model", "teacher_effort"):
        online_probes_teacher.OPTS[key] = OPTS[key]
    launch_settings(rest[1:])
    Path(OPTS["probe_out"]).mkdir(parents=True, exist_ok=True)
    online_probes.Prober = LookaheadProber  # online_probes.main looks it up in its module at call time
    sys.argv = [sys.argv[0], *keep, *rest]
    online_probes.main()


if __name__ == "__main__":
    main()
