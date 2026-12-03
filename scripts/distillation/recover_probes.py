#!/usr/bin/env python3
"""Verified recovery at the student's own failure states. The student drives an episode through the harness and its
restore protocol (online_probes.py). A failure state is the student's next decision after a skill call failed
physically (recover_common.classify: the base could not reach a stance, the object out of view or out of reach, no
executable grasp, the target not in view or not detected, ...). There, before the student's own call runs:
  1. the teacher sees exactly the student's input and proposes, ranked, up to three retries (the same target with
     other parameters, another side or support) and one replan (recover_common.QUESTION);
  2. the student samples --samples replies to the same input;
  3. the state is saved, and the retries run from it, each after a restore, at most --max-runs: the student's own call,
     the teacher's retries, the student's samples, then a grid over the skill's parameters; a replan is kept, not run;
  4. the state is restored once more and the episode goes on with the student's own call.
Every restore is checked against the saved state; a difference voids the episode (void.json). The time the probes take
is not the student's. At most --max-points failure states per episode, --gap calls apart. Records (one per failure
state: the context, every candidate and its outcome) go to --probe-out/recover.jsonl, for build_recover_data.py.

    scripts/distillation/run_recover.sh <gpu> <log> --mode collect --task eggs --teacher-url <teacher endpoint> \\
        --teacher-model gpt-6-astra --runtime . --probe-out <root>/probes --max-points 8 \\
        --sam3-url <url> --graspnet-url <url> -- --config-path <training instance config> --model <student> \\
        --server-url <student server> --temperature 0 --max-tokens 2048 --record-video False --output-dir <root>/episode
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import signal
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # online_probes and its helpers
sys.path.insert(0, str(HERE.parent / "distillation"))  # round 2's teacher and sampling calls, teacher_health
sys.path.insert(0, str(HERE))

import online_probes  # noqa: E402
import online_probes_round2 as r2  # noqa: E402
import online_probes_teacher as r1  # noqa: E402
import recover_common as rc  # noqa: E402
import teacher_health  # noqa: E402
from online_probe_answer import with_question  # noqa: E402
from online_probes_lookahead import question_sha  # noqa: E402

OPTS = {"mode": "collect", "task": None, "teacher_url": None, "teacher_model": None, "teacher_effort": "medium",
        "teacher_max_tokens": 20480, "teacher_timeout": 900.0, "teacher_wait": 600.0, "max_teacher_errors": 3,
        "max_teacher_fixes": 3, "gap": 2, "max_grid": 8, "max_runs": 10, "samples": 4,
        "sample_temperature": 1.0, "sample_top_p": 1.0, "sample_max_tokens": 2048, "sample_url": None, "policy_model": None,
        "keep_going": False, "render_check": "tolerance", "probe_out": None, "output_dir": None}
FLAGS = {"keep_going"}
SHARED = ("teacher_url", "teacher_model", "teacher_effort", "teacher_max_tokens", "teacher_timeout", "policy_model",
          "sample_temperature", "sample_top_p", "sample_max_tokens", "sample_url")  # read by round 2's ask and sample
LIVE_KEYS = ("trial_deadline",)  # env attributes the restores keep: the deadline moves on by the probing time
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Void(RuntimeError):
    """A restored state differs from the saved one: the episode ends and is void."""

    def __init__(self, stage: str, diffs: list[str], fidelity: dict):
        super().__init__(f"restore before {stage} differs from the saved state: {'; '.join(diffs[:6])}")
        self.stage, self.diffs, self.fidelity = stage, diffs, fidelity


class TeacherFailed(RuntimeError):
    """The teacher did not answer --max-teacher-errors times in a row (round 2's rule)."""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def skill_api(env):
    return next(a for a in env._apis.values() if hasattr(a, "approach"))


# ---------------------------------------------------------------- the simulator side

class SimOps:
    """Saving and restoring the state (online_probes.py's protocol, as online_probes_lookahead.restorer copies it),
    reading what the fidelity check compares, and executing one block as the trial loop does. The fake-env tests
    replace this class."""

    def snapshot(self, env) -> dict:
        import omnigibson as og

        low = env.low_level_env
        holders = [env, low, *env._apis.values()] + ([low.env] if getattr(low, "env", None) is not None else [])
        return {"holders": holders, "og": copy.deepcopy(og.sim.dump_state(serialized=False)),
                "py": [online_probes.plain_state(o) for o in holders],
                "contacts": copy.deepcopy(og.sim.contact_sensor._pairs),
                "usd": online_probes.scene_transform_state(low),
                "dynamics": online_probes.articulation_dynamics_state(low)}

    def restore(self, env, snap: dict) -> dict:
        """online_probes.Prober.probe's restore(); returns the seconds each part took."""
        import omnigibson as og

        low = env.low_level_env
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
        for obj, state in zip(snap["holders"], snap["py"], strict=True):
            online_probes.set_plain_state(obj, state)
        og.sim.contact_sensor._pairs = copy.deepcopy(snap["contacts"])
        marks.append(("reload", time.monotonic()))
        online_probes.restore_articulation_dynamics(low, snap["dynamics"])
        marks.append(("dynamics", time.monotonic()))
        online_probes.finish_restore(og.sim, low)
        marks.append(("hold", time.monotonic()))
        return {name: round(t - marks[i][1], 2) for i, (name, t) in enumerate(marks[1:])}

    def measure(self, env, api, reward: bool) -> tuple[dict, object]:
        """What recover_common.compare checks, and the camera image. Pure reads first, then the image (the trial
        loop's render: the cached observation at S1), then, only with `reward`, the task's score: compute_reward
        wakes the task's objects and steps physics twice for their contacts (r1pro_b1k._refresh_contacts), so it
        comes last and is done after every restore alike, before every execution, the policy's own call included."""
        import numpy as np

        low = env.low_level_env
        robot = low.robot

        def flat(x) -> list[float]:
            x = x.detach().cpu().numpy() if hasattr(x, "detach") else x
            return [round(float(v), 9) for v in np.asarray(x, dtype=float).ravel()]

        def read(fn):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - recorded; compare() treats it as unreadable
                return {"error": repr(exc)[:200]}

        def base():
            pos, quat = robot.get_position_orientation()
            return {"pos": flat(pos), "quat": flat(quat)}

        def held():
            obj = low.controller._get_obj_in_hand()
            if obj is None:
                return None
            pos, quat = obj.get_position_orientation()
            hand_pos, hand_quat = robot.get_eef_pose(arm=robot.arm_names[0])
            return {"name": obj.name, **rc.relative_pose(flat(hand_pos), flat(hand_quat), flat(pos), flat(quat))}

        def objects():
            out = {}
            for key, entity in low.env.task.object_scope.items():
                if entity is None or getattr(entity, "is_system", False) or not getattr(entity, "exists", True) \
                        or getattr(entity, "wrapped_obj", entity) is robot:
                    continue
                try:
                    pos, quat = entity.get_position_orientation()
                    # the scene object's name, as held() records the object in the hand: lets compare and drift
                    # leave the held object out of the world-frame check (recover_common.held_entries)
                    name = getattr(getattr(entity, "wrapped_obj", entity), "name", None)
                    out[key] = {"name": name if isinstance(name, str) else None, "pos": flat(pos), "quat": flat(quat)}
                except Exception as exc:  # noqa: BLE001
                    out[key] = {"error": repr(exc)[:120]}
            return out

        m = {"base": read(base), "joints": read(lambda: flat(low.get_joint_positions())), "held": read(held),
             "objects": read(objects), "memory": {k: rc.digest(getattr(api, k, None)) for k in rc.MEMORY_KEYS},
             "steps": {"low": int(low._step_count), "env": int(getattr(env, "_step_count", 0))}}
        image = None
        try:
            image = np.asarray(env.render())
            m["render"] = {"sha": hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest(),
                           "shape": list(image.shape)}
        except Exception as exc:  # noqa: BLE001
            m["render"] = {"error": repr(exc)[:200]}
        m["score"] = float(env.compute_reward()) if reward else None
        return m, image

    def image_diff(self, a, b) -> dict:
        return rc.image_diff(a, b)

    def run(self, env, base_step, code: str) -> dict:
        """online_probes.Prober.probe's run(): the block through the env's own step, the trial loop's render after
        it, and the outcome; an infrastructure failure is kept apart (rc None). The trial's time limit is not a
        candidate's outcome: it ends the trial."""
        from activemoma.utils.launch_utils import _get_visual_feedback

        low = env.low_level_env
        api = skill_api(env)
        t1, steps0 = time.time(), low._step_count
        try:
            _, reward, _, _, info = base_step(env, code)
            _get_visual_feedback(env)
            out = {"rc": info["sandbox_rc"], "score": float(reward), "completed": bool(info.get("task_completed")),
                   "error": online_probes.error_line(info.get("stderr", "")),
                   "report": (info.get("stdout", "").strip().splitlines() or [""])[-1][-300:]}
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "TrialTimeoutError":
                raise
            out = {"rc": None, "exception": traceback.format_exc()[-1500:]}
        held = getattr(api, "_held", None)
        out.update(held=held[0] if held else None, steps=low._step_count - steps0, seconds=round(time.time() - t1, 1))
        return out


# ---------------------------------------------------------------- the probe hook

class RecoverProber(online_probes.Prober):
    def __init__(self, args, sim: SimOps | None = None):
        super().__init__(args)
        self.sim = sim or SimOps()
        self.errors = 0  # teacher errors in a row
        self.current: dict | None = None  # the record being made, for a void
        self.new_episode(None)

    def new_episode(self, trial) -> None:
        self.trial, self.points, self.blocks, self.last_score = trial, 0, 0, 0.0
        self.prev: dict | None = None  # the last call: what it was and how it ended
        self.last_point = -10 ** 6
        self.approaches: dict[str, dict] = {}  # the policy's last approach per object, and its report
        self.approach_reports: dict[str, str] = {}
        self.shifted = 0.0

    # -- records

    def write(self, name: str, row: dict) -> None:
        with open(self.out / name, "a") as log:
            log.write(json.dumps(row, default=str) + "\n")

    def log_trigger(self, trig: dict, probed: bool, why: str | None) -> None:
        self.write("triggers.jsonl", {"utc": now_utc(), "trial": self.trial, "block": self.blocks,
                                      "call_index": trig["call_index"], "skill": trig["skill"], "kind": trig["kind"],
                                      "subject": trig["subject"], "message": trig["message"], "probed": probed,
                                      "why_not": why})

    def moved(self, env, seconds: float) -> None:
        """Probing time is not the policy's: the trial's deadline and alarm move on by it."""
        self.shifted += seconds
        if getattr(env, "trial_deadline", None) is not None:
            env.trial_deadline += seconds
        remaining = signal.alarm(0)
        if remaining:
            signal.alarm(remaining + int(seconds) + 1)

    def answered(self, error: str | None) -> None:
        """Teacher errors in a row; at --max-teacher-errors the episode ends with an error (round 2's rule)."""
        if error is None:
            self.errors = 0
            return
        self.errors += 1
        if self.errors >= OPTS["max_teacher_errors"]:
            (self.out / "teacher_failed.json").write_text(json.dumps(
                {"utc": now_utc(), "trial": self.trial, "block": self.blocks, "errors_in_a_row": self.errors,
                 "last_error": error}) + "\n")
            raise TeacherFailed(f"TEACHER failed {self.errors} times in a row (last: {error}); the episode ends")

    def write_void(self, stage: str, diffs: list[str], fidelity: dict | None, error: str | None = None) -> None:
        (self.out / "void.json").write_text(json.dumps(
            {"utc": now_utc(), "trial": self.trial, "block": self.blocks, "stage": stage, "diffs": diffs,
             "fidelity": fidelity, "error": error}, default=str) + "\n")
        if self.current is not None:
            self.write("recover.jsonl", {**self.current, "void": True, "void_stage": stage, "void_diffs": diffs})
            self.current = None

    # -- recovery points

    def pending(self) -> dict | None:
        """The recovery point the last call made, if it is probed: within --max-points, --gap calls after the last
        probed one (the others are logged with the reason)."""
        prev = self.prev
        if prev is None or prev["call"] is None:
            return None
        name, kwargs = prev["call"]
        trig = rc.classify(name, kwargs, prev["error"])
        if trig is None:
            return None
        trig.update(kwargs=kwargs, code=online_probes.call_code(name, kwargs), error=prev["error"],
                    call_index=prev["call_index"])
        why = None
        if self.points >= self.args.max_points:
            why = f"{self.points} recovery points probed already"
        elif self.blocks - self.last_point < OPTS["gap"]:
            why = f"within {OPTS['gap']} calls of the last probed one"
        if why:
            self.log_trigger(trig, False, why)
            return None
        return trig

    def grid(self, trig: dict, defaults: dict) -> list[tuple[str, dict]]:
        """The fix grid's settings for the failed call, in order (the cap is applied after duplicates are dropped)."""
        skill, subject, kwargs = trig["skill"], trig["subject"], trig["kwargs"]
        if skill == "approach":
            return [("approach", kw) for kw in rc.approach_grid(defaults["approach"], kwargs, subject,
                                                                rc.stances(trig["message"]), 99)]
        if skill == "place":
            return [("place", kw) for kw in rc.place_grid(defaults["place"], kwargs, subject, 99)]
        grasps = [] if trig["kind"] == "no_grasp_candidates" else rc.pick_grasps(kwargs, subject, trig.get("tried", []))
        if grasps:
            return [("pick", kw) for kw in grasps]
        # no grasp candidate left to try: the approach grid around the policy's last approach to X, then pick(X)
        last = self.approaches.get(subject, {"object_name": subject})
        return [("approach", kw) for kw in rc.approach_grid(defaults["approach"], last, subject,
                                                            rc.stances(self.approach_reports.get(subject, "")), 99)]

    def probe(self, env, base_step, action: str, trig: dict) -> dict | None:
        from activemoma.llm.client import CALL_LOG

        t0 = time.monotonic()
        api = skill_api(env)
        decision = len(CALL_LOG) - 1
        messages = CALL_LOG[-1]["messages"]
        subject = trig["subject"]
        trigger = {k: trig[k] for k in ("skill", "kind", "subject", "kwargs", "code", "message", "error", "tried",
                                        "call_index") if k in trig}
        base = {"kind": "recover", "mode": OPTS["mode"], "task": OPTS["task"], "trial": self.trial,
                "block": self.blocks, "call_index": trig["call_index"], "decision_call_index": decision,
                "question_sha256": question_sha(messages), "output_dir": OPTS["output_dir"]}
        # 1. the teacher
        q = rc.question(trigger, trigger["code"], OPTS["max_teacher_fixes"])
        reply, error, seconds, meta = r2.ask(with_question(messages, q))
        self.write("proposals.jsonl", {**base, "subject": subject, "model": OPTS["teacher_model"],
                                       "url": OPTS["teacher_url"], "effort": OPTS["teacher_effort"], **meta,
                                       "question": q, "reply": reply, "error": error, "seconds": seconds})
        reasoning = ((meta.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        print(f"RECOVER teacher {trig['skill']} {subject!r}: {seconds} s, reasoning tokens {reasoning} {error or ''}",
              flush=True)
        if error is not None:  # nothing to learn from this point: the budget comes back
            self.moved(env, time.monotonic() - t0)
            self.log_trigger(trig, False, f"teacher error ({self.errors + 1} in a row): {error}"[:300])
            self.answered(error)
            return None
        self.answered(None)
        # 2. the candidates, at most --max-runs of them run: the policy's own call at this point, the teacher's
        # fixes, the student's samples, then the grid
        params = {name: set(inspect.signature(getattr(api, name)).parameters) for name in rc.SKILLS}
        defaults = {name: r1.defaults_of(api, name) for name in rc.SKILLS}
        held = api._held[0] if getattr(api, "_held", None) else None
        cands: list[dict] = []
        seen: dict[tuple, int] = {}
        runs = [0]

        def add(source: str, rank, kind: str | None, reply_text: str | None, call: dict | None, *,
                keep: tuple[str, str] | None = None, grid: tuple[str, dict] | None = None) -> dict:
            """A candidate: run when it is a fix of X (recover_common.call_category) with a setting no candidate has
            and the cap allows; otherwise kept with its action (same, capped, move_on, invalid) and why."""
            category, detail = ("fix", grid) if grid is not None else rc.call_category(call, trigger, params)
            cand = {"order": len(cands), "source": source, "rank": rank, "kind": kind or category,
                    "reply": reply_text, "call": call, "skill": None,
                    "kwargs": call.get("arguments") if isinstance(call, dict) else None, "code": None,
                    "followup_code": None, "executed": False, "action": category, "why": None, "dedup_of": None,
                    "passed": None}
            if category == "fix":
                name, kwargs = detail
                cand.update(skill=name, kwargs=kwargs, code=online_probes.call_code(name, kwargs))
                key = rc.setting_key(name, defaults[name], kwargs)
                if keep is not None:
                    cand.update(action=keep[0], why=keep[1])
                elif key in seen:
                    cand.update(action="same", dedup_of=seen[key], why=f"same setting as candidate {seen[key]}")
                elif runs[0] >= OPTS["max_runs"]:
                    cand.update(action="capped", why=f"over the cap of {OPTS['max_runs']} runs")
                else:
                    seen[key] = cand["order"]
                    runs[0] += 1
                    cand.update(executed=True, action="run",
                                followup_code=rc.follow_up(trigger, name, kwargs, held))
            elif keep is not None and category != "invalid":
                cand.update(action=keep[0], why=keep[1])
            else:
                cand["why"] = detail
            cands.append(cand)
            return cand

        own = online_probes.tool_call(action)
        own_reply = CALL_LOG[-1].get("content")
        add("policy", None, None, own_reply, {"name": own[0], "arguments": own[1]} if own else rc.call_of(own_reply))
        replies = rc.parse_teacher(reply)
        fixes = 0
        for r in replies:
            category, _ = rc.call_category(r["call"], trigger, params)
            kind, inferred = r["kind"], r["kind"] is None
            if inferred:  # no FIX / MOVE ON line: a call on X is a fix, anything else gives up on X
                kind = "fix" if category == "fix" else "move_on"
            if kind == "move_on":
                cand = add("teacher_move_on", r["rank"], "move_on", r["reply"], r["call"],
                           keep=("move_on", "a move-on is recorded, not run"))
            elif category == "fix" and fixes >= OPTS["max_teacher_fixes"]:
                cand = add("teacher", r["rank"], "fix", r["reply"], r["call"],
                           keep=("capped", f"more than the {OPTS['max_teacher_fixes']} fixes asked for"))
            else:
                fixes += category == "fix"
                cand = add("teacher", r["rank"], "fix", r["reply"], r["call"])
            cand["kind_inferred"] = inferred
        if OPTS["samples"] > 0:  # the student's own samples (round 2's server path): a fix of X runs, others are kept
            rows = []
            for k in range(OPTS["samples"]):
                seed = int(hashlib.sha256(f"{self.trial}|{self.blocks}|{k}|{self.args.seed}".encode()).hexdigest()[:8],
                           16)
                text, err, secs = r2.sample(messages, seed)
                text = rc.trimmed(text) if text else text
                cand = None
                if text:
                    cand = add("student_sample", k, None, text, rc.call_of(text))
                    cand["seed"] = seed
                rows.append({"k": k, "seed": seed, "reply": text, "error": err, "seconds": secs,
                             "candidate": None if cand is None else cand["order"],
                             "action": None if cand is None else cand["action"]})
            self.write("samples.jsonl", {**base, "model": OPTS["policy_model"], "url": OPTS["sample_url"],
                                         "temperature": OPTS["sample_temperature"], "top_p": OPTS["sample_top_p"],
                                         "top_k": None, "samples": rows})
        grid_runs = 0
        for name, kwargs in self.grid(trigger, defaults):
            if runs[0] >= OPTS["max_runs"] or grid_runs >= OPTS["max_grid"]:
                break
            grid_runs += add("grid", None, "fix", None, None, grid=(name, kwargs))["executed"]
        # 3. execution from S1, each after a checked restore
        snap = self.sim.snapshot(env)
        ref, ref_image = self.sim.measure(env, api, reward=False)
        ref["score"] = self.last_score  # computed at the end of the failed call; recomputing it would step physics
        record = {**base, "trigger": trigger, "subject_identity": {"name": subject, "pos": self.position(api, subject)},
                  "s1": {"sha256": rc.digest(ref), "score": self.last_score, "held": held, "steps": ref.get("steps"),
                         "render_sha": (ref.get("render") or {}).get("sha")},
                  "defaults": defaults, "teacher": {"model": OPTS["teacher_model"], "url": OPTS["teacher_url"],
                                                    "effort": OPTS["teacher_effort"], **meta, "seconds": seconds,
                                                    "reply": reply, "replies": len(replies)},
                  "candidates": cands, "protocol": online_probes.PROTOCOL, **self.receipts, "void": False}
        self.current = record
        for cand in cands:
            if not cand["executed"]:
                continue
            cand["restore_s"], cand["fidelity"] = self.restore_checked(env, api, snap, ref, ref_image,
                                                                       f"candidate {cand['order']}", True)
            t1 = time.monotonic()
            first = self.sim.run(env, base_step, cand["code"])
            follow = cand["followup_code"]
            second = self.sim.run(env, base_step, follow) if follow and first.get("rc") == 0 else None
            cand.update(first=first, followup=second, seconds=round(time.monotonic() - t1, 1),
                        score_before=self.last_score,
                        passed=rc.judge(trigger, cand["skill"], first, second, follow, self.last_score))
            print(f"RECOVER {self.blocks} {cand['source']} {cand['code']} [{first.get('rc')}"
                  f"{'' if second is None else '/' + str(second.get('rc'))}] passed {cand['passed']}", flush=True)
        record["final_restore_s"], record["final_fidelity"] = self.restore_checked(env, api, snap, ref, ref_image,
                                                                                   "the policy's own call", False)
        elapsed = time.monotonic() - t0
        self.moved(env, elapsed)
        record.update(runs=runs[0], seconds=round(elapsed, 1), deadline_shift_s=round(self.shifted, 1))
        try:  # the verdicts; the builders judge every record again, so an error here must not void the episode
            best = rc.ranked_fixes(record)
            record.update(dead_end=rc.dead_end(record), passed_any=bool(best),
                          best=best[0]["order"] if best else None)
            rc.rewards(record)
        except Exception:  # noqa: BLE001
            record.update(summary_error=traceback.format_exc()[-1500:], dead_end=record.get("dead_end"),
                          passed_any=None, best=None)
        self.points += 1
        self.last_point = self.blocks
        self.log_trigger(trig, True, None)
        print(f"RECOVER {self.blocks} {trig['skill']} {trig['kind']} {subject!r}: {runs[0]} run, dead end "
              f"{record.get('dead_end')}, best {record.get('best')}, rewards {[c.get('reward') for c in cands]}, "
              f"{round(elapsed)} s", flush=True)
        return record

    @staticmethod
    def position(api, name: str):
        pos = getattr(api, "_pos", {}).get(name)
        return None if pos is None else [round(float(v), 3) for v in list(pos)[:3]]

    def restore_checked(self, env, api, snap: dict, ref: dict, ref_image, stage: str, candidate: bool
                        ) -> tuple[dict, dict]:
        """A restore to S1, the live keys kept, then the fidelity check; raises Void on a difference."""
        low = env.low_level_env
        live = {k: getattr(env, k) for k in LIVE_KEYS if hasattr(env, k)}
        timings = self.sim.restore(env, snap)
        for k, v in live.items():
            setattr(env, k, v)
        now, image = self.sim.measure(env, api, reward=True)
        if isinstance(now.get("render"), dict) and "error" not in now["render"]:
            now["render"]["diff"] = self.sim.image_diff(ref_image, image)
        diffs = rc.compare(ref, now, render_check=OPTS["render_check"])
        try:  # the measured drift, recorded with every check; it never decides the check
            drift = rc.drift(ref, now)
        except Exception as exc:  # noqa: BLE001
            drift = {"error": repr(exc)[:200]}
        fidelity = {"ok": not diffs, "diffs": diffs, "render": (now.get("render") or {}).get("diff"),
                    "render_sha_equal": (now.get("render") or {}).get("sha") == (ref.get("render") or {}).get("sha"),
                    "score": now.get("score"), "steps": now.get("steps"), "drift": drift}
        if diffs:
            raise Void(stage, diffs, fidelity)
        if candidate and getattr(low, "trial_step_limit", None) is not None:
            low.trial_step_limit = 10 ** 9  # not the policy's budget; the next restore sets it back
        return timings, fidelity

    def policy_episode(self, env, record: dict, action: str, result) -> dict:
        """The episode's own call at the recovery point, run after the final restore (not a candidate: the probe ran
        it as the "policy" candidate when it fixes X); whether it did what that run did (a check of reproducibility)."""
        api = skill_api(env)
        _, reward, _, _, info = result
        held = api._held[0] if getattr(api, "_held", None) else None
        out = {"code": action.strip().splitlines()[-1] if action else None, "rc": info.get("sandbox_rc"),
               "score": float(reward), "error": online_probes.error_line(info.get("stderr", "")),
               "report": (info.get("stdout", "").strip().splitlines() or [""])[-1][-300:], "held": held}
        probe = next((c for c in record["candidates"] if c["source"] == "policy" and c.get("action") == "run"), None)
        if probe is not None and probe.get("first"):
            first = probe["first"]
            out["reproduced"] = all(first.get(k) == out[k] for k in ("rc", "error", "held")) \
                and abs(float(first.get("score") or 0.0) - out["score"]) < 1e-6
        return out

    # -- the wrapper

    def after(self, env, action: str, result) -> None:
        from activemoma.llm.client import CALL_LOG

        _, reward, _, _, info = result
        call = online_probes.tool_call(action)
        self.prev = {"call": call, "error": online_probes.error_line(info.get("stderr", "")),
                     "call_index": len(CALL_LOG) - 1}
        self.blocks += 1
        self.last_score = float(reward)
        if call and call[0] == "approach" and call[1].get("object_name"):
            self.approaches[call[1]["object_name"]] = call[1]
            self.approach_reports[call[1]["object_name"]] = (info.get("stdout") or "")[-2000:] + "\n" + \
                (self.prev["error"] or "")

    def wrap(self, base) -> None:
        prober, step0, reset0 = self, base.step, base.reset

        @functools.wraps(reset0)
        def reset(env, *a, **kw):
            prober.new_episode((kw.get("options") or {}).get("trial"))
            return reset0(env, *a, **kw)

        @functools.wraps(step0)
        def step(env, action):
            if not prober.installed:
                prober.install(env)
            trig = prober.pending()
            record = None
            if trig is not None:
                try:
                    record = prober.probe(env, step0, action, trig)
                except Void as exc:
                    prober.write_void(exc.stage, exc.diffs, exc.fidelity)
                    raise RuntimeError(f"RECOVER void: {exc}") from None
                except TeacherFailed:
                    raise
                except Exception:  # a broken probe leaves the simulator in an unknown state: void, end the episode
                    text = traceback.format_exc()
                    with open(prober.out / "probe_errors.log", "a") as log:
                        log.write(f"trial {prober.trial} block {prober.blocks}\n{text}\n")
                    prober.write_void("exception", [], None, text[-1500:])
                    raise
            result = None
            try:
                result = step0(env, action)
            finally:
                if record is not None:
                    if result is not None:
                        try:
                            record["policy_episode"] = prober.policy_episode(env, record, action, result)
                        except Exception:  # noqa: BLE001 - the record is kept without it
                            record["policy_episode"] = {"error": traceback.format_exc()[-500:]}
                    prober.write("recover.jsonl", record)
                    prober.current = None
            prober.after(env, action, result)
            low = env.low_level_env
            if not OPTS["keep_going"] and prober.points >= prober.args.max_points \
                    and getattr(low, "trial_step_limit", None) is not None and low.trial_step_limit > low._step_count:
                low.trial_step_limit = low._step_count
                print(f"RECOVER all {prober.points} recovery points probed after block {prober.blocks}: the episode "
                      "ends", flush=True)
            return result

        base.reset, base.step = reset, step


# ---------------------------------------------------------------- entry

def parse(argv: list[str]) -> tuple[list[str], list[str]]:
    """This driver's options into OPTS; returns online_probes.py's arguments and the launch arguments."""
    split = argv.index("--") if "--" in argv else len(argv)
    ours, rest = argv[:split], argv[split:]
    keep, i = [], 0
    while i < len(ours):
        flag = ours[i].lstrip("-").replace("-", "_")
        if flag in FLAGS:
            OPTS[flag] = True
            i += 1
            continue
        if flag == "sim_marker":  # for the CPU and GPU pickers' SIM_MARKERS only (run_recover.sh)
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
    if "--max-points" not in keep:
        keep += ["--max-points", "8"]
    return keep, rest


def main() -> None:
    keep, rest = parse(sys.argv[1:])
    if OPTS["mode"] != "collect":
        raise SystemExit(f"--mode {OPTS['mode']} is not built (only collect; IMPLEMENTATION.md)")
    assert OPTS["teacher_url"] and OPTS["teacher_model"] and OPTS["probe_out"], \
        "--teacher-url, --teacher-model, --probe-out"
    assert OPTS["render_check"] in ("tolerance", "exact", "off"), OPTS["render_check"]
    model = rest[rest.index("--model") + 1]
    OPTS["policy_model"] = OPTS["policy_model"] or model
    assert OPTS["policy_model"] == model, "the samples come from the policy itself"
    OPTS["sample_url"] = OPTS["sample_url"] or rest[rest.index("--server-url") + 1]
    OPTS["output_dir"] = rest[rest.index("--output-dir") + 1] if "--output-dir" in rest else None
    r1.OPTS.update({k: OPTS[k] for k in SHARED})
    out = Path(OPTS["probe_out"])
    out.mkdir(parents=True, exist_ok=True)
    ok, why, said = teacher_health.wait(OPTS["teacher_url"], OPTS["teacher_model"], OPTS["teacher_wait"])
    sampling = None
    if OPTS["samples"] > 0:
        try:
            with HTTP.open(OPTS["sample_url"].rsplit("/v1/chat/completions", 1)[0] + "/health", timeout=10) as reply:
                sampling = json.load(reply)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            sampling = {"error": repr(exc)[:300]}
    (out / "teacher_endpoint.json").write_text(json.dumps(
        {"utc": now_utc(), "url": OPTS["teacher_url"], "model": OPTS["teacher_model"],
         "effort_sent": OPTS["teacher_effort"], "answers": ok, "why": why, "said": said,
         "sample_url": OPTS["sample_url"] if OPTS["samples"] else None, "sample_server": sampling,
         "options": OPTS}, default=str) + "\n")
    if not ok:
        print(f"TEACHER not answering after {OPTS['teacher_wait']:.0f} s ({why}): the episode does not start",
              flush=True)
        sys.exit(3)
    if OPTS["samples"] > 0 and not (sampling or {}).get("sampling"):
        print(f"the student server at {OPTS['sample_url']} does not sample ({sampling}): the episode does not start",
              flush=True)
        sys.exit(3)
    online_probes.Prober = RecoverProber  # online_probes.main looks it up in its module at call time
    sys.argv = [sys.argv[0], *keep, *rest]
    online_probes.main()


if __name__ == "__main__":
    main()
