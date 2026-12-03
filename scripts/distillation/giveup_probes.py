#!/usr/bin/env python3
"""Verified replan target, step 2: replans executed at the Easter-egg failure states. The student drives an episode
through the harness (online_probes.py); a point is its next decision after an approach to a tree failed while it holds
an egg. There, the student's own reply, --samples of its sampled replies and two fixed replies that put the egg down
where the robot stands run from the saved state, one run per distinct decision, each followed by up to --horizon more
calls of the student (online_probes_lookahead.branch); a run's outcome is the task's score at its end against the score
at the point. Then the state is restored and the episode goes on with the student's own call.

    scripts/distillation/run_giveup.sh <gpu> <log> --task eggs --samples 8 --max-runs 6 --horizon 4 --max-points 6 \\
        --runtime . --probe-out <root>/probes --sam3-url <url> --graspnet-url <url> -- \\
        --config-path <training instance config> --model <student> --server-url <student server> --temperature 0 \\
        --max-tokens 2048 --record-video False --output-dir <root>/episode
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sys
import time
import traceback
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recover_probes as rp  # noqa: E402  (its imports add scripts/ and scripts/distillation/ to the path)
from recover_probes import OPTS, online_probes, question_sha, r1, r2, rc  # noqa: E402

import online_probes_lookahead as la  # noqa: E402  (scripts/, on the path through recover_probes)

OPTS["horizon"] = 4  # a default, so that rp.parse reads --horizon as an int
OPTS["max_calls"] = 50  # set from the config's max_code_blocks in main()
CALLABLE = ("approach", "pick", "place", "release", "find", "search", "go_to", "done")  # the skills a reply may call
# Fixed checks run from the same save after the student's replies, over the cap: the student's own replies hardly
# ever put the egg down (no placement on the lawn and 4 releases among 416 samples at the first collection's points).
# They read what putting the egg down here would do (source "check").
CHECKS = ('Progress: The tree cannot be reached.\nThought: I will put the egg on the lawn here.\n'
          '<tool_call>{"name": "place", "arguments": {"target_name": "lawn"}}</tool_call>',
          'Progress: The tree cannot be reached.\nThought: I will put the egg down here.\n'
          '<tool_call>{"name": "release", "arguments": {}}</tool_call>')


def wanted(trig: dict, held: str | None) -> bool:
    """A point of this collection: an approach to a tree failed (a fixable failure) while the robot holds an egg."""
    return trig.get("skill") == "approach" and "tree" in str(trig.get("subject") or "").lower() \
        and held is not None and "egg" in str(held).lower()


def passed_over(other_than) -> tuple | None:
    """The positions other_than passes over, as a sorted tuple of (x, y) rounded to 1 m: [x, y] and [[x, y]] and small roundings are one, a
    different set of positions is another (4 of the 52 round-2 tree points mixed one excluded tree with two to five). A
    rounding that falls on either side of a boundary only splits a run in two; it never pools different sets. Raises ValueError when malformed."""
    if other_than is None:
        return None
    pts = other_than
    if isinstance(pts, (list, tuple)) and len(pts) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pts):
        pts = [pts]
    if not isinstance(pts, (list, tuple)):
        raise ValueError(f"other_than {other_than!r}")
    out = set()
    for p in pts:
        if not (isinstance(p, (list, tuple)) and len(p) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p[:2])):
            raise ValueError(f"other_than {other_than!r}")
        out.add((int(round(float(p[0]))), int(round(float(p[1])))))
    return tuple(sorted(out))


def key_of(name: str, args: dict, defaults: dict) -> tuple:
    """One run per decision: approach, pick and place by the collection's setting key (the physical arguments, rounded); find and search by the
    object, the room searched and the positions other_than passes over (passed_over); go_to by the room; anything else by its name. Raises
    TypeError or ValueError on a malformed call (the caller keeps it, not run)."""
    if name in rc.SKILLS:
        key = rc.setting_key(name, defaults[name], args)
    elif name in ("find", "search"):
        key = (name, args.get("object_name"), args.get("room") if name == "search" else None, passed_over(args.get("other_than")))
    elif name == "go_to":
        key = (name, args.get("room"))
    else:
        key = (name,)
    hash(key)  # a list or dict where a name belongs raises TypeError here, not in the dedup
    return key


def key_text(key) -> str:
    """A key as the records store it (JSON) and the offline test compares it."""
    return json.dumps(key)


class GiveupProber(rp.RecoverProber):
    # -- the policy's side of a branch (the stub tests replace these three)

    def run_raw(self, env, base_step, code: str) -> tuple[dict, tuple]:
        return la.run(env, base_step, code)

    def ask_policy(self, messages: list[dict]) -> tuple[str | None, str | None, float]:
        return la.policy(messages)

    def next_prompt(self, conversation: list[dict], code: str, stdout: str, stderr: str, image) -> list[dict]:
        """The trial loop's next decision prompt with chat history (activemoma/envs/trial.py _handle_multi_turn_step)."""
        from activemoma.utils.launch_utils import _build_chat_feedback_turn, keep_last_images
        from activemoma.utils.tool_calls import TOOL_CALL_CLOSING

        feedback = _build_chat_feedback_turn(la.LAUNCH["multi_turn_prompt"].format(executed_code=code, console_stdout=stdout,
                                                                                   console_stderr=stderr),
                                             image, None, closing=TOOL_CALL_CLOSING)
        return keep_last_images(conversation + [feedback], la.LAUNCH["history_images"])

    @staticmethod
    def code_of(reply: str | None) -> str | None:
        from activemoma.utils.launch_utils import _extract_code

        blocks = _extract_code(reply or "", require_tool_call=True)
        return blocks[0] if blocks else None

    def horizon_left(self) -> int:
        """--horizon, cut so that the branch makes no more calls than the episode has left (max_code_blocks; this decision is call blocks + 1)."""
        return max(0, min(OPTS["horizon"], int(OPTS["max_calls"]) - self.blocks - 1))

    def branch(self, env, base_step, messages: list[dict], reply: str) -> dict:
        """The reply's call, then horizon_left() greedy calls of the policy (online_probes_lookahead.LookaheadProber.branch, with the end recorded)."""
        conversation = messages + [{"role": "assistant", "content": reply}]
        steps, t0, end = [], time.time(), "horizon"
        horizon = self.horizon_left()
        for j in range(horizon + 1):
            code = self.code_of(reply)
            if code is None:
                steps.append({"j": j, "reply": reply if j else None, "code": None, "rc": None, "error": "no call"})
                end = "no_call"
                break
            out, (stdout, stderr, image) = self.run_raw(env, base_step, code)
            steps.append({"j": j, "reply": reply if j else None, "code": code, **out})
            if out.get("rc") is None or rc.infrastructure_error(out):
                end = "infrastructure"
                break
            if out.get("completed") or out.get("done") or out.get("terminated"):
                end = "completed" if out.get("completed") else "done" if out.get("done") else "terminated"
                break
            if j == horizon:
                break
            prompt = self.next_prompt(conversation, code, stdout, stderr, image)
            reply, error, _ = self.ask_policy(prompt)
            if reply is None:
                steps.append({"j": j + 1, "reply": None, "code": None, "rc": None, "error": f"policy: {error}"})
                end = "infrastructure"
                break
            conversation = prompt + [{"role": "assistant", "content": reply}]
        scores = [s["score"] for s in steps if s.get("score") is not None]
        return {"steps": steps, "end": end, "horizon": horizon, "final_score": scores[-1] if scores else None,
                "failed": sum(1 for s in steps if s.get("rc") not in (0, None)), "calls": sum(1 for s in steps if s.get("code")),
                "infrastructure": end == "infrastructure", "seconds": round(time.time() - t0, 1)}

    # -- a point

    def probe_giveup(self, env, base_step, action: str, trig: dict, held: str) -> dict | None:
        from activemoma.llm.client import CALL_LOG

        t0 = time.monotonic()
        api = rp.skill_api(env)
        decision = len(CALL_LOG) - 1
        messages = CALL_LOG[-1]["messages"]
        subject = trig["subject"]
        before = self.last_score
        trigger = {k: trig[k] for k in ("skill", "kind", "subject", "kwargs", "code", "message", "error", "call_index") if k in trig}
        base = {"kind": "giveup", "mode": "collect", "task": OPTS["task"], "trial": self.trial, "block": self.blocks,
                "call_index": trig["call_index"], "decision_call_index": decision, "question_sha256": question_sha(messages),
                "output_dir": OPTS["output_dir"]}
        params = {name: set(inspect.signature(getattr(api, name)).parameters) for name in CALLABLE if hasattr(api, name)}
        fix_params = {name: params[name] for name in rc.SKILLS}
        defaults = {name: r1.defaults_of(api, name) for name in rc.SKILLS}
        cands: list[dict] = []
        seen: dict[tuple, int] = {}
        runs = [0]

        def add(source: str, rank, reply_text: str | None, call: dict | None, over_cap: bool = False) -> dict:
            cand = {"order": len(cands), "source": source, "rank": rank, "reply": reply_text, "call": call, "key": None,
                    "category": None, "executed": False, "action": "invalid", "why": None, "dedup_of": None}
            name = call.get("name") if isinstance(call, dict) else None
            args = call.get("arguments") if isinstance(call, dict) else None
            if not isinstance(name, str) or name not in params or not isinstance(args, dict) or set(args) - params[name]:
                cand["why"] = "no call the skills take"
            else:
                try:
                    key = key_of(name, args, defaults)
                except (TypeError, ValueError) as exc:
                    cand["why"] = f"malformed call: {exc}"[:200]
                    cands.append(cand)
                    return cand
                cand.update(key=json.loads(key_text(key)), category=rc.call_category(call, trigger, fix_params)[0])
                if key in seen:
                    cand.update(action="same", dedup_of=seen[key], why=f"same decision as candidate {seen[key]}")
                elif runs[0] >= OPTS["max_runs"] and not over_cap:
                    cand.update(action="capped", why=f"over the cap of {OPTS['max_runs']} runs")
                else:
                    seen[key] = cand["order"]
                    runs[0] += not over_cap
                    cand.update(executed=True, action="run")
            cands.append(cand)
            return cand

        own_reply = CALL_LOG[-1].get("content") or ""
        own = add("policy", None, own_reply, rc.call_of(own_reply))
        own["matches_action"] = (self.code_of(own_reply) or "").strip() == (action or "").strip()  # the branch runs what the episode runs
        rows = []
        for k in range(OPTS["samples"]):
            seed = int(hashlib.sha256(f"{self.trial}|{self.blocks}|{k}|{self.args.seed}".encode()).hexdigest()[:8], 16)
            text, err, secs = r2.sample(messages, seed)
            text = rc.trimmed(text) if text else text
            cand = None
            if text:
                cand = add("student_sample", k, text, rc.call_of(text))
                cand["seed"] = seed
            rows.append({"k": k, "seed": seed, "reply": text, "error": err, "seconds": secs,
                         "candidate": None if cand is None else cand["order"], "action": None if cand is None else cand["action"]})
        for k, text in enumerate(CHECKS):
            add("check", k, text, rc.call_of(text), over_cap=True)
        self.write("samples.jsonl", {**base, "model": OPTS["policy_model"], "url": OPTS["sample_url"], "temperature": OPTS["sample_temperature"],
                                     "top_p": OPTS["sample_top_p"], "top_k": None, "samples": rows})
        snap = self.sim.snapshot(env)
        ref, ref_image = self.sim.measure(env, api, reward=False)
        ref["score"] = before  # computed at the end of the failed call; recomputing it would step physics
        record = {**base, "trigger": trigger, "subject_identity": {"name": subject, "pos": self.position(api, subject)},
                  "s1": {"sha256": rc.digest(ref), "score": before, "held": held,
                         "held_physical": ref["held"].get("name") if isinstance(ref.get("held"), dict) else ref.get("held"),
                         "steps": ref.get("steps"), "render_sha": (ref.get("render") or {}).get("sha")},
                  "defaults": defaults, "params": {k: sorted(v) for k, v in params.items()}, "horizon": OPTS["horizon"],
                  "horizon_left": self.horizon_left(), "candidates": cands, "protocol": online_probes.PROTOCOL,
                  **self.receipts, "void": False}
        self.current = record
        try:
            for cand in cands:
                if not cand["executed"]:
                    continue
                cand["restore_s"], cand["fidelity"] = self.restore_checked(env, api, snap, ref, ref_image, f"candidate {cand['order']}", False)
                br = self.branch(env, base_step, messages, cand["reply"])
                first = br["steps"][0]
                cand.update(branch=br, score_before=before, first={k: v for k, v in first.items() if k != "reply"})
                print(f"GIVEUP {self.blocks} {cand['source']} {first.get('code')!r} [{first.get('rc')}] {br['calls']} calls, end {br['end']}, "
                      f"score {before} -> {br['final_score']}", flush=True)
            try:
                record["final_restore_s"], record["final_fidelity"] = self.restore_checked(env, api, snap, ref, ref_image, "the policy's own call", False)
            except rp.Void as exc:  # every branch came through its own check: the point is kept, flagged; the policy's call runs from this state
                record["final_restore_void"] = {"stage": exc.stage, "diffs": exc.diffs, "fidelity": exc.fidelity}
                print(f"GIVEUP {self.blocks} {subject!r}: the final restore is beyond the tolerance, the point is kept ({exc})", flush=True)
        except rp.Void as exc:  # this point is left out; the state is the restored one and the policy's call runs from it
            elapsed = time.monotonic() - t0
            self.moved(env, elapsed)
            self.current = None
            self.write("giveup_skipped.jsonl", {**base, "trigger": trigger, "s1": record["s1"], "stage": exc.stage, "diffs": exc.diffs,
                                                "fidelity": exc.fidelity, "ran": sum(1 for c in cands if "branch" in c),
                                                "seconds": round(elapsed, 1), "deadline_shift_s": round(self.shifted, 1)})
            self.log_trigger(trig, False, f"restore beyond the tolerance before {exc.stage}")
            print(f"GIVEUP {self.blocks} {subject!r}: skipped, {exc}", flush=True)
            return None
        elapsed = time.monotonic() - t0
        self.moved(env, elapsed)
        record.update(runs=runs[0], seconds=round(elapsed, 1), deadline_shift_s=round(self.shifted, 1))
        self.points += 1
        self.last_point = self.blocks
        self.log_trigger(trig, True, None)
        print(f"GIVEUP {self.blocks} {subject!r}: {runs[0]} run, final scores "
              f"{[c['branch']['final_score'] for c in cands if 'branch' in c]} from {before}, {round(elapsed)} s", flush=True)
        return record

    def write_void(self, stage: str, diffs: list[str], fidelity: dict | None, error: str | None = None) -> None:
        (self.out / "void.json").write_text(json.dumps({"utc": rp.now_utc(), "trial": self.trial, "block": self.blocks, "stage": stage, "diffs": diffs,
                                                        "fidelity": fidelity, "error": error}, default=str) + "\n")
        if self.current is not None:
            self.write("giveup.jsonl", {**self.current, "void": True, "void_stage": stage, "void_diffs": diffs})
            self.current = None

    # -- the wrapper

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
                api = rp.skill_api(env)
                held = api._held[0] if getattr(api, "_held", None) else None
                if wanted(trig, held):
                    try:
                        record = prober.probe_giveup(env, step0, action, trig, held)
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
                    prober.write("giveup.jsonl", record)
                    prober.current = None
            prober.after(env, action, result)
            low = env.low_level_env
            if prober.points >= prober.args.max_points and getattr(low, "trial_step_limit", None) is not None \
                    and low.trial_step_limit > low._step_count:
                low.trial_step_limit = low._step_count
                print(f"GIVEUP all {prober.points} points probed after block {prober.blocks}: the episode ends", flush=True)
            return result

        base.reset, base.step = reset, step


def main() -> None:
    keep, rest = rp.parse(sys.argv[1:])
    assert OPTS["probe_out"], "--probe-out"
    assert OPTS["samples"] > 0 and OPTS["horizon"] >= 0 and OPTS["max_runs"] > 0, (OPTS["samples"], OPTS["horizon"], OPTS["max_runs"])
    assert OPTS["task"] == "eggs", "the points are the eggs' trees"
    model = rest[rest.index("--model") + 1]
    server = rest[rest.index("--server-url") + 1]
    OPTS["policy_model"] = OPTS["policy_model"] or model
    assert OPTS["policy_model"] == model, "the samples come from the policy itself"
    OPTS["sample_url"] = OPTS["sample_url"] or server
    OPTS["output_dir"] = rest[rest.index("--output-dir") + 1] if "--output-dir" in rest else None
    r1.OPTS.update({k: OPTS[k] for k in rp.SHARED})
    la.OPTS.update(policy_url=server, policy_model=model, probe_out=OPTS["probe_out"])  # the branches' greedy calls: the episode's own server
    la.launch_settings(rest[1:])  # rest starts with "--"
    import yaml

    config = yaml.safe_load(Path(rest[rest.index("--config-path") + 1]).read_text())
    OPTS["max_calls"] = int(config["max_code_blocks"])  # the episode's call budget (tool calls are code blocks)
    out = Path(OPTS["probe_out"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        with rp.HTTP.open(OPTS["sample_url"].rsplit("/v1/chat/completions", 1)[0] + "/health", timeout=10) as reply:
            sampling = json.load(reply)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        sampling = {"error": repr(exc)[:300]}
    (out / "sample_server.json").write_text(json.dumps({"url": OPTS["sample_url"], "server": sampling, "options": OPTS,
                                                        "launch": la.LAUNCH}, default=str) + "\n")
    if not sampling.get("sampling"):
        print(f"the student server at {OPTS['sample_url']} does not sample ({sampling}): the episode does not start", flush=True)
        sys.exit(3)
    online_probes.Prober = GiveupProber  # online_probes.main looks it up in its module at call time
    sys.argv = [sys.argv[0], *keep, *rest]
    online_probes.main()


if __name__ == "__main__":
    main()
