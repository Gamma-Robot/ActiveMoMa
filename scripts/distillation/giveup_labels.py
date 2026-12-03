#!/usr/bin/env python3
"""Verified replan target, step 3: the teacher answers the Easter-egg states again, told what the executed replans
gained (the goal conditions held at the end of each run against the point): every state of the collection (new rows),
and the unrecoverable egg states of the verified decision's labels (where the new reply, if it is a replan, replaces the
label). A reply is used when its call is that of a best run, or a replan where a label is replaced, and when it passes
param_labels.py's checks.

    B1K=activemoma/third_party/b1k/.venv/bin/python; export PYTHONPATH=.
    $B1K scripts/distillation/giveup_labels.py collect --out <dir>
    $B1K scripts/distillation/giveup_labels.py ask --out <dir> [--limit 4] [--workers 4]
    $B1K scripts/distillation/giveup_labels.py judge --out <dir>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
import shutil
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))

D = Path("/data/activemoma")
ROOT = D / "outputs/vlna_edge/recover"
GV = ROOT / "gv"
V_LABELS = D / "sft/recover/V"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LEAK = re.compile(r"\b(note|notes|simulator|simulation|simulated|private check|checked by|percent|executed runs?|on average|averages?|goal conditions?|conditions? held|"
                  r"of the 9|tries)\b|%|\b\d+\s*/\s*9\b", re.I)
FOLLOW = ("\nAn egg left on the lawn already counts (out of the basket and on the lawn); picking it up again loses that. After putting the egg down, the policy's next "
          "call was find(object_name='easter egg') in {first} of {n} tries, which finds the nearest egg, the one just put down, and in {repick} of {n} it picked that egg up "
          "again. So if you put the egg down, plan to fetch the next egg from the basket next, passing over the one left here.")
MIN_RUNS = 30  # a kind of step enters the kind note with at least this many runs (at 3, "look for a tree again" with 16 runs and +0.9 topped release with 77 runs and +0.7, and the teacher followed it in 57 of 58 kind states)
DECISION_TEXT = {
    "release": "put the egg down where the robot stands (release())",
    "place_lawn": "place the egg on the lawn (place(target_name='lawn'))",
    "another_tree": "look for another tree, passing over this one (find or search with other_than)",
    "tree_search": "look for a tree again without passing over this one",
    "lawn": "look for the lawn (find or search)",
    "basket": "go back to the basket",
    "retry": "approach the same tree again with other settings",
    "place_tree": "place the egg at the tree",
    "place_other": "place the egg somewhere else",
    "other": "something else",
}

NOTE_SAME = """

[Private check, not part of the conversation. From this exact state each of these next calls was tried in the simulator, and after each one you went on for up to four more steps. How many more of the task's 9 goal conditions held at the end than hold now (an egg out of the basket, an egg on the lawn and an egg beside a tree each count once per egg):
{table}
The best: {best}. Reply with {which}, with the same arguments.{follow}
Write Progress and Thought as if you worked this out yourself from the task, the reports and the images. Do not mention this check, the simulator, the tries, counts of conditions or the word "note". Reply with one Progress, one Thought and one <tool_call>.]"""

NOTE_KIND = """

[Private check, not part of the conversation. From this exact state these fixes of the failed call were tried in the simulator, and every one failed:
{fixes}
At states like this one (an approach to a tree failed while an egg is in the gripper), each kind of next step was tried from the saved state in the simulator, and after it the policy went on for up to four more steps. How many more of the task's 9 goal conditions held at the end than before, on average (an egg out of the basket, an egg on the lawn and an egg beside a tree each count once per egg):
{evidence}{follow}
Choose your next step with this in mind.
Write Progress and Thought as if you worked this out yourself from the task, the reports and the images. Do not mention this check, the simulator, the tries, averages, counts of conditions or the word "note". Reply with one Progress, one Thought and one <tool_call>.]"""


def short(text: str | None, n: int = 160) -> str:
    text = re.sub(r"^.*?SkillFailure: ", "", (text or "").strip().splitlines()[-1] if (text or "").strip() else "")
    return text if len(text) <= n else text[: n - 1] + "…"


def sha8(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def reply_path(cache: Path, state: dict) -> Path:
    """A cached reply belongs to its state and to the note it was asked with."""
    return cache / f"{state['state']}_{sha8(state['note'])}.json"


def gv_complete() -> tuple[bool, dict]:
    q = json.loads((HERE / "queue_state_gv.json").read_text())
    jobs = q.get("jobs", q)
    c = Counter(v.get("status") for v in jobs.values())
    return c.get("pending", 0) + c.get("running", 0) == 0, dict(c)


def text_of(content) -> str:
    return content if isinstance(content, str) else " ".join(p.get("text", "") for p in content if isinstance(p, dict))


# -- the states

def gv_records() -> list[tuple[Path, dict, Path]]:
    """(episode, record, model call path) for every usable gv point: the last attempt's records, not void, the model call saved and its prompt the one probed."""
    from target_common import last_attempt, newest_trial
    from online_probes_lookahead import question_sha

    out = []
    for path in sorted(GV.glob("eggs/instance_*/probes/giveup.jsonl")):
        episode = path.parent.parent
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        trial = newest_trial(episode)
        for record in records[last_attempt(records):]:
            if record.get("void") or trial is None:
                continue
            context = trial / "model_calls" / f"call_{record['decision_call_index']:02d}.json"
            if not context.exists() or question_sha(json.loads(context.read_text())["messages"]) != record.get("question_sha256"):
                continue
            out.append((episode, record, context))
    return out


def runs_of(record: dict) -> list[dict]:
    """Every run at the point with its gain in goal conditions (ninths), None when the run failed on the infrastructure (target_common.reward_of's rule)."""
    import giveup_probes as gp
    from target_common import giveup_kind, reward_of

    out = []
    for c in record["candidates"]:
        if not c.get("executed") or not (c.get("branch") or {}).get("steps"):
            continue
        r = reward_of(c)
        gain = None if r is None else round((float(c["branch"]["final_score"]) - float(c["score_before"])) * 9, 2)
        first = c["branch"]["steps"][0]
        out.append({"order": c["order"], "source": c["source"], "code": first.get("code"), "rc": first.get("rc"), "error": short(first.get("error")), "first_ok": first.get("rc") == 0,
                    "calls": c["branch"].get("calls"), "gain": gain, "key": gp.key_text(c["key"]), "call": c["call"],
                    "decision": giveup_kind(c.get("call"), record["trigger"]["subject"])})
    return out


def release_follow(records: list[dict]) -> dict:
    """What the policy did right after a release at the gv points (one looked for an egg and found the one it had just put down): the release
    runs, how many went on with find(easter egg), and how many picked an egg up again while the score fell."""
    n = first = repick = 0
    for record in records:
        for c in record["candidates"]:
            steps = (c.get("branch") or {}).get("steps") or []
            if not c.get("executed") or not steps or not str(steps[0].get("code") or "").startswith("release("):
                continue
            n += 1
            later = steps[1:]
            first += bool(later) and str(later[0].get("code") or "").startswith("find(object_name='easter egg'")
            prev = steps[0].get("score")
            for st in later:
                if str(st.get("code") or "").startswith("pick(") and st.get("score") is not None and prev is not None and st["score"] < prev:
                    repick += 1
                    break
                prev = st.get("score") if st.get("score") is not None else prev
    return {"release_runs": n, "then_find_egg": first, "picked_up_again": repick}


def best_of(runs: list[dict]) -> tuple[float | None, list[str], list[dict]]:
    """(the best gain, its keys, its runs) among the runs with a known outcome whose own first call did not fail; ties all count."""
    eligible = [r for r in runs if r["gain"] is not None and r["first_ok"]]
    best = max((r["gain"] for r in eligible), default=None)
    if best is None:
        return None, [], []
    tops = [r for r in eligible if r["gain"] == best]
    return best, sorted({r["key"] for r in tops}), tops


def sample_of(context: Path, out: Path, prefix: str) -> tuple[dict, list[Path]]:
    """The training row of a point (export_sft_dataset.to_sample, as build_recover_data.py makes them), its label still the policy's own reply."""
    from activemoma.cli.export_sft_dataset import to_sample

    call = json.loads(context.read_text())
    return to_sample({"messages": call["messages"], "content": call.get("content") or ""}, context.parent, out / "images", prefix)


def collect(args) -> None:
    import recover_common as rc

    from plan_giveup import plan_instances

    out = args.out
    if (out / "states.jsonl").exists():
        raise SystemExit(f"{out}/states.jsonl exists")
    done, counts_gv = gv_complete()
    if not done and not args.allow_incomplete:
        raise SystemExit(f"gv has episodes to run ({counts_gv}): collect once it is done (--allow-incomplete for a look)")
    ge_scenes = plan_instances("ge")
    (out / "requests").mkdir(parents=True, exist_ok=True)
    states, counts = [], Counter()
    points = gv_records()
    follow_stats = release_follow([record for _, record, _ in points])
    follow = FOLLOW.format(first=follow_stats["then_find_egg"], n=follow_stats["release_runs"], repick=follow_stats["picked_up_again"]) \
        if follow_stats["release_runs"] else ""
    evidence = defaultdict(list)
    for episode, record, context in points:
        runs = runs_of(record)
        for run in runs:
            if run["gain"] is not None:
                evidence[run["decision"]].append(run["gain"])
        known = [r for r in runs if r["gain"] is not None]
        best, best_keys, best_runs = best_of(runs)  # a label's own call must not have failed
        gid = f"gv/eggs/{episode.name}|{record['trial']}|{record['decision_call_index']}"
        state = {"state": f"same_{sha8(gid)}", "kind": "same", "id": gid, "context": str(context), "runs": runs, "best_gain": best, "best_keys": best_keys,
                 "defaults": record["defaults"], "params": record["params"], "subject": record["trigger"]["subject"],
                 "held": (record.get("s1") or {}).get("held"), "note": ""}
        if best is None or best <= 0:
            state["ask"], state["why_not"] = False, "no run whose own call worked gained" if best is not None else "no run whose own call worked"
            counts["same: no label (no gain from a run whose own call worked)"] += 1
        else:
            sample, sources = sample_of(context, out / "same_rows", state["state"])
            state.update(ask=True, sample=sample, sources=[str(s) for s in sources])
            table = "\n".join(f"- {r['code']}: {r['gain']:+g} after {r['calls']} call(s)" + (f"; that call itself failed: {r['error']}" if r["rc"] not in (0, None) else "")
                              for r in sorted(known, key=lambda r: (-r["gain"], r["order"])))
            state["note"] = NOTE_SAME.format(table=table, best=", ".join(r["code"] for r in best_runs),
                                             which="this call" if len(best_runs) == 1 else "one of these calls", follow=follow)
            counts["same: asked"] += 1
        states.append(state)
    ev = {k: {"mean_gain": round(statistics.mean(v), 2), "runs": len(v)} for k, v in evidence.items()}
    lines = [f"- {DECISION_TEXT.get(k, k)}: {v['mean_gain']:+.1f} ({v['runs']} tries)" for k, v in sorted(ev.items(), key=lambda kv: -kv[1]["mean_gain"])
             if v["runs"] >= MIN_RUNS]
    # the kind states: the verified labels' give-ups at an Easter-egg dead end at a tree, egg in the gripper
    metas = [json.loads(line) for line in (V_LABELS / "meta.jsonl").read_text().splitlines()]
    rows = (V_LABELS / "train.jsonl").read_text().splitlines()
    assert len(metas) == len(rows)
    for i, m in enumerate(metas):
        if m["task"] != "eggs" or str(m["dead_end"]) != "True" or m["category"] != "give_up":
            continue
        path, line = m["record"].rsplit(":", 1)
        record = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()][int(line)]
        trig = record["trigger"]
        held = (record.get("s1") or {}).get("held")
        if trig.get("skill") not in ("approach", "place") or "tree" not in str(trig.get("subject") or "").lower() or not held or "egg" not in str(held).lower():
            counts["kind: other trigger, left as it is"] += 1
            continue
        instance = int(re.search(r"instance_(\d+)", m["record"]).group(1))
        if instance in ge_scenes:  # ge tests these trees: the label stays
            counts["kind: in a ge scene, left as it is"] += 1
            continue
        if trig["skill"] != "approach":  # gv's evidence is about approaches: the label stays
            counts["kind: a placement, left as it is"] += 1
            continue
        sample = json.loads(rows[i])
        sample["images"] = [str(V_LABELS / p) for p in sample["images"]]
        fixes = [c for c in record["candidates"] if c.get("category") == "fix" and c.get("executed")]
        if any(str(c.get("passed")) == "True" for c in fixes):  # a pass the v2 judging made unknown: not listed as failed
            counts["kind: a pass judged unknown, left out of the note"] += 1
            fixes = [c for c in fixes if str(c.get("passed")) != "True"]
        fix_lines = "\n".join(f"- {c['code']}: failed" + (f" ({short((c.get('first') or {}).get('error'))})" if (c.get("first") or {}).get("error") else "")
                              for c in fixes[:10]) or "- (none ran)"
        states.append({"state": f"kind_v{i:05d}", "kind": "kind", "v_index": i, "record": m["record"], "instance": instance, "held": held, "ask": True,
                       "sample": sample, "sources": sample["images"],
                       "trigger": {k: trig.get(k) for k in ("skill", "kind", "subject", "kwargs", "code", "message")},
                       "x_pos": (record.get("subject_identity") or {}).get("pos"), "defaults": record["defaults"],
                       "old": text_of(sample["messages"][-1]["content"]), "note": NOTE_KIND.format(fixes=fix_lines, evidence="\n".join(lines), follow=follow)})
        counts["kind: asked"] += 1
    with (out / "states.jsonl").open("w") as f:
        for s in states:
            f.write(json.dumps(s) + "\n")
    assert len({s["state"] for s in states}) == len(states), "state names must be unique"
    summary = {"gv_points": len(points), "gv_queue": counts_gv, "counts": dict(counts), "evidence": ev, "evidence_lines": lines, "min_runs": MIN_RUNS,
               "release_follow": follow_stats}
    (out / "collect.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


# -- the teacher

def request_of(sample: dict, sources: list[str], note: str) -> list[dict]:
    """The student's messages with their images inlined in order, the note at the end of the last user turn (param_labels.request_of)."""
    images = iter(sources)
    out = []
    for m in sample["messages"][:-1]:
        text = text_of(m["content"])
        if "<image>" not in text:
            out.append({"role": m["role"], "content": text})
            continue
        parts = []
        for k, piece in enumerate(text.split("<image>")):
            if k:
                path = Path(next(images))
                mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"}})
            if piece:
                parts.append({"type": "text", "text": piece})
        out.append({"role": m["role"], "content": parts})
    assert next(images, None) is None, "more images than <image> marks"
    last = out[-1]
    assert last["role"] == "user", last["role"]
    if isinstance(last["content"], str):
        last["content"] += note
    else:
        last["content"].append({"type": "text", "text": note})
    return out


def ask_teacher(url: str, messages: list[dict]) -> tuple[str | None, str | None, float]:
    body = {"model": "gpt-6-astra", "messages": messages, "max_tokens": 20480, "reasoning_effort": "medium"}
    t0, error = time.time(), None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with HTTP.open(request, timeout=900) as reply:
                return json.load(reply)["choices"][0]["message"]["content"], None, round(time.time() - t0, 1)
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read(500).decode(errors='replace')}"
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)[:500]
        time.sleep(30 * (attempt + 1))
    return None, error, round(time.time() - t0, 1)


def ask(args) -> None:
    states = [json.loads(x) for x in (args.out / "states.jsonl").read_text().splitlines()]
    states = [s for s in states if s["ask"]]
    cache = args.out / "replies"
    cache.mkdir(exist_ok=True)
    if args.limit:
        rnd = random.Random(11)
        states = [s for kind in ("same", "kind") for s in rnd.sample([x for x in states if x["kind"] == kind], min(args.limit, sum(x["kind"] == kind for x in states)))]
    todo = [s for s in states if not reply_path(cache, s).exists()]
    print(f"{len(states)} states, {len(todo)} to ask", flush=True)

    def one(s: dict) -> dict:
        reply, error, seconds = ask_teacher(args.url, request_of(s["sample"], s["sources"], s["note"]))
        row = {"state": s["state"], "kind": s["kind"], "reply": reply, "error": error, "seconds": seconds}
        if reply is not None:
            reply_path(cache, s).write_text(json.dumps(row))
        return row

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(one, todo):
            done += 1
            if done % 10 == 0 or row["reply"] is None:
                print(f"{time.strftime('%H:%M:%S')} asked {done}/{len(todo)}, last {row['seconds']} s {row['error'] or ''}"[:300], flush=True)


# -- the verdicts

def checked(reply: str | None, params: dict) -> tuple[dict | None, str]:
    """The reply's call when it passes the checks every label passes (module docstring), else (None, why not)."""
    from activemoma.utils.tool_calls import _parse, _split

    text = reply or ""
    if text.count("Progress:") != 1 or text.count("Thought:") != 1:
        return None, "Progress/Thought blocks"
    if LEAK.search(text):
        return None, "mentions the check"
    calls = _split(text)
    if not calls:
        return None, "no tool call"
    try:
        name, args = _parse(calls[0][1])
    except (ValueError, KeyError, TypeError):
        return None, "malformed tool call"
    if not isinstance(name, str) or not isinstance(args, dict):
        return None, "malformed tool call"
    if name == "done":
        return None, "done()"
    if name not in params or set(args) - set(params[name]):
        return None, f"not a call the skills take ({name})"
    return {"name": name, "arguments": args}, ""


def verdict_of(state: dict, reply: str | None, params: dict) -> tuple[str | None, str, dict | None]:
    """(the tidied target, "", call) for a reply to use, else (None, why not, call or None)."""
    import giveup_probes as gp
    import recover_common as rc
    from activemoma.utils.tool_calls import tidy_tool_reply

    call, why = checked(reply, params)
    if call is None:
        return None, why, None
    stuck = rc.cannot_run(call, state.get("held"))
    if stuck:
        return None, f"cannot run: {stuck}"[:120], call
    if state["kind"] == "same":
        try:
            key = gp.key_text(gp.key_of(call["name"], call["arguments"], state["defaults"]))
        except (TypeError, ValueError, KeyError) as exc:
            return None, f"malformed call: {exc}"[:120], call
        if key not in state["best_keys"]:
            return None, "not a best run", call
    else:
        cat, detail = rc.category(call, state["trigger"], rc.params_of(state["defaults"]), state["x_pos"], place=True)
        if cat != rc.GIVE_UP:
            return None, f"not a give-up ({cat}: {detail})"[:120], call
    return tidy_tool_reply(reply), "", call


def judge(args) -> None:
    from target_common import giveup_kind

    states = [json.loads(x) for x in (args.out / "states.jsonl").read_text().splitlines()]
    params = next((s["params"] for s in states if s["kind"] == "same"), None)
    if params is None:
        raise SystemExit("no gv point: the skills' arguments are read from the gv records")
    cache = args.out / "replies"
    same_dir = args.out / "same"
    (same_dir / "images").mkdir(parents=True, exist_ok=True)
    missing = [s["state"] for s in states if s["ask"] and not reply_path(cache, s).exists()]
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} asked states have no reply (e.g. {missing[:3]}): run ask again")
    verdicts, decisions, n = Counter(), Counter(), 0
    replacements = []
    with (same_dir / "train.jsonl").open("w") as train, (same_dir / "meta.jsonl").open("w") as meta:
        for s in states:
            if not s["ask"]:
                verdicts[s["kind"], s.get("why_not", "not asked")] += 1
                continue
            path = reply_path(cache, s)
            if not path.exists():
                verdicts[s["kind"], "no reply"] += 1
                continue
            reply = json.loads(path.read_text())["reply"]
            target, why, call = verdict_of(s, reply, params)
            verdicts[s["kind"], "used" if target else re.sub(r"\(.*", "", why).strip()] += 1
            if target is None:
                continue
            decisions[s["kind"], giveup_kind(call, s.get("subject") or s.get("trigger", {}).get("subject"))] += 1
            if s["kind"] == "same":
                sample = {"messages": s["sample"]["messages"][:-1] + [{"role": "assistant", "content": target}], "images": []}
                for k, src in enumerate(s["sources"]):
                    rel = f"images/{s['state']}_i{k:02d}{Path(src).suffix}"  # named by the state: a later judge never rebinds a row's images
                    shutil.copy2(src, same_dir / rel)
                    sample["images"].append(rel)
                train.write(json.dumps(sample) + "\n")
                meta.write(json.dumps({"state": s["state"], "id": s["id"], "context": s["context"], "best_gain": s["best_gain"], "call": call}) + "\n")
                n += 1
            else:
                replacements.append({"state": s["state"], "v_index": s["v_index"], "record": s["record"], "old": s["old"], "text": target, "call": call})
    (args.out / "kind_replacements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replacements))
    report = {"verdicts": {f"{k[0]}: {k[1]}": v for k, v in sorted(verdicts.items())}, "decisions": {f"{k[0]}: {k[1]}": v for k, v in sorted(decisions.items())},
              "same_rows": n, "kind_replacements": len(replacements)}
    (args.out / "judge.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "ask", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name == "collect":
            p.add_argument("--allow-incomplete", action="store_true", help="collect before gv is done (a look, never for the labels)")
        if name == "judge":
            p.add_argument("--allow-missing", action="store_true", help="judge with replies missing (a pilot's look)")
        if name == "ask":
            p.add_argument("--url", default="http://127.0.0.1:8112/chat/completions")
            p.add_argument("--limit", type=int, default=0, help="a pilot: this many random states of each kind")
            p.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"collect": collect, "ask": ask, "judge": judge}[args.cmd](args)


if __name__ == "__main__":
    main()
