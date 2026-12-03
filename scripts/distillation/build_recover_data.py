#!/usr/bin/env python3
"""The labels of the recovery decision at the collected failure states, in two sets that differ only in the label:
  - V (verified): where an executed retry passed, the best one (recover_common.ranked_fixes); where none passed (an
    unrecoverable state), a replan: the teacher's proposed replan when it is one, else a student sample that is one;
  - T (without verification): the teacher's top-ranked proposal, whatever it is.
A sample's prompt is the student's own input at the state. Every record is judged again here
(recover_common.judged_for_build). A label must parse as the harness parses it, hold one Progress and one Thought and
not call done(); it is tidied as the SFT export tidies its targets. Left out: voided points and episodes, states whose
saved input does not match the teacher's question, states where the student's own call did not reproduce, more than
--max-points-per-episode states of an episode, development and test instances.
Writes <out>/V and <out>/T (train.jsonl, images/, meta.jsonl), points.jsonl (every state, used or why not) and
stats.json.

    PYTHONPATH=. activemoma/third_party/b1k/.venv/bin/python scripts/distillation/build_recover_data.py \\
        --root /data/activemoma/outputs/vlna_edge/recover/<collection> --out /data/activemoma/sft/<labels>
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import recover_common as rc
from online_probes_lookahead import question_sha

MAX_POINTS = 5  # kept points per episode (one looping episode gave 8 of 45 points)
TEACHER = ("teacher", "teacher_move_on")  # the candidates that hold a reply to the teacher's question
PROGRESS_LINE = re.compile(r"^[ \t]*(?=Progress:)", re.M)
NO_PROGRESS = "no line starts with Progress:"


def tool_parsers():
    """The harness's reply parsing and tidying (activemoma.utils.tool_calls) when importable, else the simpler fallbacks
    of recover_common (system python, tests)."""
    try:
        from activemoma.utils.tool_calls import _parse, _split, tidy_tool_reply

        def parse(text: str):
            calls = _split(text)
            if not calls:
                return None
            try:
                name, args = _parse(calls[0][1])
            except (ValueError, KeyError, TypeError):
                return None
            return {"name": name, "arguments": args}

        return parse, tidy_tool_reply, "activemoma.utils.tool_calls"
    except ImportError:
        return rc.call_of, rc.trimmed, "recover_common (fallback)"


PARSE, TIDY, PARSER = tool_parsers()


def excluded() -> tuple[set[int], dict[str, set[int]]]:
    """The development pool and the main and held-out sets (decision_rl_data refuses them too)."""
    sys.path.insert(0, str(rc.HERE.parent / "evaluation"))
    from tasks import DEV, tests

    return set(DEV), tests()


def usable(text: str | None) -> tuple[str | None, str]:
    """(the tidied target, "") for a usable reply, else (None, why not)."""
    text = text or ""
    if text.count("Progress:") > 1 or text.count("Thought:") > 1:
        return None, "several Progress/Thought blocks"
    if "Progress:" not in text or "Thought:" not in text:
        return None, "no Progress or Thought"
    call = PARSE(text)
    if call is None:
        return None, "no tool call"
    if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
        return None, "malformed tool call"
    if call["name"] == "done":
        return None, "done() at a recovery point"
    return TIDY(text), ""


def from_progress(text: str | None) -> tuple[str | None, bool]:
    """A teacher's reply from its first line that starts with "Progress:", and whether anything but blanks was dropped
    before it; (None, False) when no line does, a reply that is not used. The teacher starts each reply
    with a line holding only FIX or only MOVE ON (recover_common.QUESTION), and parse_teacher drops that line only when
    MARK reads it: "FIX 1", "1) FIX", "MOVE ON (give up)", a markdown fence or a sentence before it stayed in the reply,
    and usable() and the tidying keep everything before the tool call, so it became part of the V and T targets."""
    m = PROGRESS_LINE.search(text or "")
    if m is None:
        return None, False
    return text[m.end():], bool(text[:m.end()].strip())


def target_of(cand: dict, raw: str | None) -> tuple[str | None, str, bool]:
    """usable() of a candidate's text, a teacher's reply (TEACHER) from its Progress line on (from_progress): (the
    tidied target, why not, whether lines before Progress were dropped). The student's samples, the policy's reply and
    the grid's text answer the policy's own prompt, which asks for no FIX / MOVE ON line: used as written."""
    cut = False
    if cand.get("source") in TEACHER:
        raw, cut = from_progress(raw)
        if raw is None:
            return None, NO_PROGRESS, False
    text, why = usable(raw)
    return text, why, cut and text is not None


def trial_dir(episode: Path) -> Path | None:
    """The episode's trial directory with the most saved model calls, the newest among equals. The harness saves a
    trial after every block into a directory named by that block's rc and score, so an episode has several and only
    the last one written holds every call."""
    trials = [p for p in episode.rglob("trial_*") if (p / "model_calls").is_dir()]
    if not trials:
        return None
    return max(trials, key=lambda p: (sum(1 for _ in (p / "model_calls").glob("call_*.json")), p.stat().st_mtime))


def episode_trial(episode: Path, records: list[dict]) -> Path | None:
    """The trial directory of a collection episode: under the recorded output directory, else (the runner
    writes <instance>/<model>/episode/trial_*, not the recorded <instance>/episode) under the instance."""
    out_dir = next((Path(r["output_dir"]) for r in records if r.get("output_dir")), episode / "episode")
    return trial_dir(out_dir if out_dir.exists() else episode)


def call_at(trial: Path, k: int) -> dict | None:
    path = trial / "model_calls" / f"call_{k:02d}.json"
    return json.loads(path.read_text()) if path.exists() else None


def last_attempt(records: list[dict]) -> int:
    """The line of recover.jsonl where the episode's last attempt starts. After a timeout the runner
    runs the episode again in the same process (trial_attempts: 2) and the probes append that attempt's records with no
    marker. Within an attempt the decision's model call index (CALL_LOG is cleared per attempt) and the prober's block
    count (reset with the episode) grow from one record to the next; a record where either does not starts an
    attempt."""
    start = 0
    for k in range(1, len(records)):
        for key in ("decision_call_index", "block"):
            before, now = records[k - 1].get(key), records[k].get(key)
            if isinstance(before, int) and isinstance(now, int) and now <= before:
                start = k
    return start


def grid_target(record: dict, cand: dict, trial: Path, strict: bool) -> tuple[str | None, int | None, str]:
    """The policy's own reply with its call made the grid's: the reply at the recovery point when it calls the same
    skill on X, else (not strict) its latest earlier reply that does. (target, the call index it came from, why not)."""
    name, kwargs, subject = cand["skill"], cand["kwargs"], record["trigger"]["subject"]
    first = record["decision_call_index"]
    for k in range(first, -1 if not strict else first - 1, -1):
        call = call_at(trial, k)
        if call is None:
            continue
        own = PARSE(call.get("content") or "")
        args = (own or {}).get("arguments")
        if own and own.get("name") == name and isinstance(args, dict) and args.get(rc.SUBJECT[name]) == subject:
            swapped = rc.swap_call(call["content"], name, kwargs, record["defaults"].get(name, {}))
            if swapped is not None:
                return swapped, k, ""
    where = "the policy's reply at the point does not" if strict else "no reply of the policy's"
    return None, None, f"{where} call the same skill on X"


def first_reply(record: dict) -> dict | None:
    teacher = [c for c in record["candidates"] if c.get("source") in ("teacher", "teacher_move_on")
               and c.get("rank") is not None]
    return min(teacher, key=lambda c: c["rank"]) if teacher else None


def reproduced(record: dict, call: dict) -> tuple[bool | None, str]:
    """Whether the policy's own call, where the probe ran it from the saved state as a candidate, did what the
    episode's real call (run after the final restore) did: the same rc and, for its skill, the same pass (approach and
    pick: rc 0; place: rc 0 and the score rose), the real outcome read from the saved model call (sandbox_rc,
    score_after). None when either side is unknown (not run as a candidate, an infrastructure failure, not saved)."""
    own = next((c for c in record.get("candidates") or [] if c.get("source") == "policy" and c.get("executed")), None)
    if own is None or not isinstance(own.get("first"), dict):
        return None, "the policy's own call was not run as a candidate"
    first = own["first"]
    if first.get("rc") is None or rc.infrastructure_error(first):
        return None, "its candidate run hit an infrastructure failure"
    codes, scores = call.get("sandbox_rc") or [], call.get("score_after") or []
    if not codes:
        return None, "the real call's outcome is not saved"
    before = own.get("score_before")
    before = rc.base_score(record) if before is None else float(before)

    def passed(code, score) -> bool:
        return code == 0 and (own.get("skill") != "place" or (score is not None and float(score) > before + 1e-6))

    real_rc, real_score = codes[-1], scores[-1] if scores else None
    same = first.get("rc") == real_rc and passed(first.get("rc"), first.get("score")) == passed(real_rc, real_score)
    return same, f"candidate rc {first.get('rc')} score {first.get('score')}, real rc {real_rc} score {real_score}"


def _rounded(value):
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


def v_key(record: dict, text: str) -> tuple | None:
    """What a V target does, for finding repeats within an episode: X, and the call's skill and setting (an approach,
    pick or place: recover_common.setting_key; anything else: its arguments, numbers to 0.01)."""
    call = PARSE(text)
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        return None
    subject = (record.get("trigger") or {}).get("subject")
    setting = rc.setting_of(call.get("name"), record.get("defaults") or {}, call["arguments"])
    if setting is not None:
        return (subject, *setting)
    return (subject, call.get("name"), json.dumps(_rounded(call["arguments"]), sort_keys=True, default=str))


def reparsed(record: dict) -> tuple[dict, int]:
    """A copy of the record in which each student sample that recover_common.call_of cannot read (strict JSON) but the
    harness parser can (PARSE: single quotes, True, +15, .5, an Action: line) carries the harness's call and arguments
   : the harness would have run that call had the policy written the reply, so judged() reads it as such
    (a fix of X takes the outcome of the candidate with its setting that ran, None when none ran; a give-up is judged
    as one) and not as other (no call), which build_recover_rl's --other-as-zero scores 0. (copy, samples re-read)"""
    out, n = copy.deepcopy(record), 0
    for c in out.get("candidates") or []:
        if not isinstance(c, dict) or c.get("source") != "student_sample" or c.get("executed") \
                or isinstance(c.get("call"), dict) or not isinstance(c.get("reply"), str) \
                or rc.call_of(c["reply"]) is not None:
            continue
        call = PARSE(c["reply"])
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            args = call.get("arguments")
            c.update(call=call, kwargs=args if isinstance(args, dict) else None, reparsed=True)
            n += 1
    return out, n


def judging(record: dict, rejudge: bool = True, judging: str = "v1") -> tuple[dict, dict]:
    """(the record as the builders read it, its verdicts): reparsed()'s copy, with rejudge the candidates
    recover_common.rejudged leaves unknown set to unknown there (recover_common.ranked_fixes reads this copy); the
    verdicts are recover_common.judged_for_build's on it (dead end, rows with cannot_run, "rejudge") plus "reparsed",
    the samples re-read. judging: recover_common.JUDGING, "v1" (the default) or "v2"."""
    rec, n = reparsed(record)
    verdict = rc.judged_for_build(rec, rejudge, judging)
    verdict["reparsed"] = n
    return (rc.rejudged(rec, judging)[0] if rejudge else rec), verdict


def tally(counts: Counter, record: dict, verdict: dict, judging: str = "v1") -> dict:
    """What the builders' second look changed at a judged point, added to counts (candidates made unknown per
    rule, dead ends left unknown, in all and per rule (release_point, no_approach), verdicts that were known and are
    not, give-ups that cannot run, samples re-read); the point's own share for points.jsonl (empty when nothing
    changed). judging v2 also counts the rows the alias rule made other and each point's dead end before (the probes'
    candidates) and after (rejudge_stats reports them)."""
    info = verdict["rejudge"]
    counts["points"] += 1
    for why in info["unknown"].values():
        counts[f"unknown {why.split(':', 1)[0]}"] += 1
    before = rc.dead_end(record) if record.get("candidates") else None
    became = before is not None and verdict["dead_end"] is None
    cannot = {c.get("order"): row["cannot_run"] for c, row in zip(record.get("candidates") or [],
                                                                  verdict["candidates"], strict=True)
              if row.get("cannot_run")}
    counts["dead_end_unknown"] += info["dead_end_unknown"]
    if info["dead_end_unknown"]:
        counts[f"dead_end_unknown {info['dead_end_why'].split(':', 1)[0]}"] += 1
    counts["dead_end_became_unknown"] += became
    counts["give_ups_cannot_run"] += len(cannot)
    counts["samples_reparsed"] += verdict.get("reparsed", 0)
    if judging != "v1":
        counts["alias_other"] += sum(str(row.get("why") or "").startswith(rc.ALIAS) for row in verdict["candidates"])
        counts[f"from_to {before}->{verdict['dead_end']}"] += 1
    out = {"unknown": info["unknown"], "dead_end_unknown": info["dead_end_unknown"],
           "dead_end_why": info["dead_end_why"], "dead_end_was": before, "cannot_run": cannot,
           "reparsed": verdict.get("reparsed", 0)}
    return out if info["unknown"] or info["dead_end_unknown"] or became or cannot or out["reparsed"] else {}


def rejudge_stats(counts: Counter, rejudge: bool, judging: str = "v1") -> dict:
    """stats.json's account of tally()'s counts over the judged points; judging v2 adds its rules (posture, handoff;
    pick_grid), the rows its alias rule made other and the dead ends from (the probes' candidates) to (the verdict)."""
    v2 = judging != "v1"
    out = {"rejudge": rejudge, "points_judged": counts["points"],
           "candidates_unknown": {rule: counts[f"unknown {rule}"] for rule in (rc.RELEASE_POINT, rc.GRASP_INDEX)
                                  + ((rc.POSTURE, rc.HANDOFF) if v2 else ())},
           "dead_end_unknown": counts["dead_end_unknown"],
           "dead_end_unknown_by_rule": {rule: counts[f"dead_end_unknown {rule}"]
                                        for rule in (rc.RELEASE_POINT, rc.NO_APPROACH) + ((rc.PICK_GRID,) if v2 else ())},
           "dead_end_became_unknown": counts["dead_end_became_unknown"],
           "give_ups_cannot_run": counts["give_ups_cannot_run"], "samples_reparsed": counts["samples_reparsed"]}
    if v2:
        out.update(judging=judging, alias_other=counts["alias_other"],
                   dead_end_from_to={k.split(" ", 1)[1]: v for k, v in sorted(counts.items())
                                     if k.startswith("from_to ")})
    return out


def labels(record: dict, verdict: dict, trial: Path, strict: bool) -> tuple[dict | None, dict | None, list[str]]:
    """The V and T targets of one recovery point ({"text", "source", "kind", ...} or None) and why one is missing; the
    record and its verdicts as judging() gives them."""
    rows = {c["order"]: row for c, row in zip(record["candidates"], verdict["candidates"], strict=True)}
    why = []
    t = None
    first = first_reply(record)
    if first is None:
        why.append("T: the teacher gave no reply")
    else:
        text, reason, cut = target_of(first, first.get("reply"))
        if text is None:
            why.append(f"T: the teacher's first reply is not usable ({reason})")
        else:
            row = rows[first["order"]]
            t = {"text": text, "source": first["source"], "kind": first.get("kind"), "rank": first["rank"],
                 "category": row["category"], "passed": row["outcome"] if row["category"] == rc.FIX else None,
                 "stripped": cut, "kind_inferred": first.get("kind_inferred"), "raw": first.get("reply")}
    v = None
    for cand in rc.ranked_fixes(record):
        came_from = None
        if cand["source"] == "grid":
            raw, came_from, reason = grid_target(record, cand, trial, strict)
        else:
            raw, reason = cand.get("reply"), ""
        text, bad, cut = target_of(cand, raw) if raw is not None else (None, reason, False)
        if text is not None:
            v = {"text": text, "source": cand["source"], "kind": "fix", "category": rc.FIX, "rank": cand.get("rank"),
                 "order": cand["order"], "grid_reply_from": came_from, "stripped": cut, "raw": raw}
            break
        why.append(f"V: passing {cand['source']} candidate {cand['order']} has no usable text ({bad})")
    dead = verdict["dead_end"]
    if v is None and dead is True:  # a real give-up: the teacher's move-on if it is one, else a student sample's
        def rank(c: dict) -> int:
            return c["rank"] if c.get("rank") is not None else 99

        cands = record["candidates"]
        pool = sorted((c for c in cands if c.get("source") == "teacher_move_on"), key=rank) + \
            sorted((c for c in cands if c.get("source") == "student_sample"), key=rank)
        for c in pool:
            row = rows[c["order"]]
            if row["category"] != rc.GIVE_UP:
                if c["source"] == "teacher_move_on":
                    why.append(f"V: the teacher's move-on (rank {c.get('rank')}) is not a give-up ({row['why']})")
                continue
            if row.get("cannot_run"):  # not a valid label, the next give-up in the pool is tried
                why.append(f"V: the {c['source']} give-up (rank {c.get('rank')}) cannot run ({row['cannot_run']})")
                continue
            text, reason, cut = target_of(c, c.get("reply"))
            if text is not None:
                v = {"text": text, "source": c["source"], "kind": "give_up", "category": rc.GIVE_UP,
                     "rank": c.get("rank"), "order": c["order"], "grid_reply_from": None, "stripped": cut,
                     "raw": c.get("reply")}
                break
            why.append(f"V: the {c['source']} give-up (rank {c.get('rank')}) is not usable ({reason})")
        if v is None:
            why.append("V: a verified dead end without a usable give-up reply")
    elif v is None and dead is None:
        why.append(f"V: no verdict on the dead end ({verdict['rejudge']['dead_end_why']})"
                   if verdict["rejudge"]["dead_end_unknown"] else "V: no fix with a known outcome")
    elif v is None:
        why.append("V: no passing fix with a usable text")
    return v, t, why


def episodes(roots: list[Path]) -> list[Path]:
    return sorted({p.parent.parent for root in roots for p in root.glob("*/instance_*/probes/recover.jsonl")})


def instance_of(episode: Path) -> int:
    return int(episode.name.split("_")[-1])


def refuse_tests(found: list[Path], refuse) -> None:
    dev, test = refuse if refuse is not None else excluded()
    for episode in found:
        if instance_of(episode) in dev or instance_of(episode) in test.get(episode.parent.name, set()):
            raise SystemExit(f"{episode}: a development or test instance")


def check_sets(out: Path) -> dict[str, int]:
    """The lines of V's and T's train.jsonl and meta.jsonl; exits when there are none or they differ: an
    empty build, or V and T on different points, is no dataset to train on or to compare the two labels with."""
    sizes = {}
    for label in ("V", "T"):
        for name in ("train.jsonl", "meta.jsonl"):
            path = out / label / name
            sizes[f"{label}/{name}"] = sum(1 for line in path.read_text().splitlines() if line.strip()) \
                if path.exists() else 0
    if min(sizes.values()) == 0 or len(set(sizes.values())) > 1:
        raise SystemExit(f"{out}: not a dataset, the sets have {sizes} lines (V and T must have the same number, at "
                         f"least 1); points.jsonl and stats.json there say why")
    return sizes


def build(roots: list[Path], out: Path, to_sample, keep_void_points: bool = False, strict_grid: bool = True,
          refuse=None, max_points: int = MAX_POINTS, rejudge: bool = True, judging_version: str = "v1",
          exclude_scenes: set | None = None) -> dict:
    """Writes the two sets and the listings; returns the statistics. refuse: (development ids, {task: test ids}),
    default the real sets (excluded()). rejudge: the builders' second look (judging). judging_version:
    recover_common.JUDGING, "v1" (default) or "v2".
    exclude_scenes: (task, instance) scenes whose episodes are skipped (for the paper's labels, the 42 decision-test scenes); both new
    options leave the default output unchanged. Exits after writing stats.json when the sets are empty or of different
    sizes (check_sets)."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; a dataset is written once")
    if judging_version not in rc.JUDGING:
        raise SystemExit(f"unknown judging {judging_version!r}; one of {rc.JUDGING}")
    if judging_version != "v1" and not rejudge:
        raise SystemExit("judging v2 needs the second look (rejudge)")
    found = episodes(roots)
    skipped = 0
    if exclude_scenes:
        kept_eps = [e for e in found if (e.parent.name, int(e.name.split("_")[-1])) not in exclude_scenes]
        skipped, found = len(found) - len(kept_eps), kept_eps
    refuse_tests(found, refuse)
    for label in ("V", "T"):
        (out / label / "images").mkdir(parents=True, exist_ok=True)
    files = {label: (open(out / label / "train.jsonl", "w"), open(out / label / "meta.jsonl", "w"))
             for label in ("V", "T")}
    counts: dict[str, Counter] = defaultdict(Counter)
    n = 0
    with open(out / "points.jsonl", "w") as listing:
        for episode in found:
            task, instance = episode.parent.name, episode.name
            void = (episode / "probes" / "void.json").exists()
            counts["episodes"]["void" if void else "kept"] += 1
            counts["episodes"]["teacher_failed"] += (episode / "probes" / "teacher_failed.json").exists()
            records = [json.loads(line) for line in (episode / "probes" / "recover.jsonl").read_text().splitlines()
                       if line.strip()]
            start = last_attempt(records)
            counts["episodes"]["restarted"] += start > 0
            trial = episode_trial(episode, records[start:])
            kept, kept_keys = 0, set()
            for k, record in enumerate(records):
                counts["points"]["all"] += 1
                trigger = record.get("trigger") or {}
                point = {"episode": str(episode), "task": task, "instance": instance, "line": k,
                         "decision_call_index": record.get("decision_call_index"), "trigger": trigger.get("kind"),
                         "skill": trigger.get("skill")}
                if start:  # the attempts share trial directories (named by trial, rc and score): worth a look
                    point["attempt_start"] = start
                why, used, rule = [], False, None
                context = None if trial is None or record.get("decision_call_index") is None or k < start else \
                    trial / "model_calls" / f"call_{record['decision_call_index']:02d}.json"
                call = json.loads(context.read_text()) if context is not None and context.exists() else None
                if k < start:
                    rule = "earlier attempt"
                    why.append(f"the episode ran again after a timeout; its last attempt starts at line {start}")
                elif record.get("void"):
                    rule = "void point"
                    why.append("the restore before it differed (void)")
                elif void and not keep_void_points:
                    rule = "void episode"
                    why.append("its episode ended void")
                elif call is None:
                    rule = "model call not saved"
                    why.append("the decision's model call is not saved")
                elif question_sha(call["messages"]) != record.get("question_sha256"):
                    rule = "prompt differs from the teacher's question"
                    why.append("the saved prompt is not the one the teacher was asked with")
                else:
                    same, note = reproduced(record, call)
                    point["reproduced"] = same
                    counts["reproduced"][str(same)] += 1
                    if same is False:
                        rule = "own call not reproduced"
                        why.append(f"the policy's own call did not do what the episode's call did ({note})")
                if rule is None:
                    counts["points"]["usable"] += 1
                    view, verdict = judging(record, rejudge, judging_version)
                    dead = verdict["dead_end"]
                    point["dead_end"] = dead
                    counts["dead_end_usable"][str(dead)] += 1
                    second = tally(counts["second_look"], record, verdict, judging_version)
                    if second:
                        point["second_look"] = second
                    v, t, missing = labels(view, verdict, trial, strict_grid)
                    why += missing
                    for label in ("V", "T"):  # teacher texts refused, no line starts with Progress:
                        counts["teacher_text"][f"{label} {NO_PROGRESS}"] += sum(
                            w.startswith(f"{label}:") and NO_PROGRESS in w for w in missing)
                    point.update(v=v and {key: v[key] for key in v if key != "raw"},
                                 t=t and {key: t[key] for key in t if key != "raw"})
                    key = v_key(record, v["text"]) if v is not None else None
                    if v is None or t is None:
                        rule = "no V label" if v is None else "no T label"
                        if v is None:
                            counts["no_v"][next((w for w in reversed(missing) if w.startswith("V:")), "V: ?")] += 1
                    elif key is not None and key in kept_keys:
                        rule = "repeats an earlier kept point's V call"
                        why.append(f"its V call repeats an earlier kept point of the episode: {key}")
                    elif kept >= max_points:
                        rule = "over the per-episode cap"
                        why.append(f"the episode has {max_points} kept points already")
                    else:
                        kept += 1
                        kept_keys.add(key)
                        used, same = True, v["text"] == t["text"]
                        counts["dead_end"][str(dead)] += 1
                        counts["v_vs_t"]["same" if same else "different"] += 1
                        counts["v_source"][f"{v['source']}:{v['kind']}"] += 1
                        counts["t_kind"][str(t["kind"])] += 1
                        counts["t_kind_inferred"][str(t["kind_inferred"])] += 1  # no FIX / MOVE ON line read
                        counts["teacher_text"]["V stripped"] += v["stripped"]
                        counts["teacher_text"]["T stripped"] += t["stripped"]
                        counts["t_category"][t["category"]] += 1
                        counts["t_verified"][str(t.get("passed")) if t["category"] == rc.FIX else t["category"]] += 1
                        counts["by_task"][task] += 1
                        counts["by_kind"][f"{point['skill']}:{point['trigger']}"] += 1
                        point["v_equals_t"] = same
                        for label, target in (("V", v), ("T", t)):
                            sample, sources = to_sample({"messages": call["messages"], "content": target["text"]},
                                                        context.parent, out / label / "images",
                                                        f"{label.lower()}{n:05d}")
                            for src, rel in zip(sources, sample["images"], strict=True):
                                shutil.copy2(src, out / label / rel)
                            train, meta = files[label]
                            train.write(json.dumps(sample) + "\n")
                            meta.write(json.dumps({
                                "context": str(context), "label": label, "point": n, "task": task,
                                "trigger": point["trigger"], "source": target["source"], "kind": target["kind"],
                                "category": target["category"], "rank": target.get("rank"),
                                "grid_reply_from": target.get("grid_reply_from"), "dead_end": dead,
                                "tidied": target["text"] != target.get("raw"), "stripped": target["stripped"],
                                "record": f"{episode / 'probes' / 'recover.jsonl'}:{k}"}) + "\n")
                        n += 1
                if rule is not None:
                    counts["removed"][rule] += 1
                point.update(used=used, removed_by=rule, why_not=why)
                listing.write(json.dumps(point, default=str) + "\n")
    for train, meta in files.values():
        train.close()
        meta.close()
    known = counts["dead_end"]["True"] + counts["dead_end"]["False"]
    both = counts["v_vs_t"]["same"] + counts["v_vs_t"]["different"]
    inferred, teacher = counts["t_kind_inferred"], counts["teacher_text"]
    told = inferred["True"] + inferred["False"]  # "None": a record older than the probes' kind_inferred
    options = {"keep_void_points": keep_void_points, "strict_grid": strict_grid, "max_points_per_episode": max_points,
               "rejudge": rejudge}
    if judging_version != "v1":  # only then, so that a default build writes what it wrote before
        options["judging"] = judging_version
    if exclude_scenes:
        options["exclude_scenes"] = len(exclude_scenes)
        options["episodes_skipped_for_excluded_scenes"] = skipped
    stats = {"parser": PARSER, "options": options,
             "episodes": dict(counts["episodes"]), "recovery_points": counts["points"]["all"],
             "earlier_attempt_records": counts["removed"]["earlier attempt"],
             "second_look": rejudge_stats(counts["second_look"], rejudge, judging_version),
             "kept_points": n, "removed": dict(counts["removed"]), "no_v": dict(counts["no_v"]),
             "usable_points": counts["points"]["usable"], "reproduced": dict(counts["reproduced"]),
             "samples_per_set": n,
             "dead_end_share": round(counts["dead_end"]["True"] / known, 3) if known else None,
             "dead_end": dict(counts["dead_end"]), "dead_end_usable": dict(counts["dead_end_usable"]),
             "v_differs_from_t_share": round(counts["v_vs_t"]["different"] / both, 3) if both else None,
             "v_source": dict(counts["v_source"]), "t_kind": dict(counts["t_kind"]),
             "t_category": dict(counts["t_category"]), "t_first_choice_passed": dict(counts["t_verified"]),
             # targets written whose teacher reply lost lines before Progress (from_progress), teacher
             # texts refused for having no line that starts with it (at the usable points: each V candidate tried,
             # each point's T), and how many T replies (rank 0) had their kind inferred, no FIX / MOVE ON line read
             "teacher_text": {"stripped": {label: teacher[f"{label} stripped"] for label in ("V", "T")},
                              "no_progress_line": {label: teacher[f"{label} {NO_PROGRESS}"] for label in ("V", "T")},
                              "t_kind_inferred": dict(inferred),
                              "t_kind_inferred_share": round(inferred["True"] / told, 3) if told else None},
             "by_task": dict(counts["by_task"]), "by_kind": dict(counts["by_kind"])}
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    check_sets(out)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, nargs="+", required=True, help="collection roots: <root>/<task>/instance_*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-void-points", action="store_true",
                        help="keep the points of a void episode before its void one (default: the episode is left out)")
    parser.add_argument("--strict-grid", action="store_true", help="(the default) grid targets only from the reply at "
                                                                    "the point")
    parser.add_argument("--lenient-grid", action="store_true",
                        help="grid targets also from the policy's latest earlier reply on X (the old behaviour)")
    parser.add_argument("--max-points-per-episode", type=int, default=MAX_POINTS)
    parser.add_argument("--no-rejudge", dest="rejudge", action="store_false",
                        help="keep the probes' outcomes (without recover_common.rejudged)")
    parser.add_argument("--judging", choices=list(rc.JUDGING), default="v1",
                        help="judging version; v2 for the paper's labels")
    parser.add_argument("--exclude-scenes", type=Path,
                        help="skip the episodes of these scenes: a json with \"scenes\" [[task, instance], ...] "
                             "(the decision test's scenes for the paper's labels) or a groups.jsonl")
    args = parser.parse_args()
    from activemoma.cli.export_sft_dataset import to_sample

    if PARSER != "activemoma.utils.tool_calls":
        raise SystemExit("activemoma.utils.tool_calls is not importable: set PYTHONPATH as in the docstring")
    exclude = None
    if args.exclude_scenes:
        text = args.exclude_scenes.read_text()
        if args.exclude_scenes.suffix == ".jsonl":
            exclude = {(g["task"], int(g["instance"])) for g in map(json.loads, text.splitlines()) if g}
        else:
            exclude = {(t, int(i)) for t, i in json.loads(text)["scenes"]}
        if not exclude:
            raise SystemExit(f"no scenes in {args.exclude_scenes}")
    stats = build(args.root, args.out, to_sample, args.keep_void_points, not args.lenient_grid,
                  max_points=args.max_points_per_episode, rejudge=args.rejudge, judging_version=args.judging,
                  exclude_scenes=exclude)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
