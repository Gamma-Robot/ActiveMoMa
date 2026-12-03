"""Turn teacher trials into supervised fine-tuning data for the on-device student.

Every model call a trial makes is saved under <trial>/model_calls/ (see _save_model_calls in
activemoma/utils/launch_utils.py): the exact messages, the images they referenced, the reply, and the
sandbox return code of each code block the reply's program ran. Each kept call becomes one sample whose
input is what the teacher saw and whose target is what it answered, so the student is trained on the
same single-call decisions it makes at test time.

Kept by default: calls from trials that completed the task, whose program ran without error. A repair
call that fixed a failure is kept (its input shows the failure); the failed program before it is not.
- --keep-failed-calls (Guava's rule): also the calls of completed trials whose program failed in a skill, i.e. a
  physical failure the teacher then recovered from. A program that failed on a code error (NameError, a bad
  argument, ...) is never a target (unless --keep-code-errors); it stays visible in the later calls' input.
- --progress-calls: also, from trials that did not complete, the calls whose program raised the task's score
  (e.g. put one more can in the trash can), unless it ended in a code error. Needs the per-block scores that
  trials record (score_after in the saved calls); trials without them contribute nothing here.
- --progress-segments: from trials that did not complete, every call up to the last
  one that raised the score, chosen as in a completed trial, plus a call that raised the score although its
  skill reported a failure. Only the placing call
  raises the score, so --progress-calls alone drops the finds, approaches and picks that led to it, which are the
  physical decisions to learn. Calls after the last rise (e.g. a premature done) are not kept.
Targets are cleaned of imports of modules that do not exist (the executor skips them too), and the teacher's
extra notes (--teacher-notes in activemoma/envs/launch.py) are cut out of the inputs, as is the simulator's exact state a
teacher may get after every call (config teacher_ground_truth, activemoma/utils/ground_truth_notes.py). A reply that
speaks of that state (NOTE_LEAK) is not a target unless --keep-note-leaks: the student never sees it.

For old tool-call trajectories saved with full conversation history, --rebuild-step-context reconstructs
each input with the online StepContext rules. --context-images chooses K (default 3). The teacher originally
saw more history than this reconstructed student input; metadata records the conversion. Already per-step
trajectories should use the default export, which preserves their recorded prompts.

Output (a self-contained directory that can be copied to the training cluster):
    <out>/train.jsonl   ms-swift multimodal format: {"messages": [...], "images": [...]}, with one
                        <image> tag in the text per image, in order; image paths relative to <out>
    <out>/meta.jsonl    one line per sample: source trial, call index, model, latency, token usage
    <out>/images/       the images

Usage:
    python -m activemoma.cli.export_sft_dataset outputs/vlna_edge/<run> --out data/sft/<name>
"""

from __future__ import annotations

import json
import re
import shutil
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import tyro

from activemoma.utils.code_checks import strip_unknown_imports
from activemoma.utils.step_context import IMAGES_KEPT, StepContext
from activemoma.utils.teacher_notes import strip_teacher_notes
from activemoma.utils.tool_calls import tidy_tool_reply

CODE_BLOCK = re.compile(r"(```python\n)(.*?)(```)", re.S)


def clean_reply(reply: str) -> str:
    """A training target without imports of modules that do not exist (the executor skipped them anyway), and a
    tool-call reply cut after its one closed call (tidy_tool_reply)."""
    reply = tidy_tool_reply(reply)
    return CODE_BLOCK.sub(lambda m: m.group(1) + strip_unknown_imports(m.group(2), placeholder=False)[0] + m.group(3),
                          reply)

# A reply that refers to the teacher-only exact state: the student could not have known it.
NOTE_LEAK = re.compile(r"exact (?:simulator )?state|simulator|ground[- ]truth|\[Notes\]|\bnotes? (?:say|show|indicate)",
                       re.I)
EXACT_STATE = "Exact simulator state "

TRIAL_DIR = re.compile(r"trial_(\d+)_sandboxrc_(-?\d+)_reward_([\d.]+)_taskcompleted_(\d)$")


@dataclass
class Args:
    runs: tyro.conf.Positional[list[Path]]
    """Output directories to search (recursively) for trial_* directories."""
    out: Path
    """Dataset directory to create."""
    only_completed: bool = True
    """Use only trials that completed the task."""
    keep_failed_calls: bool = False
    """Also keep calls of completed trials whose program failed in a skill (see the module doc)."""
    keep_code_errors: bool = False
    """With --keep-failed-calls, also keep programs that failed on a code error."""
    progress_calls: bool = False
    """Also keep calls that raised the task's score in trials that did not complete."""
    progress_segments: bool = False
    """In trials that did not complete, keep the calls up to the last one that raised the score (see the module
    doc)."""
    rebuild_step_context: bool = False
    """Rebuild old full-history tool-call prompts with StepContext. Leave off for already per-step runs."""
    context_images: int = IMAGES_KEPT
    """Number of recent views to retain with --rebuild-step-context, including the current view."""
    keep_note_leaks: bool = False
    """Keep replies that speak of the teacher-only exact state (NOTE_LEAK) as targets."""


def latest_trials(runs: list[Path]) -> list[Path]:
    """One directory per trial: the newest of the ones a trial left behind.

    The runner saves artifacts after every code block under a name carrying the result so far, so a trial
    that failed and then recovered leaves several directories; the last one written holds every call.
    """
    newest: dict[tuple[Path, int], Path] = {}
    for run in runs:
        for d in run.rglob("trial_*"):
            m = TRIAL_DIR.match(d.name)
            if not (m and d.is_dir() and (d / "model_calls.json").exists()):
                continue
            key = (d.parent, int(m.group(1)))
            if key not in newest or _mtime(d) > _mtime(newest[key]):
                newest[key] = d
    return [newest[k] for k in sorted(newest)]


def _mtime(trial: Path) -> float:
    return (trial / "model_calls.json").stat().st_mtime


def _text_and_view(message: dict) -> tuple[str, str | None]:
    content = message["content"]
    if isinstance(content, str):
        return content, None
    text = "".join(p["text"] for p in content if p.get("type") == "text")
    images = [p["image_url"]["url"] for p in content if p.get("type") == "image_url"]
    if len(images) > 1:
        raise ValueError("Full-history reconstruction expects at most one camera view per user turn")
    return text, images[0] if images else None


def rebuild_step_messages(messages: list[dict], images_kept: int) -> list[dict]:
    """Use only the history available before this call, including feedback from failed actions.

    Saved image paths belong to this call's directory. Rebuilding from its own messages preserves that
    association and cannot introduce an outcome or view from the target call's future execution.
    """
    if images_kept < 1:
        raise ValueError("context_images must be at least 1")
    history = [m for m in messages if m["role"] != "system"]
    if not history or history[0]["role"] != "user" or len(history) % 2 != 1:
        raise ValueError("Expected a task followed by complete assistant/feedback pairs")
    task, view = _text_and_view(history[0])
    if "\n\nCalls so far, with what each returned:\n" in task:
        raise ValueError("This prompt is already per-step; export it without --rebuild-step-context")
    full_prompt = deepcopy([m for m in messages if m["role"] == "system"])
    for message in full_prompt:
        content = message["content"]
        if isinstance(content, str):
            message["content"] = strip_teacher_notes(content)
        else:
            for part in content:
                if part.get("type") == "text":
                    part["text"] = strip_teacher_notes(part["text"])
    full_prompt.append({"role": "user", "content": strip_teacher_notes(task)})
    context = StepContext(full_prompt, images_kept=images_kept)
    context.add_view(view, "initial view")
    for index in range(1, len(history), 2):
        reply, feedback = history[index:index + 2]
        if reply["role"] != "assistant" or feedback["role"] != "user":
            raise ValueError("Expected alternating assistant replies and user feedback")
        text, view = _text_and_view(feedback)
        output = re.search(r"Output of the last call:\s*```\n(.*?)\n```", text, re.S)
        error = re.search(r"Error:\s*```\n(.*?)\n```", text, re.S)
        if output is None or error is None:
            raise ValueError("Missing saved stdout/stderr feedback; cannot faithfully rebuild this prompt")
        reply_text, _ = _text_and_view(reply)
        context.record(reply_text, output.group(1), error.group(1), view)
    return context.messages()


def to_sample(
    call: dict, call_dir: Path, image_dir: Path, prefix: str,
    *, rebuild_step_context: bool = False, context_images: int = IMAGES_KEPT,
) -> tuple[dict, list[Path]]:
    """One ms-swift sample from a saved call; returns it and the source images it copies."""
    messages, images, sources = [], [], []
    prompt = (rebuild_step_messages(call["messages"], context_images)
              if rebuild_step_context else call["messages"])
    for message in prompt:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    src = call_dir / part["image_url"]["url"]
                    name = f"{prefix}_i{len(images):02d}{src.suffix}"
                    images.append(f"{image_dir.name}/{name}")
                    sources.append(src)
                    parts.append("<image>")
                else:
                    parts.append(part["text"])
            content = "".join(parts)
        messages.append({"role": message["role"], "content": strip_teacher_notes(content)})
    messages.append({"role": "assistant", "content": clean_reply(call["content"])})
    return {"messages": messages, "images": images}, sources


ERROR_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Failure)): ", re.M)
SKILL_ERRORS = ("SkillFailure", "TimeoutError", "TrialTimeoutError")  # physical outcomes, not code mistakes


def error_kind(call: dict, next_call: dict | None) -> str | None:
    """'skill', 'code' or None (no error found) for the error that ended a failed program: from the call's own
    record, or for trials whose calls lack it, from the error block of the next call's feedback turn."""
    text = "\n".join(call.get("stderr") or [])
    if not text and next_call is not None:
        last = next((m for m in reversed(next_call["messages"]) if m["role"] == "user"), None)
        content = last["content"] if last else ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        m = re.search(r"Error:\n```\n(.*?)```", content, re.S)
        text = m.group(1) if m else ""
    found = ERROR_LINE.findall(text)
    if not found:
        return None
    return "skill" if found[-1].split(".")[-1] in SKILL_ERRORS else "code"


def main(args: Args) -> None:
    if args.rebuild_step_context and args.context_images < 1:
        raise ValueError("context_images must be at least 1")
    image_dir = args.out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    n_trials = n_used = n_skipped_calls = n_leaks = 0
    with open(args.out / "train.jsonl", "w") as train, open(args.out / "meta.jsonl", "w") as meta:
        for t, trial in enumerate(latest_trials(args.runs)):
            n_trials += 1
            completed = TRIAL_DIR.match(trial.name).group(4) == "1"
            if args.only_completed and not completed and not (args.progress_calls or args.progress_segments):
                continue
            calls_meta = json.loads((trial / "model_calls.json").read_text())["calls"]
            paths = sorted((trial / "model_calls").glob("call_*.json"))
            calls = [json.loads(path.read_text()) for path in paths]
            last_rise, best = -1, 0.0  # the last call that raised the score
            for k, call in enumerate(calls):
                after = max(call.get("score_after") or [best])
                if after > best + 1e-6:
                    last_rise = k
                best = max(best, after)
            used, score = False, 0.0
            for k, (path, call) in enumerate(zip(paths, calls, strict=True)):
                clean = all(rc == 0 for rc in call.get("sandbox_rc", []))
                kind = None if clean else error_kind(call, calls[k + 1] if k + 1 < len(calls) else None)
                after = max(call.get("score_after") or [score])
                progressed, score = after > score + 1e-6, max(score, after)
                segment = not completed and args.progress_segments and k <= last_rise
                if completed or segment:
                    keep = clean or (args.keep_failed_calls and (kind != "code" or args.keep_code_errors))
                    keep = keep or (segment and progressed and kind != "code")
                else:
                    keep = args.progress_calls and progressed and kind != "code"
                if call["content"] is None or not keep:
                    n_skipped_calls += 1
                    continue
                if not args.keep_note_leaks and NOTE_LEAK.search(clean_reply(call["content"])):
                    n_leaks += 1
                    continue
                sample, sources = to_sample(
                    call, path.parent, image_dir, f"t{t:05d}_c{k:02d}",
                    rebuild_step_context=args.rebuild_step_context, context_images=args.context_images,
                )
                for src, rel in zip(sources, sample["images"], strict=True):
                    shutil.copy2(src, args.out / rel)
                train.write(json.dumps(sample) + "\n")
                info = calls_meta[k] if k < len(calls_meta) else {}
                meta.write(json.dumps({
                    "trial": str(trial),
                    "call": k,
                    "task_completed": completed,
                    "kept_by": "completed" if completed else "progress_segment" if segment else "progress_call",
                    "program": "clean" if clean else f"failed ({kind or 'unknown'} error)",
                    "score_after": after,
                    "model": call["model"],
                    "sandbox_rc": call.get("sandbox_rc", []),
                    "latency_s": info.get("latency_s"),
                    "usage": info.get("usage"),
                    "context": "step" if args.rebuild_step_context else "recorded",
                    "context_images": args.context_images if args.rebuild_step_context else None,
                    "exact_state_notes": EXACT_STATE in json.dumps(call["messages"]),
                }) + "\n")
                used = True
            n_used += used
    with open(args.out / "train.jsonl") as f:
        n_samples = sum(1 for _ in f)
    print(f"{n_trials} trials found, {n_used} used; {n_samples} samples written to {args.out / 'train.jsonl'}, "
          f"{n_skipped_calls} calls skipped (by the rules above, or an empty reply), {n_leaks} replies that speak of "
          f"the teacher-only exact state left out")


if __name__ == "__main__":
    main(tyro.cli(Args))
