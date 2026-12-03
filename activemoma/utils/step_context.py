"""Per-step prompts for long tool-call episodes.

With chat_history every model call re-sends the whole conversation: every earlier reply, tool output and camera
image, about 450 tokens a call, 23K tokens after 45 calls of the three-can task. Here each call instead gets one
rebuilt prompt:

    the task prompt (tool documentation and task)
    Calls so far: a numbered log of the tool calls, one line each, with what each returned (written by the harness
        from the tools' own reports and errors, not by the model)
    Your last progress note: the Progress line of the model's previous reply
    the last IMAGES_KEPT camera views, oldest first, the last one current

so the prompt stays at a few thousand tokens however long the episode runs, and SFT and RL can train each step on
exactly the prompt it was generated from. Long-horizon agents that train with RL keep such a window of images with
a short text history; REAL (arXiv 2607.13653) rebuilds one
prompt per step the same way.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from activemoma.utils.teacher_notes import add_teacher_notes
from activemoma.utils.tool_calls import tool_call_code

IMAGES_KEPT = 3  # camera views in a prompt, the current one included
RESULT_CHARS = 400  # a call's line in the log is cut to this many characters
PROGRESS_CHARS = 300
TASK_DONE_SENTINEL = "[[TASK_DONE]]"

# Closing instruction of a step prompt (TOOL_CALL_CLOSING's counterpart for rebuilt prompts).
STEP_CLOSING = (
    "Reply with Progress, Thought and the next <tool_call>; call done once the tools have confirmed that the task "
    "is complete."
)
_INITIAL_IMAGE_NOTE = "\n\nIncluded below is an image of the initial state of the environment."
_EXCEPTION = re.compile(r"^(?:[A-Za-z_][\w.]*\.)?([A-Za-z_]\w*(?:Error|Exception|Failure|Limit)): (.*)$")


def summarize_result(stdout: str, stderr: str) -> str:
    """One line for a call's result: the tools' own report lines ("[pick] holding ..."), then the error that
    stopped the call, without its traceback ("SkillFailure: place: ... landed beside ...")."""
    parts = [line.strip() for line in (stdout or "").splitlines()
             if line.strip().startswith("[") and not line.strip().startswith(TASK_DONE_SENTINEL)]
    error = None
    for line in reversed((stderr or "").splitlines()):
        m = _EXCEPTION.match(line.strip())
        if m:
            error = f"{m.group(1)}: {m.group(2)}"
            break
    if error is None and (stderr or "").strip():
        error = (stderr or "").strip().splitlines()[-1].strip()
    if error:
        parts.append(error)
    text = " | ".join(parts) if parts else "ok"
    return text if len(text) <= RESULT_CHARS else text[: RESULT_CHARS - 3] + "..."


def progress_note(reply: str) -> str:
    """The Progress line of a reply, or "" when it has none."""
    m = re.search(r"Progress:\s*(.+?)(?=\n\s*Thought:|<tool_call>|$)", reply or "", re.S)
    if not m:
        return ""
    note = " ".join(m.group(1).split())
    return note if len(note) <= PROGRESS_CHARS else note[: PROGRESS_CHARS - 3] + "..."


def call_text(reply: str) -> str:
    """The tool call a reply made, as the Python call the harness ran."""
    code = tool_call_code(reply)
    if code is None:
        return "(no <tool_call> in the reply)"
    return code.strip().splitlines()[-1]  # without the harness's note on extra calls


class StepContext:
    """The state a step prompt is rebuilt from: the task prompt, the call log, the last progress note and the
    recent camera views."""

    def __init__(self, full_prompt: list[dict[str, Any]], images_kept: int = IMAGES_KEPT) -> None:
        """``full_prompt``: the env's prompt (system message and the task's user message), with or without the
        initial image the trial loop attaches; images in it are dropped (add_view adds the views)."""
        self.system = [copy.deepcopy(m) for m in full_prompt if m["role"] == "system"]
        user = full_prompt[-1]["content"]
        texts = [user] if isinstance(user, str) else [p["text"] for p in user if p.get("type") == "text"]
        self.task_text = "".join(texts).replace(_INITIAL_IMAGE_NOTE, "")
        self.images_kept = images_kept
        self.calls: list[tuple[str, str]] = []
        self.views: list[tuple[str, str]] = []  # (label, image URL)
        self.progress = ""
        # A teacher's notes for the next call only (the simulator's exact state, activemoma/utils/ground_truth_notes.py),
        # between the teacher-notes markers so that the SFT export cuts them out.
        self.notes = ""

    def add_view(self, url: str | None, label: str) -> None:
        if url:
            self.views.append((label, url))

    def record(self, reply: str, stdout: str, stderr: str, view_url: str | None) -> None:
        """Log the call a reply made and what it returned, and the camera view after it."""
        self.calls.append((call_text(reply), summarize_result(stdout, stderr)))
        self.progress = progress_note(reply) or self.progress
        self.add_view(view_url, f"after call {len(self.calls)}")

    def messages(self) -> list[dict[str, Any]]:
        """The prompt for the next model call (OpenAI chat format, images as image_url parts)."""
        log = "\n".join(f"{k}) {call} -> {result}" for k, (call, result) in enumerate(self.calls, 1))
        text = (f"{self.task_text}\n\nCalls so far, with what each returned:\n{log or '(none yet)'}\n\n"
                f"Your last progress note: {self.progress or '(none yet)'}")
        if self.notes:
            text = add_teacher_notes(text, self.notes)
        views = self.views[-self.images_kept:]
        parts: list[dict[str, Any]] = []
        if views:
            text += (f"\n\nThe last {len(views)} camera view(s), oldest first; the last one is the current view:"
                     if len(views) > 1 else "\n\nThe current camera view:")
        parts.append({"type": "text", "text": text})
        for label, url in views:
            parts.append({"type": "text", "text": f"\n[{label}]"})
            parts.append({"type": "image_url", "image_url": {"url": url}})
        parts.append({"type": "text", "text": f"\n{STEP_CLOSING}"})
        return copy.deepcopy(self.system) + [{"role": "user", "content": parts}]
