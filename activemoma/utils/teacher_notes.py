"""Notes for a teacher in the task prompt, kept out of the student's data (as Guava's long collection prompt is).

Data collection can add notes to the task prompt (activemoma/envs/launch.py --teacher-notes, e.g. "the skills are already
defined; do not import them"). They sit between two markers, and activemoma/cli/export_sft_dataset.py cuts them out, so
the student is trained, and evaluated, on the plain task prompt.
"""

from __future__ import annotations

import re

TEACHER_NOTES_BEGIN = "[Notes]"
TEACHER_NOTES_END = "[End of notes]"
_BLOCK = re.compile(r"\n*" + re.escape(TEACHER_NOTES_BEGIN) + r"\n.*?\n" + re.escape(TEACHER_NOTES_END), re.S)


def add_teacher_notes(text: str, notes: str) -> str:
    return f"{text}\n\n{TEACHER_NOTES_BEGIN}\n{notes.strip()}\n{TEACHER_NOTES_END}"


def strip_teacher_notes(text: str) -> str:
    return _BLOCK.sub("", text)
