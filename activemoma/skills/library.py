"""Core evolving skill library that persists across trials.

Skills are extracted from successful trial code, tracked by frequency,
and promoted to the active library when they appear in multiple tasks.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from activemoma.skills.extractor import extract_functions


@dataclass
class Skill:
    """A single reusable skill."""

    name: str
    code: str  # Full function source code
    docstring: str  # Extracted docstring
    occurrences: int  # How many successful trials used this
    source_tasks: list[str]  # Which tasks it was extracted from
    promoted: bool  # Whether it's been promoted to the active library


class SkillLibrary:
    """Evolving skill library that persists across trials.

    Skills are extracted from successful trial code, tracked by frequency,
    and promoted to the active library when they appear in multiple tasks.
    """

    DEFAULT_PATH = Path(".activemoma_skills.json")

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else self.DEFAULT_PATH
        self.skills: dict[str, Skill] = {}
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load skills from disk."""
        if self.path.exists():
            data = json.loads(self.path.read_text())
            for name, info in data.get("skills", {}).items():
                self.skills[name] = Skill(**info)

    def save(self) -> None:
        """Persist skills to disk."""
        data = {
            "skills": {name: asdict(skill) for name, skill in self.skills.items()}
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2))

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract_from_code(self, code: str, task_name: str = "") -> list[str]:
        """Extract function definitions from trial code and update library.

        Returns list of newly discovered function names.
        """
        functions = extract_functions(code)
        new_names: list[str] = []

        for func in functions:
            name = func["name"]
            if name in self.skills:
                # Update existing skill
                skill = self.skills[name]
                skill.occurrences += 1
                if task_name and task_name not in skill.source_tasks:
                    skill.source_tasks.append(task_name)
                # Update code to the latest version
                skill.code = func["code"]
                if func["docstring"]:
                    skill.docstring = func["docstring"]
            else:
                # New skill
                self.skills[name] = Skill(
                    name=name,
                    code=func["code"],
                    docstring=func["docstring"],
                    occurrences=1,
                    source_tasks=[task_name] if task_name else [],
                    promoted=False,
                )
                new_names.append(name)

        return new_names

    # ------------------------------------------------------------------
    # Promotion & querying
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Namespace injection
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Manual management
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of the library."""
        total = len(self.skills)
        promoted = sum(1 for s in self.skills.values() if s.promoted)
        if total == 0:
            return "Skill library is empty."

        lines = [
            f"Skill Library: {total} skills ({promoted} promoted)",
            "-" * 50,
        ]
        for name in sorted(self.skills):
            skill = self.skills[name]
            status = "[promoted]" if skill.promoted else ""
            lines.append(
                f"  {name}: {skill.occurrences} occurrences, "
                f"{len(skill.source_tasks)} tasks {status}"
            )
        return "\n".join(lines)
