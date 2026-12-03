"""Checks on a generated program before it runs.

Imports of modules that do not exist are dropped before execution. The skills are globals of the program, but
models now and then write `from skills import pick` or `import robot_skills`; that one line used to fail the whole
program, costing a model call and its replanning round. Dropping it lets the rest run, and the note printed by the
executor tells the model the import was not needed. Applied the same way to every model (teacher, student,
baselines), and to the SFT export's training targets.
"""

from __future__ import annotations

import ast
import importlib.util


def _missing(module: str | None) -> bool:
    if not module:  # relative import: nothing to find
        return True
    try:
        return importlib.util.find_spec(module.split(".")[0]) is None
    except (ImportError, ValueError):
        return True


def strip_unknown_imports(code: str, placeholder: bool = True) -> tuple[str, list[str]]:
    """The program without its imports of missing modules, and the removed lines. Each import becomes `pass`
    (placeholder, for running it) or is deleted where the program still parses without it (for training targets)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []  # left to fail as written, so the model sees its syntax error
    lines = code.splitlines()
    removed, placeholders = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            missing = any(_missing(alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            missing = node.level > 0 or _missing(node.module)
        else:
            continue
        if not missing:
            continue
        first, last = node.lineno - 1, (node.end_lineno or node.lineno) - 1
        if lines[first][: node.col_offset].strip() or lines[last][node.end_col_offset or 0:].strip(" ;\t"):
            continue  # shares its line with other code: left to fail as written
        removed.append("\n".join(lines[first:last + 1]).strip())
        indent = lines[first][: len(lines[first]) - len(lines[first].lstrip())]
        lines[first] = indent + "pass"
        placeholders.append(first)
        for i in range(first + 1, last + 1):
            lines[i] = None  # continuation lines of a multi-line import
    lines = [line for line in lines if line is not None] if not placeholders else lines
    if not removed:
        return code, []
    tail = "\n" if code.endswith("\n") else ""
    if not placeholders or placeholder:
        return "\n".join(line for line in lines if line is not None) + tail, removed
    for i in sorted(placeholders, reverse=True):  # delete each `pass` that the program can do without
        trial = lines[:i] + [None] + lines[i + 1:]
        try:
            ast.parse("\n".join(line for line in trial if line is not None))
        except SyntaxError:
            continue
        lines = trial
    return "\n".join(line for line in lines if line is not None) + tail, removed
