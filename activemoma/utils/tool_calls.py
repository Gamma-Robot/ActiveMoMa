"""Replies made of a tool call instead of a program (reply_format: tool_call in a config), as REAL (arXiv 2607.13653)
and Guava (arXiv 2606.18363) have their agents act: each reply holds a short progress note and reasoning, then one
call in Qwen's native tool-call form,

    <tool_call>{"name": "approach", "arguments": {"object_name": "can of soda", "distance": 0.7}}</tool_call>

The harness runs it as the Python call of the same skill (approach(object_name='can of soda', distance=0.7)), so
the skills, the executor, the feedback turns and the SFT export are the same as for programs.
"""

from __future__ import annotations

import ast
import json
import keyword
import re

TOOL_CALL_OPEN = re.compile(r"<tool_call>\s*")
_NEXT_TAG = re.compile(r"</?tool_call>")
_DECODER = json.JSONDecoder()
_JSON_WORDS = {"true": "True", "false": "False", "null": "None"}
_ACTION = re.compile(r"^[ \t]*Action:[ \t]*(.*)$", re.M)


def _action_literal(text: str) -> str:
    """Normalize one explicit Action: call without evaluating model-generated expressions."""
    try:
        call = ast.parse(text.strip(), mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError("expected one named tool call")
        if call.args and call.keywords:
            raise ValueError("use all keyword arguments or a positional argument list")
        if any(k.arg is None for k in call.keywords):
            raise ValueError("argument unpacking is not supported")
        if len({k.arg for k in call.keywords}) != len(call.keywords):
            raise ValueError("duplicate keyword arguments")
        args = (
            {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            if call.keywords else [ast.literal_eval(arg) for arg in call.args]
        )
        normalized = json.dumps(
            {"name": call.func.id, "arguments": args}, ensure_ascii=False, allow_nan=False,
        )
        if json.loads(normalized)["arguments"] != args:
            raise ValueError("arguments must round-trip without changing their types")
        return normalized
    except (ValueError, TypeError, SyntaxError):
        # Preserve the invalid payload for the regular tool-call error feedback.
        return text


def _split(text: str) -> list[tuple[int, str]]:
    """Opening position and payload of tagged calls, or explicit literal Action: lines.

    The call is the JSON object right after the tag. GPT-6 leaves out </tool_call> now and then, follows the
    object with stray characters, or goes on with the progress notes and calls of the next turns, so the end tag
    is not needed; text that does not start with a JSON object runs up to the next tag (or the end of the reply).
    """
    calls = []
    for m in TOOL_CALL_OPEN.finditer(text):
        try:
            end = _DECODER.raw_decode(text, m.end())[1]
        except ValueError:
            nxt = _NEXT_TAG.search(text, m.end())
            end = nxt.start() if nxt else len(text)
        calls.append((m.start(), text[m.end():end].strip()))
    if calls:
        return calls
    return [(m.start(), _action_literal(m.group(1))) for m in _ACTION.finditer(text)]


def _loads(text: str):
    """JSON, or failing that a Python literal: sampled replies write +15, .5, single quotes or True now and then
    (none at temperature 0, often at 0.8), and a call that means the same thing is run rather than refused."""
    try:
        return json.loads(text)
    except ValueError as json_error:
        py = re.sub(r"\b(true|false|null)\b", lambda m: _JSON_WORDS[m.group(1)], text)
        try:
            return ast.literal_eval(py)
        except (ValueError, SyntaxError):
            raise json_error from None


def _parse(call_text: str) -> tuple[str, object]:
    """The tool name and arguments of a call's text; raises ValueError, KeyError or TypeError when malformed."""
    call = _loads(call_text)
    name, args = call["name"], call.get("arguments", {})
    if isinstance(args, str):  # some models send the arguments as a JSON string
        args = _loads(args)
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"tool name {name!r} is not a name")
    return name, args


# Closing instruction of a feedback turn for tool-call replies, in place of the REGENERATE/FINISH request.
TOOL_CALL_CLOSING = (
    "Based on the output, any error and the image above, reply with Progress, Thought and the next "
    "<tool_call>; call done once the tools have confirmed that the task is complete."
)


def tool_call_code(text: str | None, *, required: bool = False) -> str | None:
    """The first tagged or explicit Action: call, using literal arguments only.

    A malformed call becomes a statement that raises, so the model is told what was wrong instead of the reply
    being taken as the end of the episode. With required=True, an absent call also
    becomes error feedback instead of being treated as FINISH or executable prose.
    """
    found = [call for _, call in _split(text or "")]
    if not found:
        if required:
            message = (
                'missing tool call: reply with Progress, Thought and '
                '<tool_call>{"name": ..., "arguments": {...}}</tool_call>; '
                'use the done tool to finish, not plain FINISH'
            )
            return f"raise ValueError({message!r})"
        return None
    try:
        name, args = _parse(found[0])
        if isinstance(args, dict):
            bad = [k for k in args
                   if not (isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k))]
            if bad:
                raise ValueError(f"argument names {bad} are not names")
            params = ", ".join(f"{k}={v!r}" for k, v in args.items())
        elif isinstance(args, list):
            params = ", ".join(repr(v) for v in args)
        else:
            raise ValueError("arguments must be an object of argument names to values")
    except (ValueError, KeyError, TypeError) as exc:
        message = (f"the tool call {found[0][:300]} is not of the form {{\"name\": ..., \"arguments\": {{...}}}} in "
                   f"JSON ({type(exc).__name__}: {exc})")
        return f"raise ValueError({message!r})"
    code = f"{name}({params})"
    if len(found) > 1:
        code = f"print('[harness] a reply runs one tool call; only the first of {len(found)} was run')\n{code}"
    return code


def tidy_tool_reply(text: str) -> str:
    """A reply cut after its first tool call, with the call in JSON and closed, as an SFT target: the student
    learns the format the prompt asks for rather than a teacher's slips (see _split). Replies without a call, or
    whose first call is malformed, are returned as they are."""
    calls = _split(text)
    if not calls:
        return text
    start, call_text = calls[0]
    try:
        name, args = _parse(call_text)
    except (ValueError, KeyError, TypeError):
        return text
    call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"{text[:start]}<tool_call>{call}</tool_call>"
