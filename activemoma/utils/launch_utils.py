"""Utility functions for launch.py."""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import multiprocessing
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fastapi
import numpy as np
import requests
import uvicorn
from PIL import Image

from activemoma.envs.configs.instantiate import instantiate
from activemoma.envs.configs.loader import DictLoader
from activemoma.utils.tool_calls import tool_call_code

# Re-export LLM client symbols for backward compatibility
from activemoma.llm.client import (  # noqa: F401
    CALL_LOG,
    CLAUDE_MODELS,
    ENSEMBLE_CONFIGS,
    GPT_MODELS,
    OPENROUTER_MODELS,
    OPENROUTER_SERVER_URL,
    OSS_MODELS,
    VLM_MODELS,
    ModelQueryArgs,
    _completions_to_responses_convert_prompt,
    collapse_text_image_inputs,
    is_openrouter_model,
    query_model as _query_model,
    query_model_streaming as _query_model_streaming,
    query_model_ensemble as _query_model_ensemble,
    query_single_model_ensemble as _query_single_model_ensemble,
)

if TYPE_CHECKING:
    from activemoma.envs.launch import LaunchArgs

multiprocessing.set_start_method("spawn", force=True)


@dataclass
class TrialSummary:
    """Summary of a single trial execution."""

    trial: int
    success: bool
    reward: float
    terminated: bool
    truncated: bool
    sandbox_rc: int
    log: str
    task_completed: bool | None = None
    code_path: str | None = None
    num_regenerations: int = 0
    num_finishes: int = 0
    num_code_blocks: int = 0


def run_server_proc(api_cfg) -> multiprocessing.Process:
    # Make sure we use spawn for CUDA
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=instantiate,  # child will call main(**cfg) via Hydra-style instantiate
        args=(api_cfg,),
        daemon=True,
    )
    proc.start()
    return proc


def _load_config(args: LaunchArgs) -> tuple[Any, dict[str, Any], list]:
    """Load YAML configuration and merge with command-line arguments.

    Args:
        args: Command-line arguments

    Returns:
        Tuple of (env_factory, merged_config_dict)
        - env_factory: Dict with _target_ for instantiating the environment
        - merged_config_dict: Execution config with CLI overrides applied
    """
    config_path = os.path.expanduser(args.config_path)
    configs_dict = DictLoader.load([config_path])

    # Extract environment factory (don't instantiate yet - that happens per worker)
    if "env" not in configs_dict:
        raise ValueError(
            f"YAML config {config_path} must contain 'env' key with environment configuration"
        )
    env_factory = configs_dict["env"]

    api_servers = configs_dict.get("api_servers", None)

    # Merge server URLs and VDM model settings from YAML into args
    # (CLI args take priority; YAML fills in when CLI uses defaults)
    _CLI_DEFAULTS = {
        "server_url": "http://127.0.0.1:8110/chat/completions",
        "visual_differencing_model": "google/gemini-3.1-pro-preview",
        "visual_differencing_model_server_url": "http://127.0.0.1:8110/chat/completions",
        "visual_differencing_model_api_key": None,
    }
    for field, cli_default in _CLI_DEFAULTS.items():
        current_value = getattr(args, field, cli_default)
        if current_value == cli_default and field in configs_dict:
            setattr(args, field, configs_dict[field])

    # Build merged config dict (CLI args override YAML)
    merged_config = {
        "total_trials": args.total_trials
        if args.total_trials is not None
        else configs_dict.get("trials", 10),
        "num_workers": args.num_workers
        if args.num_workers is not None
        else configs_dict.get("num_workers", 1),
        "record_video": args.record_video
        if args.record_video is not None
        else configs_dict.get("record_video", False),
        "output_dir": args.output_dir
        if args.output_dir is not None
        else configs_dict.get("output_dir", None),
        "use_oracle_code": args.use_oracle_code
        if args.use_oracle_code is not None
        else configs_dict.get("use_oracle_code", False),
        "resume_idx": configs_dict.get("resume_idx", None),
        "use_visual_feedback": args.use_visual_feedback
        if args.use_visual_feedback is not None
        else configs_dict.get("use_visual_feedback", False),
        "use_img_differencing": args.use_img_differencing
        if args.use_img_differencing is not None
        else configs_dict.get("use_img_differencing", False),
        "use_parallel_ensemble": args.use_parallel_ensemble
        if args.use_parallel_ensemble is not None
        else configs_dict.get("use_parallel_ensemble", False),
        "use_video_differencing": args.use_video_differencing
        if args.use_video_differencing is not None
        else configs_dict.get("use_video_differencing", False),
        "use_wrist_camera": args.use_wrist_camera
        if args.use_wrist_camera is not None
        else configs_dict.get("use_wrist_camera", False),
        "use_multimodel": args.use_multimodel
        if args.use_multimodel is not None
        else configs_dict.get("use_multimodel", False),
        "save_multiturn_prompts": configs_dict.get("save_multiturn_prompts", False),
        # Multi-turn only: ask the model again only when a block fails or the program ends without done().
        "replan_on_failure_only": configs_dict.get("replan_on_failure_only", False),
        "chat_history": configs_dict.get("chat_history", False),
        # Wall-clock limit of one trial attempt (activemoma/envs/runner.py), a guard against the infrastructure; a trial it
        # stops is run again from the start, up to trial_attempts times (runner default 3).
        "trial_timeout_s": configs_dict.get("trial_timeout_s"),
        "trial_attempts": configs_dict.get("trial_attempts"),
        # The policy's robot time in simulation steps (envs that count them, B1K): used up, the trial ends as failed
        # and is not run again (activemoma/envs/trial.py).
        "trial_step_limit": configs_dict.get("trial_step_limit"),
        # program (fenced Python code) or tool_call (activemoma/utils/tool_calls.py)
        "reply_format": configs_dict.get("reply_format", "program"),
        # Code blocks a trial may run (activemoma/envs/trial.py MULTITURN_LIMIT when unset).
        "max_code_blocks": configs_dict.get("max_code_blocks"),
        # step: each model call gets a prompt rebuilt from the call log and the last context_images camera views
        # (activemoma/utils/step_context.py) instead of the growing conversation of chat_history; tool-call replies only.
        "context": configs_dict.get("context", "conversation"),
        "context_images": configs_dict.get("context_images"),
        # Data collection: the teacher also gets the simulator's exact state after every call, between the
        # teacher-notes markers (activemoma/utils/ground_truth_notes.py); ground_truth_names names the task's synsets as
        # the prompt does (ashcan.n.01: trash can). Context step only; the SFT export cuts the state out.
        "teacher_ground_truth": bool(configs_dict.get("teacher_ground_truth", False)),
        # With chat_history: keep only the last history_images camera images in the conversation, all its text
        # (keep_last_images); unset keeps every image.
        "history_images": configs_dict.get("history_images"),
        "ground_truth_names": configs_dict.get("ground_truth_names") or {},
        "teacher_notes": Path(os.path.expanduser(args.teacher_notes)).read_text().strip()
        if getattr(args, "teacher_notes", None)
        else None,
    }

    return env_factory, merged_config, api_servers


def _extract_code(content: str, *, require_tool_call: bool = False) -> list[str]:
    """Extract Python code from Markdown fenced code block, or the call of a reply's <tool_call> (see
    activemoma/utils/tool_calls.py).

    Args:
        content: Raw model response

    Returns:
        Extracted Python code list
    """
    tool_code = tool_call_code(content, required=require_tool_call)
    if tool_code is not None:
        return [tool_code]
    fence_start = "```python\n"
    fence_end = "```"
    start_idx = 0
    end_idx = len(content) + 1
    if fence_start in content:
        start_idx = content.find(fence_start) + len(fence_start)
        content = content[start_idx:]
    if fence_end in content:
        end_idx = content.rfind(fence_end)
        content = content[:end_idx]

    content = content.strip()

    return [content]


def _build_multi_turn_decision_prompt_legacy(
    obs: dict[str, np.ndarray],
    complete_multi_turn_prompt: str,
    visual_feedback: str | None = None,
    visual_differencing_feedback: str | None = None,
    *,
    is_video_feedback: bool = False,
) -> list[dict]:
    """Build the multi-turn decision prompt for the model.

    Args:
        obs: The observation
        complete_multi_turn_prompt: The formatted multi-turn prompt with the executed and remaining code blocks
        visual_feedback: The base64 encoded image of the current state of the environment
        visual_differencing_feedback: Text description from VDM (image or video based)
        is_video_feedback: If True, use video-appropriate framing for the differencing feedback.

    Returns:
        The multi-turn decision prompt as a list of dictionaries
    """
    multi_turn_decision_prompt = copy.deepcopy(obs["full_prompt"])
    multi_turn_decision_prompt[-1]["content"].append(
        {"type": "text", "text": complete_multi_turn_prompt}
    )
    if visual_feedback is not None:
        multi_turn_decision_prompt[-1]["content"].append(
            {
                "type": "text",
                "text": "Included below is an image of the current state of the environment (after the code above was executed).",
            }
        )
        multi_turn_decision_prompt[-1]["content"].append(
            {"type": "image_url", "image_url": {"url": visual_feedback}}
        )
    if visual_differencing_feedback is not None:
        if is_video_feedback:
            feedback_header = (
                "Included below is a description of the robot's execution based "
                "on video observation of this turn:"
            )
        else:
            feedback_header = (
                "Included below is the observed differences between the current "
                "state of the environment (afer the code above was executed) and "
                "the previous state of the environment (before the code above was "
                "executed):"
            )
        multi_turn_decision_prompt[-1]["content"].append(
            {"type": "text", "text": f"{feedback_header}\n{visual_differencing_feedback}"}
        )
    multi_turn_decision_prompt[-1]["content"].append(
        {"type": "text", "text": "Based on the code output, potential error messages, and the observation made above, carefully reason about the following:\nPlease respond with EXACTLY ONE of the following:\n- The word 'REGENERATE' followed immediately by new Python code in a fenced code block (```python...```) if you want to modify the code.\n- The word 'FINISH' if the task appears to be complete"}
    )
    # collapse the last message
    multi_turn_decision_prompt[-1]["content"] = collapse_text_image_inputs(multi_turn_decision_prompt[-1]["content"])
    return multi_turn_decision_prompt


def _build_multi_turn_decision_prompt(
    obs: dict[str, np.ndarray],
    complete_multi_turn_prompt: str,
    visual_feedback: str | None = None,
    visual_differencing_feedback: str | None = None,
    *,
    is_video_feedback: bool = False,
) -> list[dict]:
    """Build the multi-turn decision prompt for the model.

    Args:
        obs: The observation
        complete_multi_turn_prompt: The formatted multi-turn prompt with the executed and remaining code blocks
        visual_feedback: The base64 encoded image of the current state of the environment
        visual_differencing_feedback: Text description from VDM (image or video based)
        is_video_feedback: If True, use video-appropriate framing for the differencing feedback.

    Returns:
        The multi-turn decision prompt as a list of dictionaries
    """
    multi_turn_decision_prompt = copy.deepcopy(obs["full_prompt"])
    multi_turn_decision_prompt[-1]["content"].extend(_multi_turn_parts(
        complete_multi_turn_prompt, visual_feedback, visual_differencing_feedback,
        is_video_feedback=is_video_feedback,
    ))
    # collapse the last message
    multi_turn_decision_prompt[-1]["content"] = collapse_text_image_inputs(multi_turn_decision_prompt[-1]["content"])
    return multi_turn_decision_prompt


def _add_initial_image(full_prompt: list[dict], image_url: str) -> None:
    """Attach the initial camera image to the task prompt (in place), as the trial loop does."""
    full_prompt[-1]["content"][0]["text"] += (
        "\n\nIncluded below is an image of the initial state of the environment."
    )
    full_prompt[-1]["content"].append({"type": "image_url", "image_url": {"url": image_url}})


def _build_chat_feedback_turn(
    complete_multi_turn_prompt: str,
    visual_feedback: str | None = None,
    visual_differencing_feedback: str | None = None,
    *,
    is_video_feedback: bool = False,
    closing: str | None = None,
) -> dict:
    """The feedback after a program as a new user turn, for configs with chat_history.

    The conversation so far (initial prompt, the model's programs, earlier feedback) is sent unchanged in
    front of it, so a server with prefix caching only has to prefill this turn.
    """
    return {"role": "user", "content": collapse_text_image_inputs(_multi_turn_parts(
        complete_multi_turn_prompt, visual_feedback, visual_differencing_feedback,
        is_video_feedback=is_video_feedback, closing=closing,
    ))}


# The sentences that introduce a camera image in a conversation (_multi_turn_parts, the initial prompt), and what
# they become once keep_last_images has dropped the image.
_DROPPED_IMAGE_TEXT = {
    "Included below is an image of the current state of the environment (after the code above was executed).":
        "(The camera view after this call is no longer shown.)",
    "Included below is an image of the initial state of the environment.":
        "(The initial camera view is no longer shown.)",
}


def keep_last_images(messages: list[dict], keep: int) -> list[dict]:
    """The conversation with only its last ``keep`` camera images (config history_images, with chat_history).

    Every earlier image is dropped and the sentence that introduced it says it is no longer shown; all text stays,
    so the model still sees each earlier reply and tool output. With keep 3: the current view and the two before
    it, as in the step context's K3. Applied to every call's prompt, so the conversation that the next call
    continues is already pruned and the prompts SFT and RL train on are the ones the model saw.
    """
    out = copy.deepcopy(messages)
    seen = 0
    for message in reversed(out):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts, dropped = [], 0
        for part in reversed(content):
            if part.get("type") == "image_url":
                seen += 1
                if seen > keep:
                    dropped += 1
                    continue
            parts.append(part)
        if not dropped:
            continue
        parts.reverse()
        replaced = 0
        for part in parts:
            if part.get("type") == "text":
                for before, after in _DROPPED_IMAGE_TEXT.items():
                    replaced += part["text"].count(before)
                    part["text"] = part["text"].replace(before, after)
        if replaced < dropped:
            parts.append({"type": "text", "text": "(An earlier camera view is no longer shown.)"})
        message["content"] = parts
    return out


def _multi_turn_parts(
    complete_multi_turn_prompt: str,
    visual_feedback: str | None = None,
    visual_differencing_feedback: str | None = None,
    *,
    is_video_feedback: bool = False,
    closing: str | None = None,
) -> list[dict]:
    """Content parts of a multi-turn decision request: feedback text, current image, differencing, ask. ``closing``
    replaces the REGENERATE/FINISH request (e.g. TOOL_CALL_CLOSING for tool-call replies)."""
    parts: list[dict] = [{"type": "text", "text": complete_multi_turn_prompt}]
    if visual_feedback is not None:
        parts.append(
            {
                "type": "text",
                "text": "Included below is an image of the current state of the environment (after the code above was executed).",
            }
        )
        parts.append(
            {"type": "image_url", "image_url": {"url": visual_feedback}}
        )
    if visual_differencing_feedback is not None:
        if is_video_feedback:
            feedback_header = (
                "Included below is a description of the robot's execution based "
                "on video observation of this turn:"
            )
        else:
            feedback_header = (
                "Included below is the observed differences between the current "
                "state of the environment (afer the code above was executed) and "
                "the previous state of the environment (before the code above was "
                "executed):"
            )
        parts.append(
            {"type": "text", "text": f"{feedback_header}\n{visual_differencing_feedback}"}
        )
    parts.append(
        {"type": "text", "text": closing} if closing else
        {"type": "text", "text": "Based on the code output, potential error messages, and the observation made above, carefully reason about the following:\nPlease respond with EXACTLY ONE of the following:\n- The word 'REGENERATE' followed immediately by new Python code in a fenced code block (```python...```) if you want to modify the code.\n- The word 'FINISH' if the task appears to be complete"}
    )
    return parts


def _parse_multi_turn_decision(
    content: str, *, require_tool_call: bool = False,
) -> tuple[str, str | None]:
    """Parses the multi-turn decision response from the model

    Args:
        content: The model's response to the multi-turn decision prompt

    Returns:
        A tuple containing the decision and the new code (if any)
    """
    # Tool mode ends through an executed done() or the physical goal, never by
    # silently interpreting a malformed reply as FINISH. Extraction supplies an error.
    if require_tool_call or tool_call_code(content) is not None:
        return "regenerate", content
    if content is not None and ("REGENERATE" in content):
        return "regenerate", content.split("REGENERATE")[1].strip()  # new code
    else:
        return "finish", content


def _get_visual_feedback(
    env, use_wrist_camera: bool = False,
) -> tuple[str | list[str] | None, Image.Image | list[Image.Image] | None]:
    """Get visual feedback from the environment.

    Args:
        env: The environment.
        use_wrist_camera: If True, also render from the wrist camera and return
            lists of base64/PIL images (main camera first, wrist camera second).
            When False (default), returns a single base64 string and PIL image
            for backward compatibility.

    Returns:
        When ``use_wrist_camera`` is False (default):
            ``(base64_image, pil_image)`` — a single data-URL string and PIL image,
            or ``(None, None)`` on failure.
        When ``use_wrist_camera`` is True:
            ``(base64_list, pil_list)`` — lists of data-URL strings and PIL images
            (index 0 = main camera, index 1 = wrist camera), or ``(None, None)``
            on failure.
    """
    render_img = env.render()
    if render_img is None:
        return None, None

    def _encode(img_array):
        pil_img = Image.fromarray(img_array)
        buf = io.BytesIO()
        pil_img.save(buf, format="png")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}", pil_img

    main_b64, main_pil = _encode(render_img)

    if not use_wrist_camera:
        return main_b64, main_pil

    # Multiview: collect main + wrist camera images
    b64_list = [main_b64]
    pil_list = [main_pil]

    if hasattr(env, "render_wrist"):
        wrist_img = env.render_wrist()
        if wrist_img is not None:
            wrist_b64, wrist_pil = _encode(wrist_img)
            b64_list.append(wrist_b64)
            pil_list.append(wrist_pil)

    return b64_list, pil_list


def _save_model_calls(trial_dir: Path) -> None:
    """Save this trial's model calls.

    model_calls.json holds timing and token usage per call. model_calls/call_XX.json holds the exact request
    and reply of call XX, with its images written next to it and referenced by file name; this is what
    activemoma/cli/export_sft_dataset.py turns into student training data.
    """
    calls_dir = trial_dir / "model_calls"
    meta = []
    for k, call in enumerate(CALL_LOG):
        meta.append({key: value for key, value in call.items() if key not in ("messages", "content")})
        if "messages" not in call:
            continue
        calls_dir.mkdir(exist_ok=True)
        messages = copy.deepcopy(call["messages"])
        n_img = 0
        for message in messages:
            if not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                url = part["image_url"]["url"] if part.get("type") == "image_url" else ""
                if not url.startswith("data:image/"):
                    continue
                header, data = url.split(",", 1)
                name = f"call_{k:02d}_img_{n_img:02d}.{header[len('data:image/'):].split(';')[0]}"
                if not (calls_dir / name).exists():
                    (calls_dir / name).write_bytes(base64.b64decode(data))
                part["image_url"] = {"url": name}
                n_img += 1
        (calls_dir / f"call_{k:02d}.json").write_text(json.dumps({
            "model": call["model"],
            "messages": messages,
            "content": call.get("content"),
            "sandbox_rc": call.get("sandbox_rc", []),  # one per code block this call's program ran
            "score_after": call.get("score_after", []),  # the task's score after each of those blocks
            "stderr": call.get("stderr", []),  # each block's error output (tail)
        }, indent=2))
    (trial_dir / "model_calls.json").write_text(json.dumps({
        "num_calls": len(CALL_LOG),
        "total_latency_s": sum(c["latency_s"] for c in CALL_LOG),
        "calls": meta,
    }, indent=2))


def _save_trial_artifacts(
    config: dict[str, Any],
    trial: int,
    sandbox_rc: int,
    reward: float,
    task_completed: bool,
    final_code: str,
    raw_code: str | None,
    all_responses: list[dict],
    log_lines: list[str],
    visual_feedback_imgs: list[Image.Image],
    ensemble_data: dict[str, str] | None = None,
    multiturn_ensemble_data: list[dict[str, str]] | None = None,
) -> str | None:
    """Save trial artifacts (code, logs, images) to the output directory.

    Returns:
        Path to the saved code file, or None if output_dir is not set.
    """
    if not config["output_dir"]:
        return None
    trial_dir = (
        Path(config["output_dir"])
        / f"trial_{trial:02d}_sandboxrc_{sandbox_rc}_reward_{reward:.3f}_taskcompleted_{int(task_completed)}"
    )
    trial_dir.mkdir(parents=True, exist_ok=True)

    code_path_obj = trial_dir / "code.py"
    code_path_obj.write_text(final_code)
    code_path = str(code_path_obj)

    if raw_code:
        (trial_dir / "raw_response.sh").write_text(raw_code)

    (trial_dir / "all_responses.json").write_text(json.dumps(all_responses, indent=2))
    (trial_dir / "summary.txt").write_text("\n".join(log_lines))
    _save_model_calls(trial_dir)

    # Save initial ensemble data if provided
    if ensemble_data:
        if ensemble_data.get("ensemble_candidates_txt"):
            (trial_dir / "ensemble_candidates.txt").write_text(ensemble_data["ensemble_candidates_txt"])
        if ensemble_data.get("ensemble_synthesis_txt"):
            (trial_dir / "ensemble_synthesis.txt").write_text(ensemble_data["ensemble_synthesis_txt"])

    # Save multi-turn ensemble data (one file per regeneration)
    if multiturn_ensemble_data:
        for entry in multiturn_ensemble_data:
            regen_num = entry.get("regeneration", 0)
            if entry.get("ensemble_candidates_txt"):
                (trial_dir / f"ensemble_candidates_regen_{regen_num:02d}.txt").write_text(
                    entry["ensemble_candidates_txt"]
                )
            if entry.get("ensemble_synthesis_txt"):
                (trial_dir / f"ensemble_synthesis_regen_{regen_num:02d}.txt").write_text(
                    entry["ensemble_synthesis_txt"]
                )

    i = 0
    (trial_dir / "prompts_and_responses").mkdir(parents=True, exist_ok=True)
    for response in all_responses:
        if "task_seg_description" in response:
            (trial_dir / "prompts_and_responses" / "task_seg_description.txt").write_text(response["task_seg_description"])
        if "task_seg_prompt" in response:
            (trial_dir / "prompts_and_responses" / "task_seg_prompt.txt").write_text(str(response["task_seg_prompt"]))
        if "initial_prompt" in response:
            try:
                initial_prompt_content = response["initial_prompt"][-1]["content"][0]["text"]
                if isinstance(initial_prompt_content, list):
                    initial_prompt_content = "\n".join(map(str, initial_prompt_content))
                (trial_dir / "prompts_and_responses" / "initial_prompt.txt").write_text(str(initial_prompt_content))
            except Exception as e:
                print(f"Error saving initial_prompt: {e}")
        if "multi_turn_prompt" in response and response["multi_turn_prompt"] is not None:
            try:
                multi_turn_prompt_content = response["multi_turn_prompt"][-1]["content"][0]["text"]
                if isinstance(multi_turn_prompt_content, list):
                    multi_turn_prompt_content = "\n".join(map(str, multi_turn_prompt_content))
                (trial_dir / "prompts_and_responses" / f"multi_turn_prompt_{i:02d}.txt").write_text(str(multi_turn_prompt_content))
            except Exception as e:
                print(f"Error saving multi_turn_prompt_{i}: {e}")
            i += 1
    for i, img in enumerate(visual_feedback_imgs):
        img.save(trial_dir / f"visual_feedback_{i:02d}.png")

    return code_path



def _print_and_save_summary(
    summaries: list[TrialSummary], args: LaunchArgs, config: dict[str, Any], start_time: float
) -> None:
    """Compute statistics, print them, and save to a file.

    Args:
        summaries: List of trial summaries
        args: Launch arguments
        config: Configuration dictionary
    """
    # Compute statistics
    success_count = 0
    task_completed_count = 0
    total_reward = 0.0
    total_code_blocks = 0
    total_regenerations = 0
    total_finishes = 0
    executed_trials = len(summaries)

    for summary in summaries:
        print(summary.log)
        if summary.code_path:
            print(f"Code saved to {summary.code_path}")
        success_count += int(summary.success)
        total_reward += summary.reward
        task_completed_count += int(summary.task_completed is not None and summary.task_completed)
        total_code_blocks += summary.num_code_blocks
        total_regenerations += summary.num_regenerations
        total_finishes += summary.num_finishes

    if executed_trials == 0:
        print("No trials completed.")
        return

    success_rate = success_count / executed_trials
    average_reward = total_reward / executed_trials
    average_code_blocks = total_code_blocks / executed_trials
    average_regenerations = total_regenerations / executed_trials
    average_finishes = total_finishes / executed_trials

    # Retrieve Git info
    import subprocess

    try:
        git_commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.STDOUT
            )
            .decode("utf-8")
            .strip()
        )
        git_dirty = (
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.STDOUT)
            .decode("utf-8")
            .strip()
        )
        is_dirty = bool(git_dirty)
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_commit = "unknown"
        is_dirty = False

    import time

    elapsed_time = time.time() - start_time
    print("\nSummary Statistics:")
    print(f"Model: {args.model}")
    print(f"Visual Differencing Model: {args.visual_differencing_model}") if config[
        "use_img_differencing"
    ] else ""
    print(f"Config Path: {args.config_path}")
    print(f"Git Commit: {git_commit} (Dirty: {is_dirty})")
    print(f"Total number of trials: {executed_trials}")
    print(
        f"Code generation success rate / Average reward / Task completed: \n{success_rate:.3f}/{average_reward:.3f}/{task_completed_count}"
    )
    print(f"Average code blocks: {average_code_blocks:.3f}")
    print(f"Average regenerations: {average_regenerations:.3f}")
    print(f"Average finishes: {average_finishes:.3f}")
    print(f"Elapsed time: {elapsed_time:.2f} seconds")

    # Write summaries to a txt file
    if config["output_dir"]:
        with open(Path(config["output_dir"]) / "summaries.txt", "w") as f:
            f.write(f"Model: {args.model}\n")
            f.write(f"Visual Differencing Model: {args.visual_differencing_model}\n") if config[
                "use_img_differencing"
            ] else ""
            f.write(f"Config Path: {args.config_path}\n")
            f.write(f"Git Commit: {git_commit} (Dirty: {is_dirty})\n")
            f.write(f"Total number of trials: {executed_trials}\n")
            f.write(
                f"Code generation success rate / Average reward / Task completed: \n{success_rate:.3f}/{average_reward:.3f}/{task_completed_count}\n"
            )
            f.write(f"Average code blocks: {average_code_blocks:.3f}\n")
            f.write(f"Average regenerations: {average_regenerations:.3f}\n")
            f.write(f"Average finishes: {average_finishes:.3f}\n")
            f.write(f"Elapsed time: {elapsed_time:.2f} seconds\n")
