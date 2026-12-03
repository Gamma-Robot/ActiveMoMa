"""How the student's servers encode a request: the conversation rendered with Qwen3-VL's chat template as vLLM renders
it, followed by the reply's tokens, and the log-probabilities of those tokens under a model. hf_server_sft.py (and
through it hf_server_trim.py and hf_server_sample.py) encodes every request with encode(). The three functions are
copied unchanged from the server code of the experiments.
"""

from __future__ import annotations

import base64
import io

import torch
from PIL import Image


def _image(url: str) -> Image.Image:
    data = url.split(",", 1)[1] if url.startswith("data:") else url
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def encode(processor, messages: list, token_ids: list[int]) -> tuple[dict, int]:
    """Model inputs for a step: its prompt, rendered with the chat template as vLLM rendered it, and the sampled
    tokens after it; and the prompt's length in tokens."""
    images, conv = [], []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            conv.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for p in content:
            if p.get("type") == "image_url":
                images.append(_image(p["image_url"]["url"]))
                parts.append({"type": "image"})
            else:
                parts.append({"type": "text", "text": p["text"]})
        conv.append({"role": m["role"], "content": parts})
    prompt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    enc = processor(text=[prompt], images=images or None, return_tensors="pt")
    prompt_len = enc["input_ids"].shape[1]
    enc["input_ids"] = torch.cat([enc["input_ids"], torch.tensor([token_ids], dtype=enc["input_ids"].dtype)], dim=1)
    enc["attention_mask"] = torch.ones_like(enc["input_ids"])
    for key, value in list(enc.items()):  # other per-token tensors (mm_token_type_ids): the reply is text, type 0
        if key not in ("input_ids", "attention_mask") and torch.is_tensor(value) and value.dim() == 2 \
                and value.shape[1] == prompt_len:
            enc[key] = torch.cat([value, torch.zeros((1, len(token_ids)), dtype=value.dtype)], dim=1)
    return dict(enc), prompt_len


def reply_logprobs(model, enc: dict, prompt_len: int) -> torch.Tensor:
    """Log-probabilities of the reply tokens under the model, [n]."""
    enc = {k: v.cuda() for k, v in enc.items()}
    n = enc["input_ids"].shape[1] - prompt_len
    logits = model(**enc, use_cache=False, logits_to_keep=n + 1).logits[0, :-1].float()  # predicts the n tokens
    targets = enc["input_ids"][0, prompt_len:]
    return torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
