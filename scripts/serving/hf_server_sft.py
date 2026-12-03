"""Hugging Face server of the SFT student (scripts/training/): the adapter comes from $SFT_ADAPTER, the port from
$PORT (default 8127), the models are "base" (adapter disabled) and $MODEL_NAME (default "sft", the adapter); a
request is encoded by request_encoding.py. Also serves our method's adapters (scripts/evaluation/) under their own names."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
import uuid
from contextlib import nullcontext

import request_encoding
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

app = FastAPI()
NAME = os.environ.get("MODEL_NAME", "sft")
DATA = Path('/data/activemoma')
BASE = DATA / 'hf/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
lock = threading.Lock()
processor = None
model = None


@app.on_event("startup")
def load():
    global processor, model
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(BASE)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model = PeftModel.from_pretrained(base, Path(os.environ["SFT_ADAPTER"]), is_trainable=False).eval()
    print("LoRA dtypes", sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n}), flush=True)
    print("READY HF/PEFT: BF16 backbone, original FP32 adapter, eval mode", flush=True)


@app.get("/health")
def health():
    return {"ready": model is not None, "backend": "transformers/peft-sdpa"}


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": "base",
                "object": "model",
                "root": str(BASE),
                "parent": None,
                "max_model_len": 65536,
            },
            {
                "id": NAME,
                "object": "model",
                "root": os.environ["SFT_ADAPTER"],
                "parent": "base",
            },
        ],
    }


@app.post("/v1/chat/completions")
def completion(body: dict):
    name = body.get("model")
    if name not in ("base", NAME):
        raise HTTPException(400, "Unknown model")
    if body.get("stream") or body.get("temperature", 0) != 0:
        raise HTTPException(
            400, "This frozen evaluation endpoint supports greedy, nonstreaming requests only"
        )
    messages = body["messages"]
    images = sum(
        sum(p.get("type") == "image_url" for p in m["content"])
        for m in messages
        if isinstance(m.get("content"), list)
    )
    if images > 64:
        raise HTTPException(400, "At most 64 images")
    max_new = int(body.get("max_tokens", 2048))
    if not 1 <= max_new <= 2048:
        raise HTTPException(400, "max_tokens must be in [1, 2048]")
    with lock, torch.inference_mode():
        started = time.monotonic()
        forced_ids = []
        if body.get("continue_final_message"):
            if body.get("add_generation_prompt", True) or messages[-1]["role"] != "assistant":
                raise HTTPException(400, "Invalid assistant prefill")
            forced_ids = processor.tokenizer.encode(
                messages[-1]["content"], add_special_tokens=False
            )
            messages = messages[:-1]
        enc, prefix_len = request_encoding.encode(processor, messages, forced_ids)
        prompt_ids = enc["input_ids"][0].tolist()
        prompt_len = len(prompt_ids)
        if prompt_len + max_new > 65536:
            raise HTTPException(400, "Context limit exceeded")
        scoring = body.get("prompt_logprobs") is not None
        context = model.disable_adapter() if name == "base" else nullcontext()
        with context:
            prompt_logprobs = None
            if scoring:
                if not forced_ids:
                    raise HTTPException(400, "Parity scoring requires an assistant prefill")
                lp = request_encoding.reply_logprobs(model, enc, prefix_len).cpu().tolist()
                prompt_logprobs = [None] * prefix_len + [
                    {
                        str(token): {
                            "logprob": value,
                            "rank": None,
                            "decoded_token": processor.tokenizer.decode([token]),
                        }
                    }
                    for token, value in zip(forced_ids, lp, strict=True)
                ]
            output = model.generate(
                **{k: v.cuda() for k, v in enc.items()},
                do_sample=False,
                max_new_tokens=max_new,
                use_cache=True,
                return_dict_in_generate=True,
            )
        ids = output.sequences[0, prompt_len:].cpu().tolist()
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        finish = "stop" if ids and ids[-1] in eos else "length"
        response = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                    "token_ids": ids,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(ids),
                "total_tokens": prompt_len + len(ids),
            },
        }
        if body.get("return_token_ids"):
            response["prompt_token_ids"] = prompt_ids
        if scoring:
            response["prompt_logprobs"] = prompt_logprobs
        print(
            json.dumps(
                {
                    "model": name,
                    "prompt_tokens": prompt_len,
                    "reply_tokens": len(ids),
                    "seconds": time.monotonic() - started,
                    "scoring": scoring,
                    "finish_reason": finish,
                }
            ),
            flush=True,
        )
        return response


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8127)), workers=1)
