"""The student server of the collections: hf_server_trim.py, whose greedy requests are answered by hf_server_sft.py's
endpoint unchanged (the student's own calls) and whose requests with temperature > 0 get a sampled reply (the
student's samples at failure states): the same encoding, then generation with do_sample at that temperature, top_p
(default 1), top_k 0 and repetition penalty 1, with the request's "seed" (default 0).

    CUDA_VISIBLE_DEVICES=<gpu> SFT_ADAPTER=<checkpoint> PORT=<port> MODEL_NAME=<name> \\
        python3 scripts/serving/serve_capped.py 0.45 scripts/serving/hf_server_sample.py
"""

import asyncio
import ctypes
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

SERVER = "/workspace/ActiveMoMa/scripts/serving"
sys.path.insert(0, SERVER)  # hf_server_sft.py imports request_encoding.py from its own directory

import hf_server_sft as server  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

LIBC = ctypes.CDLL("libc.so.6")
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
app = FastAPI()


def sample(body: dict) -> dict:
    """A sampled reply; the checks and encoding of hf_server_sft.completion."""
    name = body.get("model")
    if name not in ("base", server.NAME):
        raise HTTPException(400, "Unknown model")
    if body.get("stream") or body.get("continue_final_message") or body.get("prompt_logprobs") is not None:
        raise HTTPException(400, "Sampling supports plain nonstreaming requests only")
    temperature, top_p = float(body["temperature"]), float(body.get("top_p", 1.0))
    if not (0 < temperature <= 2 and 0 < top_p <= 1):
        raise HTTPException(400, "temperature must be in (0, 2] and top_p in (0, 1]")
    messages = body["messages"]
    images = sum(sum(p.get("type") == "image_url" for p in m["content"])
                 for m in messages if isinstance(m.get("content"), list))
    if images > 64:
        raise HTTPException(400, "At most 64 images")
    max_new = int(body.get("max_tokens", 2048))
    if not 1 <= max_new <= 2048:
        raise HTTPException(400, "max_tokens must be in [1, 2048]")
    seed = int(body.get("seed", 0))
    with server.lock, torch.inference_mode():
        started = time.monotonic()
        enc, _ = server.request_encoding.encode(server.processor, messages, [])
        prompt_len = enc["input_ids"].shape[1]
        if prompt_len + max_new > 65536:
            raise HTTPException(400, "Context limit exceeded")
        context = server.model.disable_adapter() if name == "base" else nullcontext()
        torch.manual_seed(seed)  # every device's generator: the draw depends on the seed only
        with context:
            output = server.model.generate(
                **{k: v.to(server.model.device) for k, v in enc.items()}, do_sample=True, temperature=temperature,
                top_p=top_p, top_k=0, repetition_penalty=1.0, max_new_tokens=max_new, use_cache=True,
                return_dict_in_generate=True)
        ids = output.sequences[0, prompt_len:].cpu().tolist()
        text = server.processor.tokenizer.decode(ids, skip_special_tokens=True)
        eos = server.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        finish = "stop" if ids and ids[-1] in eos else "length"
        sampling = {"temperature": temperature, "top_p": top_p, "top_k": 0, "seed": seed}
        print(json.dumps({"model": name, "prompt_tokens": prompt_len, "reply_tokens": len(ids),
                          "seconds": time.monotonic() - started, "finish_reason": finish, "sampling": sampling}),
              flush=True)
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish,
                             "token_ids": ids}],
                "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(ids),
                          "total_tokens": prompt_len + len(ids)},
                "sampling": sampling}


def greedy(body: dict) -> bool:
    return float(body.get("temperature") or 0) == 0


@app.on_event("startup")
def load() -> None:
    server.load()


@app.get("/health")
def health():
    return {**server.health(), "sampling": True}


@app.get("/v1/models")
def models():
    return server.models()


@app.post("/v1/chat/completions")
async def completion(body: dict):
    handler = server.completion if greedy(body) else sample
    try:
        return await asyncio.get_running_loop().run_in_executor(WORKER, handler, body)
    finally:
        LIBC.malloc_trim(0)  # free pages back to the system (cheap next to a 7 s request)


if __name__ == "__main__":
    print("one model thread; malloc_trim after every request; greedy as hf_server_sft.py, sampling on request",
          flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8144)), workers=1)
