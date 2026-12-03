"""hf_server_sft.py with every request handled on one worker thread: under concurrent requests the server's memory grew
by about 80 to 100 MB per request (what a request leaves on its thread is not reused by the next on another thread),
while one thread stayed flat. The endpoints, the model loading and the replies are hf_server_sft.py's (imported).

    CUDA_VISIBLE_DEVICES=<gpu> SFT_ADAPTER=<checkpoint> PORT=<port> MODEL_NAME=<name> \\
        python3 scripts/serving/serve_capped.py 0.45 scripts/serving/hf_server_trim.py
"""

import asyncio
import ctypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor

SERVER = "/workspace/ActiveMoMa/scripts/serving"
sys.path.insert(0, SERVER)  # hf_server_sft.py imports request_encoding.py from its own directory

import hf_server_sft as server  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

LIBC = ctypes.CDLL("libc.so.6")
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
app = FastAPI()


@app.on_event("startup")
def load() -> None:
    server.load()


@app.get("/health")
def health():
    return server.health()


@app.get("/v1/models")
def models():
    return server.models()


@app.post("/v1/chat/completions")
async def completion(body: dict):
    try:
        return await asyncio.get_running_loop().run_in_executor(WORKER, server.completion, body)
    finally:
        LIBC.malloc_trim(0)  # free pages back to the system (cheap next to a 7 s request)


if __name__ == "__main__":
    print("one model thread; malloc_trim after every request", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8127)), workers=1)
