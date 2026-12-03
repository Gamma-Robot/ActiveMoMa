"""A pool of identical model servers behind one port, each restarted before its memory grows too large: the pool starts
--backend servers itself (hf_server_trim.py with the given checkpoint, one per port:gpu), sends each request to the
backend with the fewest in flight, and restarts a backend whose resident memory passes --rss-limit-gib once its
requests are done. GET /pool shows the backends.

    python3 scripts/serving/serve_pool.py --port <port> --model <name> --adapter <checkpoint> --backend <port>:<gpu> ...
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path("/workspace/ActiveMoMa")
LOGS = Path("/data/activemoma/logs")
SERVER = "scripts/serving/hf_server_trim.py"
CAPPED = "scripts/serving/serve_capped.py"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(event: str, **data) -> None:
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **data}),
          flush=True)


def fetch(url: str, data: bytes | None = None, timeout: float = 900) -> tuple[int, str, bytes]:
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with OPENER.open(request, timeout=timeout) as reply:
            return reply.status, reply.headers.get("Content-Type", "application/json"), reply.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", "application/json"), exc.read()


def tree_rss_gib(pid: int) -> float:
    """Resident memory of a process and its descendants (the launcher's child is the server)."""
    total, todo = 0.0, [pid]
    while todo:
        p = todo.pop()
        try:
            total += next(int(x.split()[1]) for x in Path(f"/proc/{p}/status").read_text().splitlines()
                          if x.startswith("VmRSS:")) / 2**20
            todo += [int(c) for t in Path(f"/proc/{p}/task").iterdir()
                     for c in (t / "children").read_text().split()]
        except (OSError, StopIteration, ValueError):
            continue
    return total


class Backend:
    def __init__(self, port: int, gpu: str, args) -> None:
        self.port, self.gpu, self.args = port, gpu, args
        self.url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None
        self.state = "stopped"  # starting, ready, draining, stopped
        self.busy = 0
        self.started = 0.0
        self.restarts = 0

    def port_taken(self) -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def start(self) -> None:
        # another pool's backend on this port would answer /health and be taken for ours
        if self.port_taken():
            if time.time() - getattr(self, "said_taken", 0) > 600:
                log("backend_port_taken", port=self.port)
                self.said_taken = time.time()
            return
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": self.gpu, "SFT_ADAPTER": self.args.adapter, "PORT": str(self.port),
               "MODEL_NAME": self.args.model, "OMP_NUM_THREADS": "8",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        out = open(Path(self.args.log_dir) / f"hf_server{self.port}_{self.args.model}.log", "a")
        command = self.args.command.format(capped=CAPPED, share=self.args.gpu_share, server=SERVER).split()
        self.proc = subprocess.Popen(command, cwd=self.args.cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        self.state, self.started = "starting", time.time()
        log("backend_start", port=self.port, gpu=self.gpu, pid=self.proc.pid)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.state = "stopped"

    def healthy(self) -> bool:
        if self.proc is None or self.proc.poll() is not None:  # only our own server process counts
            return False
        try:
            status, _, body = fetch(self.url + "/health", timeout=5)
            return status == 200 and json.loads(body).get("ready") is True
        except Exception:
            return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True, help="the served name of the adapter")
    ap.add_argument("--adapter", required=True, help="the LoRA checkpoint")
    ap.add_argument("--backend", action="append", required=True, help="port:gpu, one per server")
    ap.add_argument("--gpu-share", type=float, default=0.45)
    ap.add_argument("--rss-limit-gib", type=float, default=48.0)
    ap.add_argument("--wait", type=float, default=900.0, help="seconds a request may wait for a ready backend")
    ap.add_argument("--command", default=".venv-train/bin/python {capped} {share} {server}",
                    help="a backend's command (tests: a fake server)")
    ap.add_argument("--cwd", default=str(REPO))
    ap.add_argument("--log-dir", default=str(LOGS))
    args = ap.parse_args()
    backends = [Backend(int(p), g, args) for p, g in (b.split(":") for b in args.backend)]
    lock, turn = threading.Lock(), itertools.count()
    stopping = threading.Event()

    def shutdown(*_):
        stopping.set()
        for b in backends:
            b.stop()
        os._exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # tmux kill-session sends SIGHUP
        signal.signal(sig, shutdown)
    taken = [b.port for b in backends if b.port_taken()]
    if taken:
        raise SystemExit(f"backend ports already in use by another server: {taken}")
    for b in backends:
        b.start()

    def supervise() -> None:
        while not stopping.is_set():
            for b in backends:
                if b.proc is not None and b.proc.poll() is not None and b.state != "stopped":
                    log("backend_exited", port=b.port, returncode=b.proc.returncode)
                    b.state = "stopped"
                if b.state == "stopped" and not stopping.is_set():
                    b.start()
                elif b.state == "starting" and b.healthy():
                    b.state = "ready"
                    log("backend_ready", port=b.port, seconds=round(time.time() - b.started))
                elif b.state == "ready":
                    rss = tree_rss_gib(b.proc.pid)
                    others = [o for o in backends if o is not b and o.state == "ready"]
                    alone = len(backends) == 1
                    if rss > args.rss_limit_gib and (others or alone) and \
                            not any(o.state in ("draining", "starting") for o in backends if o is not b):
                        b.state = "draining"
                        log("backend_draining", port=b.port, rss_gib=round(rss, 1))
                elif b.state == "draining" and b.busy == 0:
                    b.stop()
                    b.restarts += 1
                    log("backend_recycled", port=b.port, restarts=b.restarts)
            time.sleep(2)

    threading.Thread(target=supervise, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            ready = [b for b in backends if b.state == "ready"]
            if self.path.startswith("/pool"):
                body = json.dumps([{"port": b.port, "gpu": b.gpu, "state": b.state, "busy": b.busy,
                                    "restarts": b.restarts, "rss_gib": round(tree_rss_gib(b.proc.pid), 1)
                                    if b.proc else None} for b in backends]).encode()
                self.reply(200, "application/json", body)
            elif self.path.startswith("/health"):
                self.reply(*(fetch(ready[0].url + self.path, timeout=10) if ready else
                             (503, "application/json", b'{"ready": false}')))
            else:
                self.reply(*(fetch(ready[0].url + self.path, timeout=30) if ready else
                             (503, "application/json", b'{"error": "no backend ready"}')))

        def do_POST(self) -> None:
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            deadline, chosen = time.time() + args.wait, None
            while chosen is None:
                with lock:
                    ready = [b for b in backends if b.state == "ready"]
                    if ready:
                        n = next(turn)
                        chosen = min(ready, key=lambda b: (b.busy, (backends.index(b) - n) % len(backends)))
                        chosen.busy += 1
                if chosen is None:
                    if time.time() > deadline:
                        self.reply(503, "application/json", b'{"error": "no backend ready"}')
                        return
                    time.sleep(1)
            t0 = time.monotonic()
            try:
                status, kind, body = fetch(chosen.url + self.path, data)
            except Exception as exc:  # the client retries a gateway error as it does a server error
                status, kind, body = 502, "application/json", json.dumps({"error": repr(exc)[:300]}).encode()
            finally:
                with lock:
                    chosen.busy -= 1
            log("request", port=chosen.port, status=status, seconds=round(time.monotonic() - t0, 2))
            self.reply(status, kind, body)

        def log_message(self, *a) -> None:
            pass

    log("pool", port=args.port, backends=args.backend, model=args.model, adapter=args.adapter,
        rss_limit_gib=args.rss_limit_gib)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
