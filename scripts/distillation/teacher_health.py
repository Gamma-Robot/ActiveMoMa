"""Whether the teacher answers: a gateway's /health can say ok while its upstream fails, so a gateway is sent a short
request; a relay is asked whether its worker is polling. Standard library only: the queue (system python) and the
collection (the BEHAVIOR-1K venv) both import it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check(url: str, model: str, timeout: float = 180.0) -> tuple[bool, str, dict]:
    """(answers, why, what the endpoint said) for the teacher at url (a .../chat/completions address)."""
    base = url.rsplit("/chat/completions", 1)[0].removesuffix("/v1")
    try:
        with HTTP.open(base + "/health", timeout=10) as reply:
            health = json.load(reply)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, f"/health: {exc!r}"[:300], {}
    if "ready" in health:  # a relay: its worker's state, no model call
        return bool(health["ready"]), "relay ready" if health["ready"] else f"relay not ready: {health}"[:300], health
    body = {"model": model, "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
            "max_tokens": 256}
    t0 = time.time()
    try:
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with HTTP.open(request, timeout=timeout) as reply:
            data = json.load(reply)
        return True, f"answered in {time.time() - t0:.1f} s", {"model": data.get("model"), "usage": data.get("usage")}
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.read(300).decode(errors='replace')}", {}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, repr(exc)[:300], {}


def wait(url: str, model: str, seconds: float, every: float = 60.0) -> tuple[bool, str, dict]:
    """check() until it answers or `seconds` have passed."""
    end = time.time() + seconds
    while True:
        ok, why, said = check(url, model)
        if ok or time.time() + every > end:
            return ok, why, said
        print(f"TEACHER not answering ({why}); asking again in {every:.0f} s", flush=True)
        time.sleep(every)


if __name__ == "__main__":
    import sys

    ok, why, said = check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gpt-6-astra")
    print(json.dumps({"ok": ok, "why": why, "said": said}))
    sys.exit(0 if ok else 1)
