#!/usr/bin/env python3
"""Harness-neutral proxy for the benchmark matrix (MATRIX_PROTOCOL.md): the two gateway rules every configuration gets.

The server-only configurations (C0, C1, C2, C4) run behind this proxy, so client stop strings act on the answer only,
as they do in the gateway (C3). llama-server also matches stop strings inside the reasoning. lm-eval's AIME and GPQA
tasks send "Question:", which the model writes while it re-reads the prompt, so attempts end inside the thinking
block with no answer (EXPERIMENTS.md E9, E13).

Second rule, as the gateway's GW_FORCE_SAMPLING: the client's sampling values are dropped, so the server's launch
values apply (model card for C0-C2, vendor values for C4). lm-eval's chat client always sends a temperature, 0 unless
the task sets one (AIME and GPQA ask for 0.0), which would make the server-only configurations decode greedily, and
Qwen advises against greedy decoding with thinking.

Everything else passes through unchanged: no thinking budget, no vote. The log records where the first stop string
sat in the reasoning, so the same run also gives the exact score without the stop rule, i.e. as anyone would run it.

Usage: stop_proxy.py UPSTREAM_PORT [PORT [LOG]]   (defaults: PORT 8080, LOG logs/stop_proxy.jsonl)
       stop_proxy.py --self-test
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, List, Optional, Tuple, Type

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# same rules and answer extraction as C3
from gateway import SAMPLING_KEYS, append_jsonl, apply_stops, final_answer, last_user_text, parse_stops  # noqa: E402

DEFAULT_PORT = 8080
DEFAULT_LOG = os.path.join(HERE, "logs", "stop_proxy.jsonl")
Response = Tuple[int, str, bytes]


def send_bytes(handler: BaseHTTPRequestHandler, status: int, ctype: str, data: bytes) -> None:
    """Send a complete response with a Content-Length."""
    handler.send_response(status)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def make_handler(upstream: str, log: str) -> Type[BaseHTTPRequestHandler]:
    """Request handler class that forwards to `upstream` (base URL) and appends one record per chat answer to `log`."""

    class Handler(BaseHTTPRequestHandler):
        def forward(self, method: str, body: Optional[bytes] = None) -> Response:
            """Send the request upstream; returns (status, content type, body). HTTP errors are relayed as they are;
            an unreachable or failing connection becomes a 502 with a JSON error body."""
            req = urllib.request.Request(upstream + self.path, data=body, method=method,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=7200) as r:
                    return r.status, r.headers.get("Content-Type", "application/json"), r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.headers.get("Content-Type", "application/json"), e.read()
            except OSError as e:  # URLError (refused, DNS), timeouts, resets
                reason = getattr(e, "reason", e)
                return 502, "application/json", json.dumps({"error": f"stop_proxy: upstream request failed: {reason}"}).encode()

        def send(self, status: int, ctype: str, data: bytes) -> None:
            """Send a complete response."""
            send_bytes(self, status, ctype, data)

        def do_GET(self) -> None:
            """Pass GET requests through."""
            self.send(*self.forward("GET"))

        def do_POST(self) -> None:
            """Chat completions get the two rules; every other POST passes through."""
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.path.startswith("/v1/chat/completions"):
                return self.send(*self.forward("POST", raw))
            body, t0 = json.loads(raw), time.time()
            if body.get("stream"):  # fail loudly: a streamed answer could not be cut, so it would differ from C3 unseen
                return self.send(400, "application/json", b'{"error": "stop_proxy: streaming is not supported"}')
            stops = parse_stops(body)
            dropped = {k: body.pop(k) for k in SAMPLING_KEYS if k in body}
            status, ctype, data = self.forward("POST", json.dumps(body).encode())
            if status != 200:
                return self.send(status, ctype, data)
            d = json.loads(data)
            sr = [apply_stops(c, stops) for c in d.get("choices", [])]
            append_jsonl(log, {
                "t": round(t0), "model": body.get("model"), "question": last_user_text(body.get("messages", [])),
                "stops": stops, "dropped_sampling": dropped,
                "stop_in_reasoning": sr,  # >= 0: without the proxy this answer would be empty
                "finish_reason": [c.get("finish_reason") for c in d.get("choices", [])],
                "final": [final_answer((c.get("message") or {}).get("content")) for c in d.get("choices", [])],
                "completion_tokens": d.get("usage", {}).get("completion_tokens"),
                "seconds": round(time.time() - t0, 1)})
            self.send(200, "application/json", json.dumps(d).encode())

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def serve(upstream_port: int, port: int = DEFAULT_PORT, log: str = DEFAULT_LOG) -> ThreadingHTTPServer:
    """Create (not start) the proxy server on 127.0.0.1:port in front of 127.0.0.1:upstream_port."""
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(f"http://127.0.0.1:{upstream_port}", log))
    return srv


def self_test() -> None:
    """Run the proxy against a fake llama-server and check the two rules and the log record."""
    seen = {}

    class Fake(BaseHTTPRequestHandler):  # stands in for llama-server
        def do_GET(self) -> None:
            self.reply({"data": [{"id": "fake"}]})

        def do_POST(self) -> None:
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply({"choices": [{"finish_reason": "stop", "message": {
                "reasoning_content": "Re-read it. Question: find x. So x = 42.",
                "content": "The answer is \\boxed{42}.\n\nQuestion: next one"}}], "usage": {"completion_tokens": 17}})

        def reply(self, obj: Any) -> None:
            send_bytes(self, 200, "application/json", json.dumps(obj).encode())

        def log_message(self, *args: Any) -> None:
            pass

    up = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    log = os.path.join(tempfile.mkdtemp(), "stop_proxy.jsonl")
    px = serve(up.server_address[1], 0, log)
    for s in (up, px):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{px.server_address[1]}"

    def post(obj: Any) -> Tuple[int, Any]:
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(obj).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    msgs = [{"role": "user", "content": "Question: find x.\nAnswer:"}]
    st, d = post({"model": "m", "messages": msgs, "stop": ["Question:"], "temperature": 0.0, "max_tokens": 38912, "seed": 3})
    assert st == 200 and "stop" not in seen["body"] and "temperature" not in seen["body"], (st, seen)
    assert seen["body"]["max_tokens"] == 38912 and seen["body"]["seed"] == 3, seen
    assert d["choices"][0]["message"]["content"] == "The answer is \\boxed{42}.\n\n", d
    with open(log) as f:
        rec = json.loads(f.read().splitlines()[-1])
    assert rec["stop_in_reasoning"] == [12] and rec["final"] == ["42"] and rec["stops"] == ["Question:"], rec
    assert rec["dropped_sampling"] == {"temperature": 0.0}, rec
    st, d = post({"model": "m", "messages": msgs, "stop": "Question:", "stream": True})
    assert st == 400, (st, d)
    with urllib.request.urlopen(base + "/v1/models") as r:
        assert json.loads(r.read())["data"][0]["id"] == "fake"
    px.shutdown()
    up.shutdown()
    # upstream not reachable: the client gets a 502 with an error body, not a dropped connection
    up.server_close()
    dead = serve(up.server_address[1], 0, log)
    threading.Thread(target=dead.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{dead.server_address[1]}"
    st, d = post({"model": "m", "messages": msgs})
    assert st == 502 and "upstream request failed" in d["error"], (st, d)
    dead.shutdown()
    print("stop_proxy self-test passed")


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: UPSTREAM_PORT [PORT [LOG]] serves the proxy, --self-test runs the self-test, no arguments print usage."""
    argv = sys.argv if argv is None else argv
    if argv[1:] == ["--self-test"]:
        self_test()
    elif len(argv) >= 2:
        upstream_port = int(argv[1])
        port = int(argv[2]) if len(argv) > 2 else DEFAULT_PORT
        log = argv[3] if len(argv) > 3 else DEFAULT_LOG
        srv = serve(upstream_port, port, log)
        print(f"[stop_proxy] ready on http://127.0.0.1:{srv.server_address[1]}/v1 -> :{argv[1]}", flush=True)
        srv.serve_forever()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
