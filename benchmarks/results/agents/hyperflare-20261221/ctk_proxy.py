#!/usr/bin/env python3
"""Session hyperflare-20261221: request-rewriting pass-through for the untimed quality phase only.

The quality probe's scripts (the vLLM stack's bench/run_quality.sh and the recipe scripts it calls) and tools/needles.py
switch thinking with `chat_template_kwargs.thinking` (and `chat_template_kwargs.reasoning_effort: "none"`). Hyperflare's
DeepSeek encoder rejects the key `thinking` (HTTP 400 "unsupported DeepSeek prompt option: thinking") and the value
"none" there; it takes `enable_thinking` (probes P0 / P1). This proxy rewrites, in JSON request bodies only:
  chat_template_kwargs.thinking: X            -> chat_template_kwargs.enable_thinking: X (unless already given)
  chat_template_kwargs.reasoning_effort: none -> dropped, chat_template_kwargs.enable_thinking: false
and forwards everything else unchanged (headers incl. Authorization, the response streamed back as it arrives).
Usage: ctk_proxy.py PORT UPSTREAM LOGFILE   (listens on 127.0.0.1:PORT; the log records rewrites, never headers)"""
import http.client
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PORT, UPSTREAM, LOG = int(sys.argv[1]), urlsplit(sys.argv[2]), sys.argv[3]
lock = threading.Lock()


def rewrite(body: bytes) -> tuple[bytes, list[str]]:
    try:
        data = json.loads(body)
    except ValueError:
        return body, []
    ctk = data.get("chat_template_kwargs") if isinstance(data, dict) else None
    if not isinstance(ctk, dict):
        return body, []
    notes = []
    if "thinking" in ctk:
        v = ctk.pop("thinking")
        ctk.setdefault("enable_thinking", v)
        notes.append(f"thinking={v!r}->enable_thinking={ctk['enable_thinking']!r}")
    if ctk.get("reasoning_effort") == "none":
        ctk.pop("reasoning_effort")
        ctk["enable_thinking"] = False
        notes.append("reasoning_effort=none->enable_thinking=False")
    return json.dumps(data).encode(), notes


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # the response ends when the connection closes (streams pass through unbuffered)

    def _forward(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        notes = []
        if body is not None:
            body, notes = rewrite(body)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection")}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(UPSTREAM.hostname, UPSTREAM.port, timeout=7200)
        conn.request(method, self.path, body=body, headers=headers)
        resp = conn.getresponse()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                self.send_header(k, v)
        self.end_headers()
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            self.wfile.write(chunk)
            self.wfile.flush()
        conn.close()
        with lock, open(LOG, "a") as f:
            f.write(json.dumps(dict(method=method, path=self.path, status=resp.status, rewrites=notes)) + "\n")

    def do_POST(self):
        self._forward("POST")

    def do_GET(self):
        self._forward("GET")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
