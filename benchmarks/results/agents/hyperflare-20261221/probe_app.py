#!/usr/bin/env python3
"""Session hyperflare-20261221 probe P3: app_build.py's T = 0 arm with every HTTP error body printed (P2: HTTP 400 on
the T = 0 arm only). Runs app_build's main with urlopen wrapped."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import urllib.request
from urllib.error import HTTPError
import app_build
orig = app_build.urlopen
def wrapped(req, *a, **kw):
    try:
        return orig(req, *a, **kw)
    except HTTPError as e:
        body = e.read().decode(errors="replace")
        sent = json.loads(req.data) if getattr(req, "data", None) else {}
        print(json.dumps(dict(check="app_build HTTP error", code=e.code, body=body[:800],
                              sent_keys=sorted(sent), temperature=sent.get("temperature"), seed=sent.get("seed"),
                              n_messages=len(sent.get("messages", [])), max_tokens=sent.get("max_tokens"))), flush=True)
        raise
app_build.urlopen = wrapped
sys.argv = ["app_build.py", "--base", "http://127.0.0.1:8001", "--chat-template-kwargs",
            '{"enable_thinking": true, "reasoning_effort": "high"}', "--tasks", "plan-configurator-state", "--max-tokens", "1024"]
app_build.main()
