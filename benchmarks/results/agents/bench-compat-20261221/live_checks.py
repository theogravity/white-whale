#!/usr/bin/env python3
"""Live checks of the bench-compat API changes (session bench-compat-20261221) against a running engine.

Continuous usage, ignore_eos, /metrics negotiation and the WW_METRICS_FORMAT runtime flip; tiny greedy requests.
The key comes from the environment (API_KEY), never from an argument. Usage: python3 -I live_checks.py OUT.jsonl
Exit 0 when every check passes.
"""
import hashlib
import json
import os
import sys
import urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:8001")
KEY = os.environ.get("API_KEY", "")
MODEL = "DeepSeek V4.1 Flash"
results = []


def http(method, path, body=None, headers=None, timeout=900):
    h = {"Authorization": f"Bearer {KEY}"} if KEY else {}
    h.update(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def check(name, ok, **info):
    results.append({"check": name, "ok": bool(ok), **info})
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info)[:400], flush=True)


def chat(extra):
    body = {"model": MODEL, "temperature": 0, "messages": [{"role": "user", "content": PROMPT}], **extra}
    code, _, raw = http("POST", "/v1/chat/completions", body)
    assert code == 200, raw[:300]
    v = json.loads(raw)
    m = v["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "usage": v["usage"], "finish": v["choices"][0]["finish_reason"]}


def stream(extra):
    body = {"model": MODEL, "temperature": 0, "stream": True, "messages": [{"role": "user", "content": PROMPT}], **extra}
    code, _, raw = http("POST", "/v1/chat/completions", body)
    assert code == 200, raw[:300]
    chunks = []
    for line in raw.decode().splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            chunks.append(json.loads(line[6:]))
    content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks if c["choices"])
    finish = next((c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]), None)
    return {"content": content, "reasoning": reasoning, "chunks": chunks, "finish": finish}


def digest(r):
    return hashlib.sha256((r["reasoning"] + "\x00" + r["content"]).encode()).hexdigest()[:12]


def metrics(headers=None, query=""):
    code, h, raw = http("GET", "/metrics" + query, headers=headers)
    return code, h.get("Content-Type", h.get("content-type", "")), raw.decode()


# ---- /metrics negotiation ----
code, ctype, body = metrics()
check("metrics default is JSON", code == 200 and ctype.startswith("application/json") and "generated_tokens" in json.loads(body), ctype=ctype)
for label, headers, query in [("Accept text/plain", {"Accept": "text/plain"}, ""),
                              ("Prometheus scraper Accept", {"Accept": "application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.4,*/*;q=0.1"}, ""),
                              ("?format=prometheus", None, "?format=prometheus")]:
    code, ctype, body = metrics(headers, query)
    check(f"metrics {label} is Prometheus", code == 200 and ctype.startswith("text/plain; version=0.0.4")
          and "vllm:" in body[:2000] and "\nwhite_whale_generation_tokens_total " in body, ctype=ctype, bytes=len(body))
code, ctype, body = metrics({"Accept": "*/*"})
check("metrics */* is JSON", ctype.startswith("application/json"), ctype=ctype)

# ---- continuous usage: identity with the plain request, monotonic usage ----
PROMPT = "Write a Python function that reverses a string."
cold = chat({"max_tokens": 400})
plain = chat({"max_tokens": 400})
s = stream({"max_tokens": 400, "stream_options": {"include_usage": True, "continuous_usage_stats": True}})
explicit = chat({"max_tokens": 400, "ignore_eos": False})
check("plain request repeatable (info)", digest(cold) == digest(plain), cold=digest(cold), warm=digest(plain))
check("continuous-usage stream text equals the plain request", digest(s) == digest(plain) and s["finish"] == plain["finish"],
      stream=digest(s), plain=digest(plain), finish=s["finish"])
check("ignore_eos false equals the plain request", digest(explicit) == digest(plain), explicit=digest(explicit))
usage = [c.get("usage") for c in s["chunks"]]
final = s["chunks"][-1]
comp = [u["completion_tokens"] for u in usage[:-1] if u]
check("every chunk carries usage", all(u is not None for u in usage), chunks=len(usage))
check("usage monotonic, first 0", comp == sorted(comp) and comp[0] == 0, first=comp[0], last=comp[-1])
check("finish chunk usage equals the final usage", comp[-1] == final["usage"]["completion_tokens"] and final["choices"] == [],
      finish=comp[-1], final=final["usage"]["completion_tokens"])
check("stream tokens equal the plain request", final["usage"]["completion_tokens"] == plain["usage"]["completion_tokens"],
      stream=final["usage"]["completion_tokens"], plain=plain["usage"]["completion_tokens"])
check("total = prompt + completion on every chunk",
      all(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] for u in usage if u))
steps = [b - a for a, b in zip(comp, comp[1:])]
check("several tokens per chunk occur (speculative steps; info)", True, max_step=max(steps), chunks_with_more_than_one=sum(1 for x in steps if x > 1))

# ---- ignore_eos ----
PROMPT = "Reply with the word ok."
chat({"max_tokens": 256})  # the first request of this prompt: later ones are compared with each other
short = chat({"max_tokens": 256})
ign = chat({"max_tokens": 256, "ignore_eos": True})
check("plain short answer ends before the limit", short["finish"] == "stop" and short["usage"]["completion_tokens"] < 256,
      tokens=short["usage"]["completion_tokens"])
check("ignore_eos runs to max_tokens", ign["usage"]["completion_tokens"] == 256 and ign["finish"] == "length",
      tokens=ign["usage"]["completion_tokens"], finish=ign["finish"])
check("ignore_eos keeps the plain answer as its prefix",
      ign["reasoning"].startswith(short["reasoning"]) and ign["content"].startswith(short["content"]),
      plain_content=short["content"][:80], ignore_content=ign["content"][:160])
check("no end-of-sequence text", "end▁of▁sentence" not in ign["content"] + ign["reasoning"])
si = stream({"max_tokens": 256, "ignore_eos": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}})
check("ignore_eos stream reaches max_tokens with continuous usage",
      si["chunks"][-1]["usage"]["completion_tokens"] == 256 and si["finish"] == "length")
code, _, raw = http("POST", "/v1/chat/completions", {"model": MODEL, "ignore_eos": "yes", "messages": [{"role": "user", "content": "x"}]})
check("non-boolean ignore_eos is a 400", code == 400, code=code)

# ---- WW_METRICS_FORMAT runtime flip ----
_, _, before = http("GET", "/admin/flags")
before = json.loads(before)
code, _, raw = http("POST", "/admin/flags", {"set": {"WW_METRICS_FORMAT": "prometheus"}})
check("flag set", code == 200, code=code, body=raw[:200].decode())
code, ctype, body = metrics()
check("flag on: no Accept gets Prometheus", ctype.startswith("text/plain"), ctype=ctype)
code, ctype, body = metrics({"Accept": "application/json"})
check("flag on: Accept application/json gets JSON", ctype.startswith("application/json"), ctype=ctype)
code, _, raw = http("POST", "/admin/flags/reset", {})
code2, ctype, body = metrics()
check("flag reset: JSON again", code == 200 and ctype.startswith("application/json"), ctype=ctype)
_, _, after = http("GET", "/admin/flags")
after = json.loads(after)
check("flags back to the boot values", after["flags"] == before["flags"])

with open(sys.argv[1], "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")
failed = [r["check"] for r in results if not r["ok"] and "(info)" not in r["check"]]
print(f"{len(results) - len(failed)}/{len(results)} passed" + (f"; FAILED: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
