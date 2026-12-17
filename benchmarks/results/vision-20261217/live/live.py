#!/usr/bin/env python3
"""Live validation of image input against a running White Whale (:8001). Writes results.md next to itself."""
import base64, json, os, sys, time, threading, http.server, socketserver, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__)); IMG = os.path.join(HERE, "images")
KEY = next(l.split("=", 1)[1].strip() for l in open(os.path.expanduser("~/llm/models/.env")) if l.startswith("LITELLM_MASTER_KEY="))
BASE = os.environ.get("BASE", "http://127.0.0.1:8001"); MODEL = os.environ.get("MODEL", "DeepSeek V4.1 Flash")
H = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "x-api-key": KEY, "anthropic-version": "2023-06-01"}
def b64(name): return base64.b64encode(open(os.path.join(IMG, name), "rb").read()).decode()
def mime(name): return "image/jpeg" if name.endswith(".jpg") else "image/png"
def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        return {"status": e.code, "body": e.read().decode()[:500], "headers": dict(e.headers), "t": time.time() - t0}
    hdrs = dict(r.headers)
    if not stream:
        data = r.read().decode(); return {"status": r.status, "json": json.loads(data), "headers": hdrs, "t": time.time() - t0}
    first = None; n = 0
    for line in r:
        if line.startswith(b"data:") and first is None: first = time.time() - t0
        n += 1
    return {"status": r.status, "headers": hdrs, "ttft": first, "t": time.time() - t0, "lines": n}
def oai_img(name): return {"type": "image_url", "image_url": {"url": f"data:{mime(name)};base64,{b64(name)}"}}
def ant_img(name): return {"type": "image", "source": {"type": "base64", "media_type": mime(name), "data": b64(name)}}
def chat(parts, max_tokens=400, thinking=False, stream=False):
    return post("/v1/chat/completions", {"model": MODEL, "max_tokens": max_tokens, "temperature": 0, "stream": stream,
        "chat_template_kwargs": {"thinking": thinking}, "messages": [{"role": "user", "content": parts}]}, stream)
def text_of(r):
    if "json" not in r: return r.get("body", "")
    j = r["json"]
    if "choices" in j: m = j["choices"][0]["message"]; return (m.get("content") or "") + " | reasoning: " + (m.get("reasoning") or m.get("reasoning_content") or "")[:300]
    if "content" in j: return " ".join(b.get("text", "") for b in j["content"] if b.get("type") == "text")
    if "output" in j: return " ".join(c.get("text", "") for o in j["output"] for c in o.get("content", []) if c.get("type") == "output_text")
    return json.dumps(j)[:400]
def metrics():
    r = urllib.request.urlopen(urllib.request.Request(BASE + "/metrics", headers=H), timeout=30); return json.loads(r.read()).get("vision", {})
results = []
def record(name, r, expect=None, extra=""):
    txt = text_of(r); ok = None if expect is None else any(e.lower() in txt.lower() for e in expect)
    results.append((name, r.get("status"), f"{r.get('t', 0):.1f}", r.get("headers", {}).get("x-white-whale-image-warnings", ""), ok, (txt[:220] + extra).replace("\n", " ")))
    print(f"[{name}] status={r.get('status')} t={r.get('t',0):.1f}s warn={r.get('headers',{}).get('x-white-whale-image-warnings','')} ok={ok}\n  {txt[:300]!r}", flush=True)
VLLM = os.environ.get("VLLM") == "1"
m0 = {} if VLLM else metrics(); print("vision metrics before:", json.dumps(m0))
# 1. OpenAI wire, five images
record("oai code.png bug+secret", chat([oai_img("code.png"), {"type": "text", "text": "What bug is in this code, and what is the secret word in the comment? Be brief."}]), ["ORCHID-73"], "")
record("oai chart.png", chat([oai_img("chart.png"), {"type": "text", "text": "Which day had the most tickets closed, and how many? Answer briefly."}]), ["Thu"])
record("oai alpha.png", chat([oai_img("alpha.png"), {"type": "text", "text": "What text is in this image?"}]), ["TRANSPARENT"])
record("oai tiny_green.png", chat([oai_img("tiny_green.png"), {"type": "text", "text": "What single colour is this image? One word."}]), ["green"])
record("oai sun.jpg", chat([oai_img("sun.jpg"), {"type": "text", "text": "Describe the shape and its colour in one sentence."}]), ["yellow"])
# 2. Anthropic wire
if not VLLM: record("anthropic chart.png", post("/v1/messages", {"model": MODEL, "max_tokens": 300, "messages": [{"role": "user", "content": [ant_img("chart.png"), {"type": "text", "text": "Which day had the most tickets closed, and how many? Answer briefly."}]}]}), ["Thu"])
# 3. Responses wire
record("responses tiny_green", post("/v1/responses", {"model": MODEL, "max_output_tokens": 200, "input": [{"role": "user", "content": [{"type": "input_text", "text": "What single colour is this image? One word."}, {"type": "input_image", "image_url": f"data:image/png;base64,{b64('tiny_green.png')}"}]}]}), ["green"])
# 4. image inside a tool_result (Anthropic)
if not VLLM: record("anthropic tool_result image", post("/v1/messages", {"model": MODEL, "max_tokens": 300, "tools": [{"name": "screenshot", "description": "Take a screenshot", "input_schema": {"type": "object", "properties": {}}}],
    "messages": [{"role": "user", "content": "Take a screenshot and tell me the secret word written in it."},
                 {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "screenshot", "input": {}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [ant_img("code.png")]}]}]}), ["ORCHID-73"])
# 5. http URL fetch from a loopback server, a refused URL, and garbage bytes
class Q(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
os.chdir(IMG); srv = socketserver.TCPServer(("127.0.0.1", 8765), Q); threading.Thread(target=srv.serve_forever, daemon=True).start()
record("oai http url chart.png", chat([{"type": "image_url", "image_url": {"url": "http://127.0.0.1:8765/chart.png"}}, {"type": "text", "text": "Which day had the most tickets closed? One word."}]), ["Thu"])
record("oai http url refused (closed port)", chat([{"type": "image_url", "image_url": {"url": "http://127.0.0.1:8766/none.png"}}, {"type": "text", "text": "What is in the image? If none, say so in one sentence."}]))
record("oai garbage bytes", chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"not an image at all" * 10).decode()}}, {"type": "text", "text": "What is in the image? If none, say so in one sentence."}]))
srv.shutdown()
# 6. cached turn: same two-image request twice, streamed TTFT; metrics before/after
req = [oai_img("code.png"), oai_img("chart.png"), {"type": "text", "text": "Summarise both images in two sentences."}]
m1 = {} if VLLM else metrics(); a = chat(req, max_tokens=120, stream=True); m2 = {} if VLLM else metrics(); b = chat(req, max_tokens=120, stream=True); m3 = {} if VLLM else metrics()
results.append(("cached turn TTFT (first / second)", f"{a['status']}/{b['status']}", f"{a['ttft']:.2f}s / {b['ttft']:.2f}s", "", None, f"encodes {m1.get('encodes')}->{m2.get('encodes')}->{m3.get('encodes')}, restored_spans {m1.get('restored_spans')}->{m2.get('restored_spans')}->{m3.get('restored_spans')}"))
print("cached turn:", results[-1])
m9 = {} if VLLM else metrics(); print("vision metrics after:", json.dumps(m9))
with open(os.path.join(HERE, os.environ.get("RESULTS", "results.md")), "w") as f:
    f.write("| Check | Status | Time | Warnings | Expected found | Answer (start) |\n|---|---|---|---|---|---|\n")
    for r in results: f.write("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |\n")
    f.write("\nvision metrics before: " + json.dumps(m0) + "\n\nvision metrics after: " + json.dumps(m9) + "\n")
print("written", os.path.join(HERE, os.environ.get("RESULTS", "results.md")))
