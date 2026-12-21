#!/usr/bin/env python3
"""Session hyperflare-20261221 probe: one request per request shape the fixtures send, against :8001 (key from API_KEY).
Prints one JSON line per check: HTTP status, finish reason, reasoning / content length, usage, a content hash. Not timed."""
import hashlib, json, os, sys, time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
TOOLS = Path(__file__).resolve().parents[4] / "tools"
sys.path.insert(0, str(TOOLS))
BASE = "http://127.0.0.1:8001"; KEY = os.environ["API_KEY"]; M = "DeepSeek V4.1 Flash"
H = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}
Q = [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]

def call(path, body=None, stream=False):
    t = time.time()
    req = Request(BASE + path, None if body is None else json.dumps(body).encode(), H)
    try:
        with urlopen(req, timeout=600) as r:
            raw = r.read().decode()
            code = r.status
    except HTTPError as e:
        return e.code, e.read().decode()[:600], time.time() - t
    if stream:
        chunks = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]
        return code, chunks, time.time() - t
    return code, json.loads(raw), time.time() - t

def summ(name, body, stream=False, path="/v1/chat/completions"):
    code, r, dt = call(path, body, stream)
    out = dict(check=name, http=code, s=round(dt, 2))
    if code != 200:
        out["error"] = r
    elif stream:
        rc = "".join((c["choices"][0]["delta"].get("reasoning_content") or c["choices"][0]["delta"].get("reasoning") or "") for c in r if c.get("choices"))
        ct = "".join((c["choices"][0]["delta"].get("content") or "") for c in r if c.get("choices"))
        tc = [c["choices"][0]["delta"].get("tool_calls") for c in r if c.get("choices") and c["choices"][0]["delta"].get("tool_calls")]
        fin = [c["choices"][0].get("finish_reason") for c in r if c.get("choices") and c["choices"][0].get("finish_reason")]
        out.update(chunks=len(r), reasoning_chars=len(rc), content=ct[:120], content_sha=hashlib.sha256(ct.encode()).hexdigest()[:12],
                   tool_call_chunks=len(tc), finish=fin, usage=r[-1].get("usage"), timings=r[-1].get("timings"))
    else:
        if path == "/tokenize":
            out.update(count=r.get("count"), n=len(r.get("tokens") or []), keys=sorted(r)[:8], tokens=r.get("tokens"))
        else:
            ch = r["choices"][0]; msg = ch["message"]
            rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
            ct = msg.get("content") or ""
            out.update(finish=ch.get("finish_reason"), reasoning_chars=len(rc), content=ct[:120],
                       content_sha=hashlib.sha256(ct.encode()).hexdigest()[:12], tool_calls=msg.get("tool_calls"), usage=r.get("usage"))
    print(json.dumps(out), flush=True)
    return out

def main():
    code, models, _ = call("/v1/models")
    print(json.dumps(dict(check="models", http=code, body=models)), flush=True)
    b = lambda **kw: {"model": M, "messages": Q, "max_tokens": 200, "temperature": 0, **kw}
    summ("default (no thinking field), T=0", b())
    summ("default repeat (greedy determinism)", b())
    summ("top-level reasoning_effort none (six_streams)", b(reasoning_effort="none"))
    summ("ctk thinking false (long_decode tokenize, test-image)", b(chat_template_kwargs={"thinking": False}))
    summ("ctk enable_thinking+thinking false (quality probe, needles.py)", b(chat_template_kwargs={"enable_thinking": False, "thinking": False}))
    summ("ctk reasoning_effort none (len_sweep, needle-test)", b(chat_template_kwargs={"reasoning_effort": "none"}))
    summ("app_build: thinking enabled + ctk high (vLLM app arms)", b(thinking={"type": "enabled"}, chat_template_kwargs={"thinking": True, "reasoning_effort": "high"}))
    summ("ctk high only", b(chat_template_kwargs={"thinking": True, "reasoning_effort": "high"}))
    summ("T=1 seed 7", b(temperature=1, seed=7))
    summ("T=1 seed 7 repeat", b(temperature=1, seed=7))
    summ("T=1 seed 8", b(temperature=1, seed=8))
    summ("stream include_usage, T=0", b(stream=True, stream_options={"include_usage": True}), stream=True)
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    summ("tool call (stream)", {"model": M, "messages": [{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
         "tools": tools, "max_tokens": 400, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
         "thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}}, stream=True)
    # /tokenize as long_decode.py --external sends it, against the local thinking-disabled encoding
    msgs = [{"role": "user", "content": "Write a haiku about rivers."}]
    t = summ("/tokenize (long_decode --external)", {"model": M, "messages": msgs, "add_generation_prompt": True,
              "chat_template_kwargs": {"thinking": False}}, path="/tokenize")
    try:
        from six_streams import chat_ids, load_tokenizer
        import ww_env
        tok = load_tokenizer(Path(ww_env.model_file("tokenizer.json")))
        local = chat_ids(tok, msgs)
        print(json.dumps(dict(check="tokenize matches local chat_ids", equal=t.get("tokens") == local, local=local, served=t.get("tokens"))), flush=True)
    except Exception as e:  # noqa: BLE001
        print(json.dumps(dict(check="tokenize local compare", error=repr(e))), flush=True)
    summ("prompt usage: 2nd identical prompt cached_tokens", b())


if __name__ == "__main__":
    main()
