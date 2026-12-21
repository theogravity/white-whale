#!/usr/bin/env python3
"""Session smaller-hosts-20261221: a three-turn chat on /v1/chat/completions (T = 0) that extends the engine's own
previous answer each turn, so decode-KV reuse (WW_PREFIX_OWN_OUTPUT_KV=1) restores the decode-written state.
Two chains: thinking off, and thinking on with a tool declared (thinking responses without tools store no snapshot,
CONFIGURATION.md). Prints one JSON line per turn with the own_output counters before and after."""
import json, sys, time, urllib.request
sys.path.insert(0, sys.argv[1])  # the checkout's tools/
import ww_env  # noqa: E402
BASE = "http://127.0.0.1:8001"
H = dict(ww_env.auth_headers(ww_env.api_key()), **{"Content-Type": "application/json"})
def call(path, body=None):
    r = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers=H)
    return json.load(urllib.request.urlopen(r, timeout=900))
def oo():
    return call("/metrics")["own_output"]
TOOL = [{"type": "function", "function": {"name": "lookup", "description": "Look up a word in a dictionary.",
         "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}}}]
Q = ["Write a short paragraph (about 120 words) about lighthouses.",
     "Now summarise your paragraph in two sentences.",
     "Give the paragraph a title of at most six words."]
fail = 0
for chain, extra in (("thinking-off", {"thinking": {"type": "disabled"}}), ("thinking-on-tools", {"tools": TOOL})):
    msgs = []
    for i, q in enumerate(Q):
        msgs.append({"role": "user", "content": q})
        a = oo(); t = time.time()
        try:
            r = call("/v1/chat/completions", dict({"model": "DeepSeek V4.1 Flash", "temperature": 0, "max_tokens": 1500,
                                                   "messages": msgs}, **extra))
            m = r["choices"][0]["message"]; ok = bool(m.get("content")) and r["choices"][0]["finish_reason"] == "stop"
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"chain": chain, "turn": i + 1, "error": str(e)})); fail += 1; break
        time.sleep(1); b = oo()
        msgs.append({"role": "assistant", "content": m.get("content")})
        print(json.dumps({"chain": chain, "turn": i + 1, "ok": ok, "s": round(time.time() - t, 2),
                          "usage": r.get("usage"), "content_head": (m.get("content") or "")[:80],
                          "kv_stores": b["kv_stores"] - a["kv_stores"], "kv_restores": b["kv_restores"] - a["kv_restores"],
                          "kv_reused_decode_rows": b["kv_reused_decode_rows"] - a["kv_reused_decode_rows"],
                          "kv_restore_rows_saved": b["kv_restore_rows_saved"] - a["kv_restore_rows_saved"]}))
        fail += not ok
print(json.dumps({"final_own_output": oo()}))
sys.exit(1 if fail else 0)
