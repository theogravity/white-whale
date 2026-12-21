#!/usr/bin/env python3
"""Session smaller-hosts-20261221: one image request (vision on). Builds a 512 x 512 PNG (top half red, bottom half
blue) in memory, sends it as an OpenAI image_url data URL, prints the answer and the vision counters."""
import base64, json, struct, sys, time, urllib.request, zlib
sys.path.insert(0, sys.argv[1])
import ww_env  # noqa: E402
W = Hh = 512
rows = b"".join(b"\x00" + (b"\xff\x00\x00" if y < Hh // 2 else b"\x00\x00\xff") * W for y in range(Hh))
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, Hh, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
url = "data:image/png;base64," + base64.b64encode(png).decode()
H = dict(ww_env.auth_headers(ww_env.api_key()), **{"Content-Type": "application/json"})
body = {"model": "DeepSeek V4.1 Flash", "temperature": 0, "max_tokens": 200, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": "Which two colours does this image show, and where? Answer in one sentence."}]}]}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8001/v1/chat/completions", data=json.dumps(body).encode(), headers=H), timeout=600))
ans = r["choices"][0]["message"].get("content") or ""
m = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8001/metrics", headers=H), timeout=20))
ok = "red" in ans.lower() and "blue" in ans.lower()
print(json.dumps({"ok": ok, "s": round(time.time() - t, 2), "usage": r.get("usage"), "answer": ans,
                  "warnings": r.get("warnings"), "vision": m.get("vision")}))
sys.exit(0 if ok else 1)
