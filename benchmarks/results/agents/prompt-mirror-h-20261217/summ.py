"""One line per cold_prefill row: tokens, TTFT, tok/s, content / reasoning hash prefixes."""
import json
import sys

out = []
for line in open(sys.argv[1]):
    if line.startswith("{"):
        d = json.loads(line)
        if "ttft_s" in d:
            n = d.get("prompt_tokens", 0)
            flag = "" if d.get("passed") else f" INVALID(started={d.get('requests_started')})"
            out.append(f"{d.get('seed')}:{n}t {d['ttft_s']:.2f}s {n / d['ttft_s']:.0f}t/s{flag} "
                       f"c={d.get('content_sha256', '')[:8]} r={d.get('reasoning_sha256', '')[:8]}")
print("; ".join(out))
