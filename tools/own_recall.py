#!/usr/bin/env python3
"""Long multi-turn consistency probe: does the model still use what it said itself many turns earlier?

The quality co-gate of decode-KV reuse (WW_PREFIX_OWN_OUTPUT_KV, docs/notes/reuse-decode-kv-2026-12-20.md): with the
flag on, every later turn restores the KV the decode wrote for the model's previous answers instead of recomputing it
with the prompt kernels, so the history the model attends to holds its own answers in decode-written form. This probe
puts facts only in those answers and asks for them back.

Each conversation (greedy, thinking off, think_style none, max_tokens 160) runs --turns turns after a frozen
document of about --history tokens (deterministic filler, one per conversation):
  - the first half "produce": module k gets a code the model invents ("CODE=<6 capitals>; PURPOSE=<one sentence>");
  - the second half "recall": "what code did you give module j?" for a seeded permutation of the produced modules.
The assistant turns are re-sent verbatim (thinking off: the template re-renders an answer as its text and the
end-of-sentence token, the generated tokens when the text round-trips through the tokenizer), so from the second turn
on every prompt extends the previous prompt and answer.

  python3 -I own_recall.py --out RUN.jsonl [--conversations 8] [--turns 20] [--history 20000] [--conc 4] [--base URL]
  python3 -I own_recall.py --compare OFF.jsonl ON.jsonl    recall accuracy of both, answer and text agreement

Each line: conv, turn, kind (produce / recall), module, prompt_tokens, restored (usage cached tokens), sha256 of the
text, the parsed code, and for recall the expected code (the model's own produce answer) and correct. A last line
`{"summary": true, ...}`: produce turns with a parseable code, recall correct / total, restored share of later prompts.
Key and base resolve as for the other tools (tools/ww_env.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ww_env  # noqa: E402

SYSTEM = ("You are the architect of a large software project. The document below holds the project's notes. Answer "
          "every question in exactly the format it asks for, with nothing else.")
MODULES = ["ledger", "scheduler", "billing", "auth", "search", "export", "audit", "cache", "router", "mailer", "gateway",
           "inventory", "reports", "sync", "uploader", "metrics", "planner", "notifier", "archiver", "importer"]
CODE_RE = re.compile(r"CODE\s*=\s*([A-Z0-9]{4,10})")


def filler(conv: int, tokens: int) -> str:
    """A deterministic project document of roughly `tokens` tokens (~12 tokens per line)."""
    rng = random.Random(1000 + conv)
    words = ["queue", "retry", "index", "shard", "lease", "token", "batch", "window", "replica", "checkpoint", "budget",
             "latency", "schema", "cursor", "backoff", "quota"]
    lines = []
    for i in range(max(1, tokens // 12)):
        lines.append(f"Note {i}: {rng.choice(words)} {rng.choice(words)} set to {rng.randint(1, 999)} in zone "
                     f"{rng.randint(1, 40)}.")
    return "\n".join(lines)


def plan(conv: int, turns: int) -> list[tuple[str, str]]:
    """The conversation's turns: (kind, module)."""
    rng = random.Random(77 + conv)
    produce = rng.sample(MODULES, max(1, turns // 2))
    recall = produce[:]
    rng.shuffle(recall)
    return [("produce", m) for m in produce] + [("recall", m) for m in recall[:turns - len(produce)]]


def question(kind: str, module: str) -> str:
    if kind == "produce":
        return (f"Module '{module}': invent a code for it made of exactly 6 random capital letters, and state its "
                "purpose in one sentence. Reply exactly as: CODE=<code>; PURPOSE=<sentence>")
    return f"Earlier you gave module '{module}' a code. What was it? Reply exactly as: CODE=<code>"


def parse_code(text: str) -> str | None:
    m = CODE_RE.search(text or "")
    return m.group(1) if m else None


def ask(base, key, model, msgs, max_tokens):
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "think_style": "none",
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **ww_env.auth_headers(key)})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    return (out["choices"][0]["message"].get("content") or ""), out.get("usage", {}), time.time() - t0


def run_conv(base, key, model, conv, turns, history, max_tokens):
    msgs = [{"role": "system", "content": SYSTEM + "\n\n" + filler(conv, history)}]
    codes, rows = {}, []
    for turn, (kind, module) in enumerate(plan(conv, turns)):
        msgs.append({"role": "user", "content": question(kind, module)})
        text, usage, s = ask(base, key, model, msgs, max_tokens)
        msgs.append({"role": "assistant", "content": text})
        code = parse_code(text)
        row = dict(conv=conv, turn=turn, kind=kind, module=module, prompt_tokens=usage.get("prompt_tokens"),
                   restored=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   output_tokens=usage.get("completion_tokens"), seconds=round(s, 3),
                   sha256=hashlib.sha256(text.encode()).hexdigest()[:12], code=code, text=text)
        if kind == "produce":
            codes[module] = code
        else:
            row["expected"] = codes.get(module)
            row["correct"] = code is not None and code == codes.get(module)
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict:
    prod = [r for r in rows if r["kind"] == "produce"]
    rec = [r for r in rows if r["kind"] == "recall"]
    later = [r for r in rows if r["turn"] > 0 and r.get("prompt_tokens")]
    restored = sum(r.get("restored") or 0 for r in later)
    prompt = sum(r["prompt_tokens"] for r in later)
    return dict(summary=True, produce=len(prod), produce_valid=sum(r["code"] is not None for r in prod),
                recall=len(rec), recall_correct=sum(bool(r.get("correct")) for r in rec),
                later_restored_share=round(restored / prompt, 4) if prompt else None)


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip() and '"summary"' not in line]


def compare(a_path: str, b_path: str) -> dict:
    a = {(r["conv"], r["turn"]): r for r in load(a_path)}
    b = {(r["conv"], r["turn"]): r for r in load(b_path)}
    both = sorted(set(a) & set(b))
    first_diff = {}
    for key in both:
        if a[key]["sha256"] != b[key]["sha256"] and key[0] not in first_diff:
            first_diff[key[0]] = key[1]
    rec = [k for k in both if a[k]["kind"] == "recall"]
    return dict(
        a=summary(list(a.values())), b=summary(list(b.values())), turns=len(both),
        text_equal=sum(a[k]["sha256"] == b[k]["sha256"] for k in both),
        code_equal=sum(a[k]["code"] == b[k]["code"] for k in both),
        recall_flips_a_only=sum(bool(a[k].get("correct")) and not b[k].get("correct") for k in rec),
        recall_flips_b_only=sum(bool(b[k].get("correct")) and not a[k].get("correct") for k in rec),
        first_text_difference=first_diff)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    p.add_argument("--conversations", type=int, default=8)
    p.add_argument("--turns", type=int, default=20)
    p.add_argument("--history", type=int, default=20000, help="approximate tokens of the frozen document")
    p.add_argument("--conc", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--base")
    p.add_argument("--model")
    args = p.parse_args(argv)
    if args.compare:
        print(json.dumps(compare(*args.compare), indent=1))
        return 0
    if not args.out:
        p.error("--out or --compare")
    base = args.base or ww_env.base_url()
    key = ww_env.client_key(base)
    model = args.model or ww_env.model_id()
    with ThreadPoolExecutor(args.conc) as pool:
        convs = list(pool.map(lambda c: run_conv(base, key, model, c, args.turns, args.history, args.max_tokens),
                              range(args.conversations)))
    rows = [r for conv in convs for r in conv]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        s = summary(rows)
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
