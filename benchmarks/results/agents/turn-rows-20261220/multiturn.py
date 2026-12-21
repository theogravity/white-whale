#!/usr/bin/env python3
"""multiturn.py: the cold multi-turn prompt of the turn-rows cold guards (plan §7).

  multiturn.py build TRANSCRIPT OUT_JSON [HISTORY_TOKENS]
      system message of TRANSCRIPT + ~HISTORY_TOKENS (default 100,000) of frozen agent history (tools/app_history.py,
      exact re-send) + the transcript's task up to its last request: a ~100k+ prompt whose last chunk holds the task's
      tool loop (many short assistant turns). Writes the messages and the request settings.
  multiturn.py send PROMPT_JSON OUT_JSONL [--base URL]
      send it (greedy, 128 tokens) and append prompt / restored tokens, TTFT and the output hash.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "benchmarks" / "harness"))
import ww_env  # noqa: E402
import app_build  # noqa: E402
import app_history  # noqa: E402


def build(tr_path, out, hist=100000):
    tr = json.loads(Path(tr_path).read_text())
    m = tr["messages"]
    starts = [i for i, x in enumerate(m) if x.get("role") == "user" and isinstance(x.get("content"), str)
              and x["content"].startswith("Next task, a new project in /work/projects/")]
    start = starts[-1] if starts else 0
    assert start > 0, "no task start"
    task = m[start:]
    last = max(i for i, x in enumerate(task) if x["role"] == "assistant")
    history = app_build.resent_history(app_history.generate(hist, app_history.DEFAULT_SEED + 7), "exact")
    messages = [m[0]] + history + task[:last]
    doc = dict(source=str(tr_path), history_tokens=hist, assistant_turns=sum(x["role"] == "assistant" for x in messages),
               task_assistant_turns=sum(x["role"] == "assistant" for x in task[:last]), messages=messages)
    Path(out).write_text(json.dumps(doc))
    print(f"{out}: {len(messages)} messages, {doc['assistant_turns']} assistant turns ({doc['task_assistant_turns']} in the task)")


def send(prompt_json, out, base):
    doc = json.loads(Path(prompt_json).read_text())
    key = ww_env.client_key(base)
    extra = app_build.request_extra(SimpleNamespace(thinking="on", effort=None))
    o = app_build.request(base, key, doc["messages"], 128, ww_env.model_id(), extra, lambda: app_build.metrics(base, key))
    r = app_build.row(o)
    rec = dict(prompt=r["prompt_tokens"], restored=r["restored"] or 0, ttft_s=r["ttft_s"],
               output_tokens=r["output_tokens"], sha256=app_build.output_digest([o]))
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "build":
        build(a[0], a[1], int(a[2]) if len(a) > 2 else 100000)
    else:
        base = a[a.index("--base") + 1] if "--base" in a else ww_env.base_url()
        send(a[0], a[1], base)
