#!/usr/bin/env python3
"""resend.py: the exactness check of session turn-rows (plan §3, step K).

  resend.py pick SRC_JSONL OUT_JSON [N] [--log ENGINE_LOG]
      From a greedy run on the X arm (WW_PREFIX_TURN_MIN_GAP=256, WW_PREFIX_TURN_END_GAP=1024): per task, the first
      request restored at a turn clip (the engine's `prefix grid restore=turn` line for its prompt, with --log; else
      the previous request's last_prefix) that lies less than 1,024 rows above the previous request's restore point:
      two clips of one prompt closer than 1,024 rows, which the default gap cannot select. At most N picks (default
      2), one per task.
  resend.py send PICKS_JSON TRANSCRIPTS_DIR OUT_JSONL [--base URL] [--index I]
      Re-send each pick verbatim (the transcript's messages up to that request) as a cold request on a fresh tier of
      the same schedule; record restored tokens, output sha256 and compare with the warm run's request sha256.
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
import prefix_grid  # noqa: E402


def f64(x):
    return x // 64 * 64


def turn_restores(log):
    """{(prompt, restored)} of the `prefix grid restore=turn` lines of an engine log (.gz accepted)."""
    import gzip
    import re
    opener = gzip.open if str(log).endswith(".gz") else open
    out = set()
    with opener(log, "rt", errors="replace") as f:
        for line in f:
            m = re.search(r"prefix grid restore=turn tokens=(\d+) prompt=(\d+)", line)
            if m:
                out.add((int(m[2]), int(m[1])))
    return out


def pick(src, out, n=2, log=None):
    turns = turn_restores(log) if log else None
    picks = []
    for line in open(src):
        t = json.loads(line)
        if not (isinstance(t, dict) and "rows" in t):
            continue
        prev = None
        for i, r in enumerate(t["rows"]):
            R = r.get("restored") or 0
            if prev is not None:
                plp, pR = f64(prev["prompt_tokens"] - 1), prev.get("restored") or 0
                at_clip = (r["prompt_tokens"], R) in turns if turns is not None else R == plp
                if at_clip and 0 < R - pR < 1024:
                    picks.append(dict(task=t["task"], project=t["project"], index=i, turn=r["turn"],
                                      request=r["request"], prompt=r["prompt_tokens"], restored=R, prev_restored=pR,
                                      sha256=r["sha256"], settings=t.get("settings") or {}))
                    break
            prev = r
        if len(picks) >= n:
            break
    Path(out).write_text(json.dumps(picks, indent=1))
    print(f"{len(picks)} picks: " + ", ".join(f"{p['task']}#{p['index']} restored {p['restored']}" for p in picks))
    return 0 if picks else 1


def send(picks_json, tr_dir, out, base, index=None):
    picks = json.loads(Path(picks_json).read_text())
    if index is not None:
        picks = picks[index:index + 1]
    key = ww_env.client_key(base)
    ok = True
    with open(out, "a") as f:
        for p in picks:
            tr = json.loads((Path(tr_dir) / f"{p['project']}.json").read_text())
            messages = prefix_grid.request_messages(tr["messages"], p["index"], p["project"])
            st = p["settings"]
            extra = app_build.request_extra(SimpleNamespace(thinking=st.get("thinking") or "on", effort=st.get("effort"),
                                                            think_style=st.get("think_style") or "none",
                                                            chat_template_kwargs=st.get("chat_template_kwargs")))
            o = app_build.request(base, key, messages, st.get("max_tokens", 8192), ww_env.model_id(), extra,
                                  lambda: app_build.metrics(base, key))
            r = app_build.row(o)
            rec = dict(pick=p, restored=r["restored"] or 0, prompt=r["prompt_tokens"],
                       sha256=app_build.output_digest([o]), ttft_s=r["ttft_s"], output_tokens=r["output_tokens"])
            rec["same"] = rec["sha256"] == p["sha256"] and rec["prompt"] == p["prompt"]
            ok &= rec["same"]
            f.write(json.dumps(rec) + "\n")
            print(f"{p['task']}#{p['index']}: prompt {rec['prompt']} (warm {p['prompt']}), restored {rec['restored']}, "
                  f"sha {'=' if rec['sha256'] == p['sha256'] else '!='} warm")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "pick":
        log = None
        if "--log" in a:
            log = a[a.index("--log") + 1]
            a = a[:a.index("--log")]
        sys.exit(pick(a[0], a[1], int(a[2]) if len(a) > 2 else 2, log))
    base = ww_env.base_url()
    index = None
    if "--index" in a:
        index = int(a[a.index("--index") + 1])
        a = a[:a.index("--index")]
    if "--base" in a:
        base = a[a.index("--base") + 1]
        a = a[:a.index("--base")]
    sys.exit(send(a[0], a[1], a[2], base, index))
