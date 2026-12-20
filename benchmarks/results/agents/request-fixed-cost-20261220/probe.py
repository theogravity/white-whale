"""Whole-request timing of cold prompts on one held engine, runtime arms (session request-fixed-cost, plan §6).

usage: probe.py --base URL --out FILE ARM:FLAG ...    (FLAG 0/1 = WW_DEFER_CHECKPOINT_DECODER through /admin/flags;
       "-" = leave the boot's value: cold-boot arms, where the same ARM names give the same prompts in every arm)
       probe.py --base URL --out FILE --pair ARM:FLAG ...   two concurrent cold ~60k prompts per arm

Per arm: a ~60k prompt with max_tokens 512 and a ~196k prompt with max_tokens 2048, greedy, streamed. The word lists
are session cmp-1214's (`19000,602041`, `62000,602042`, tools/cold_prefill.py); a first line naming the arm makes
every arm's prompt a new prefix (no restore) while the rest of the prompt and the task stay the same. The stream
carries about one delta per token (checked on production: 139 deltas for 141 tokens), so token k = the k-th
non-empty delta. Records TTFT, time to tokens 2 and 32, total request time, completion tokens, the restored tokens
and the arm's `defer_decoder_*` counter deltas."""
import argparse
import json
import random
import sys
import threading
import time
from urllib.request import Request, urlopen

sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0] + "/../../../../tools")
import six_streams  # noqa: E402
import ww_env  # noqa: E402


def words(count, seed):
    rng = random.Random(seed)
    return [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}"
            for _ in range(count)]


def prompt(tag, count, seed):
    return (f"Request {tag}.\nHere is a list of codes. Repeat every code of the list in order, separated by spaces.\n"
            + " ".join(words(count, seed)))


def request(base, key, text, limit):
    body = {"model": six_streams.MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": limit,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {**ww_env.auth_headers(key), "Content-Type": "application/json"})
    stamps, usage, finish = [], {}, None
    start = time.perf_counter()
    with urlopen(req, timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for c in event.get("choices", []):
                d = c["delta"]
                if (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or ""):
                    stamps.append(time.perf_counter() - start)
                finish = c.get("finish_reason") or finish
    total = time.perf_counter() - start
    at = lambda k: stamps[k - 1] if len(stamps) >= k else None  # noqa: E731
    return dict(ttft_s=at(1), t2_s=at(2), t32_s=at(32), total_s=total, deltas=len(stamps),
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"), finish=finish)


def counters(base, key):
    m = six_streams.query(base, "/metrics", key)
    return {k: v for k, v in m.items() if k.startswith("defer_decoder")}


def set_flag(base, key, value):
    six_streams.query(base, "/admin/flags/reset", key, body={})
    if value:
        six_streams.query(base, "/admin/flags", key, body={"set": {"WW_DEFER_CHECKPOINT_DECODER": "1"}})
    got = six_streams.query(base, "/admin/flags", key)["flags"].get("WW_DEFER_CHECKPOINT_DECODER", "")
    if got != ("1" if value else ""):
        sys.exit(f"flag did not apply: {got!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair", action="store_true")
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    key, _ = six_streams.api_keys(False)
    with open(a.out, "a") as out:
        for spec in a.arms:
            arm, flag = spec.split(":")
            if flag != "-":
                set_flag(a.base, key, flag == "1")
            if a.pair:
                jobs = [(f"{arm}-p{i}", 19000, 602041, 64) for i in range(2)]
            else:
                jobs = [(f"{arm}-60k", 19000, 602041, 512), (f"{arm}-196k", 62000, 602042, 2048)]
            before = counters(a.base, key)
            results = {}
            if a.pair:
                threads = [threading.Thread(target=lambda j=j: results.__setitem__(j[0], request(
                    a.base, key, prompt(j[0], j[1], j[2]), j[3]))) for j in jobs]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            else:
                for tag, n, seed, limit in jobs:
                    results[tag] = request(a.base, key, prompt(tag, n, seed), limit)
                    time.sleep(1)
            time.sleep(1)
            after = counters(a.base, key)
            delta = {k: round(after.get(k, 0) - before.get(k, 0), 3) for k in after}
            for tag, _, seed, limit in jobs:
                row = dict(arm=arm, flag=flag, tag=tag, seed=seed, max_tokens=limit, pair=a.pair,
                           **results[tag], counters=delta)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
