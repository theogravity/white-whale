#!/usr/bin/env python3
"""Tables for session llm-inference-bench-20261221 from the tool's JSON and White Whale's /metrics poll.

Usage: python3 analyze.py [ww|vllm ...]   (default: every engine directory with a decode.json)
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def ctx_label(c):
    return "0" if c == 0 else f"{c // 1024}k"


def cell_windows(d):
    """(conc, ctx) -> (start_epoch, end_epoch) from the event log 'ready' line + measurement_wall_seconds."""
    day = d["metadata"]["timestamp"][:10]
    ready = {}
    for e in d.get("event_log", []):
        m = re.match(r"(\d\d:\d\d:\d\d) ready C=(\d+) ctx=(\S+)", e)
        if m:
            t = dt.datetime.fromisoformat(f"{day}T{m.group(1)}").timestamp()
            ready[(int(m.group(2)), m.group(3))] = t
    out = {}
    for r in d["results"]:
        key = (r["concurrency"], ctx_label(r["context_tokens"]) if r["context_tokens"] else "0")
        t0 = ready.get(key)
        if t0 is not None:
            out[(r["concurrency"], r["context_tokens"])] = (t0, t0 + r["measurement_wall_seconds"])
    return out


def interp(poll, t, key):
    prev = None
    for row in poll:
        if row["t"] >= t:
            if prev is None:
                return row[key]
            f = (t - prev["t"]) / (row["t"] - prev["t"])
            return prev[key] + f * (row[key] - prev[key])
        prev = row
    return prev[key] if prev else None


def spec_tot(row):
    s = row.get("spec") or {}
    out = {}
    for kind in ("learned", "lookup"):
        k = s.get(kind) or {}
        out[kind] = (k.get("proposed", 0), k.get("accepted", 0), k.get("rounds", 0))
    return out


def ww_server(engine_dir, d):
    p = engine_dir / "metrics-poll.jsonl"
    if not p.exists():
        return {}
    poll = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    for row in poll:
        st = spec_tot(row)
        row["l_prop"], row["l_acc"], row["l_rounds"] = st["learned"]
        row["k_prop"], row["k_acc"], row["k_rounds"] = st["lookup"]
    res = {}
    for key, (t0, t1) in cell_windows(d).items():
        g = interp(poll, t1, "generated_tokens") - interp(poll, t0, "generated_tokens")
        r = interp(poll, t1, "reasoning_tokens") - interp(poll, t0, "reasoning_tokens")
        dd = {k: interp(poll, t1, k) - interp(poll, t0, k)
              for k in ("l_prop", "l_acc", "l_rounds", "k_prop", "k_acc", "k_rounds", "draft_proposed", "draft_accepted")}
        res[key] = dict(gen_tps=g / (t1 - t0), reasoning_share=(r / g if g else None), **dd)
    return res


def prom(path):
    vals = {}
    if not path.exists():
        return vals
    for line in path.read_text().splitlines():
        if line.startswith("#") or "spec_decode" not in line and "generation_tokens_total" not in line:
            continue
        m = re.match(r"([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels = m.group(1), m.group(2) or ""
        pos = re.search(r'position="(\d+)"', labels)
        k = name + (f"[pos{pos.group(1)}]" if pos else "")
        vals[k] = vals.get(k, 0.0) + float(m.group(3))
    return vals


def report(engine):
    ed = HERE / engine
    d = load(ed / "decode.json")
    if not d:
        print(f"## {engine}: no decode.json")
        return
    print(f"## {engine}  (tool {d['metadata']['version']}, engine detected: {d['metadata']['engine']}, "
          f"temperature {d['metadata']['temperature']}, max_tokens {d['metadata']['max_tokens']}, ignore_eos sent {d['metadata']['ignore_eos']})")
    print("\n### Prefill (standalone cold profile)\n")
    print("| Context | Prompt tokens | TTFT s | Client tok/s | N | Method |")
    print("|---|---:|---:|---:|---:|---|")
    for k, v in sorted(d["prefill"].items(), key=lambda kv: int(kv[0])):
        print(f"| {ctx_label(int(k))} | {v['prompt_tokens']:,} | {v['ttft_seconds']:.2f} | {v['tok_per_sec']:,.0f} | {v['samples']} | {v['method']} |")
    srv = ww_server(ed, d) if engine == "ww" else {}
    print("\n### Sustained decode\n")
    hdr = "| Context | C | Aggregate tok/s (tool) | C x e2e per-user tok/s | Per-user tok/s p50 | TTFT p50 s | TTST p50 ms | ITL p50 ms | Output tokens avg | Requests done | Source |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    vsrv = engine != "ww"
    if vsrv:
        hdr += " Server gen tok/s (tool, Prometheus) | Accept len (tool) |"
        sep += "---:|---:|"
    if srv:
        hdr += " Server gen tok/s | Reasoning share | Learned acc / prop per round | Lookup acc / prop (rounds) |"
        sep += "---:|---:|---:|---:|"
    print(hdr)
    print(sep)
    for r in sorted(d["results"], key=lambda r: (r["context_tokens"], r["concurrency"])):
        c, ctx = r["concurrency"], r["context_tokens"]
        line = (f"| {ctx_label(ctx)} | {c} | {r['aggregate_tps']:.1f} | {c * r['e2e_output_tps_per_user_avg']:.1f} | "
                f"{r['output_tps_per_user_p50']:.1f} | {r['ttft_p50']:.3f} | {1000 * r['time_to_second_token_p50']:.1f} | "
                f"{1000 * r['inter_token_latency_p50']:.2f} | {r['output_seq_len_avg']:.0f} | {r['completed_request_count']} | {r['aggregate_source']} |")
        if vsrv:
            line += f" {r['server_gen_throughput']:.1f} | {r['server_spec_accept_length']:.2f} |"
        s = srv.get((c, ctx))
        if srv:
            if s:
                lr = s["l_rounds"] or 1
                line += (f" {s['gen_tps']:.1f} | {100 * (s['reasoning_share'] or 0):.0f} % | "
                         f"{s['l_acc'] / lr:.2f} / {s['l_prop'] / lr:.2f} | {s['k_acc']:.0f} / {s['k_prop']:.0f} ({s['k_rounds']:.0f}) |")
            else:
                line += " | | | |"
        print(line)
    if engine == "ww":
        b, a = load(ed / "metrics-before.json"), load(ed / "metrics-after-decode.json")
        if b and a:
            print("\n### White Whale /metrics, decode run (after - before)\n")
            for k in ("generated_tokens", "reasoning_tokens", "draft_proposed", "draft_accepted", "requests_completed", "prefix_reused_tokens"):
                print(f"- {k}: {a[k] - b[k]:,}")
            for kind in ("learned", "lookup"):
                x = {f: a["spec"][kind][f] - b["spec"][kind][f] for f in ("proposed", "accepted", "rounds")}
                print(f"- spec.{kind}: {x}, accepted per round {x['accepted'] / max(1, x['rounds']):.2f}, "
                      f"acceptance {x['accepted'] / max(1, x['proposed']):.1%}")
            g = a["generated_tokens"] - b["generated_tokens"]
            acc = a["draft_accepted"] - b["draft_accepted"]
            print(f"- share of generated tokens that were accepted drafts: {acc / max(1, g):.1%}")
    else:
        b, a = prom(ed / "metrics-before.prom"), prom(ed / "metrics-after-decode.prom")
        if b and a:
            print("\n### vLLM /metrics spec-decode counters, decode run (after - before)\n")
            delta = {k: a[k] - b.get(k, 0) for k in sorted(a)}
            for k, v in delta.items():
                print(f"- {k}: {v:,.0f}")
            drafts = next((v for k, v in delta.items() if k.endswith("spec_decode_num_drafts_total")), 0)
            acc = next((v for k, v in delta.items() if k.endswith("spec_decode_num_accepted_tokens_total")), 0)
            prop = next((v for k, v in delta.items() if k.endswith("spec_decode_num_draft_tokens_total")), 0)
            gen = next((v for k, v in delta.items() if k.endswith("generation_tokens_total")), 0)
            if drafts:
                print(f"- accepted per draft round {acc / drafts:.2f} of {prop / drafts:.2f} proposed; acceptance {acc / max(1, prop):.1%}; "
                      f"accepted share of generated tokens {acc / max(1, gen):.1%}")
    g = load(ed / "gsm8k.json")
    if g:
        print("\n### GSM8K\n")
        def walk(o, p=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, (dict, list)):
                        if k not in ("items", "results", "runs", "request_samples", "event_log", "hardware_run_summary"):
                            walk(v, p + "." + k)
                    elif re.search(r"accura|correct|wilson|ci_|total|count|n_items|completion_tokens|temperature|max_tokens", k):
                        print(f"- {p}.{k}: {v}")
        walk({k: v for k, v in g.items() if k in ("metadata", "summary", "completion_stats", "profile_summary", "dataset_summary")})
    print()


if __name__ == "__main__":
    for e in sys.argv[1:] or [p.name for p in sorted(HERE.iterdir()) if (p / "decode.json").exists()]:
        report(e)
