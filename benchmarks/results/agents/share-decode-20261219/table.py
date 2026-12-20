#!/usr/bin/env python3
"""Per-arm table of the share-decode session (benchmarks/reports/collect-wait-20261219.md §5).
usage: table.py <run dir> LABEL...   (each LABEL = one warm_bracket.sh run in <run dir>/<LABEL>/, single arm C)
Decode phases c6 / c1 / plan1 (warm_bracket.py arms.jsonl), per-phase /metrics deltas (expert cache, decode fills,
expert jobs and chain ms per device, hop wait, scratch recoveries), VRAM floor, hashes against the first label, the
cold 505k TTFT when held."""
import json
import os
import sys

KEYS = ("expert_cache.misses", "expert_cache.hits", "decode_arena.decode_expert_fills", "upload_stream_uploads",
        "decode_moe.expert_jobs_dev0", "decode_moe.expert_jobs_dev1", "decode_moe.expert_ms_dev0",
        "decode_moe.expert_ms_dev1", "decode_moe.hop_wait_ms", "scratch_recoveries", "errors.oom_retries")


def flat(x, p=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(flat(v, f"{p}{k}."))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[p[:-1]] = x
    return out


def load(run, label):
    d = os.path.join(run, label)
    arm = json.loads(open(os.path.join(d, "arms.jsonl")).readline())
    sub = os.path.join(d, arm["name"])
    snaps = {n: flat(json.load(open(os.path.join(sub, f"metrics-{n}.json")))) for n in ("before", "c6", "c1", "plan1")}
    deltas = {}
    prev = "before"
    for ph in ("c6", "c1", "plan1"):
        deltas[ph] = {k: round(snaps[ph].get(k, 0) - snaps[prev].get(k, 0), 1) for k in KEYS}
        prev = ph
    cold = None
    p = os.path.join(d, "cold-505k.jsonl")
    if os.path.exists(p):
        rows = [json.loads(line) for line in open(p) if line.startswith("{")]
        cold = rows[0] if rows else None
    return arm, deltas, cold


def main(run, labels):
    data = {lab: load(run, lab) for lab in labels}
    print("| Arm | C6 agg tok/s | C6 per client | C6 step / fwd ms | C1 tok/s | C1 ms/step | plan1 tok/s | VRAM floor c6 / c1 / plan1 (MiB, GPU 1, 2) | 505k TTFT s |")
    print("|---|---:|---:|---|---:|---:|---:|---|---:|")
    for lab, (arm, _, cold) in data.items():
        ph = arm["phases"]
        c6, c1, pl = ph["c6"], ph["c1"], ph["plan1"]
        agg = c6.get("median_up_tok_s")
        st = c6.get("step_timing") or {}
        vr = " / ".join(f"{p['vram_min'].get('1')}, {p['vram_min'].get('2')}" for p in (c6, c1, pl))
        print(f"| {lab} | {agg} | {round(agg / 6, 1) if agg else '-'} | {c6.get('step_ms')} / {st.get('forward_ms')} | "
              f"{c1.get('median_up_tok_s')} | {c1.get('step_ms')} | {pl.get('tok_s')} | {vr} | "
              f"{round(cold['ttft_s'], 2) if cold else '-'} |")
    print("\nPer-phase /metrics deltas:")
    for ph in ("c6", "c1", "plan1"):
        print(f"\n{ph}: | Arm | " + " | ".join(k.split('.')[-1] for k in KEYS) + " |")
        for lab, (_, deltas, _) in data.items():
            print(f"  | {lab} | " + " | ".join(str(deltas[ph][k]) for k in KEYS) + " |")
    first = labels[0]
    print(f"\nHashes against {first} (c6 rows, c1 rows, plan1 task) and against the frozen / prime references:")
    for lab, (arm, _, _) in data.items():
        ph = arm["phases"]
        same = {p: ph[p]["hashes"]["rows"] == data[first][0]["phases"][p]["hashes"]["rows"] for p in ("c6", "c1", "plan1")}
        refs = {p: f"{ph[p]['hashes']['good']}/{ph[p]['hashes']['total']}" for p in ("c6", "c1", "plan1")}
        print(f"  {lab}: equal to {first} {same}; vs reference {refs}; xid {arm.get('xid_before')} -> {arm.get('xid_after')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
