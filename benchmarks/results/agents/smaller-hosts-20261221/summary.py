#!/usr/bin/env python3
"""Session smaller-hosts-20261221: one row per run directory: cap, boot, memory peaks and composition, Engram residency
range during the workload, pressure peaks, cold TTFT, first measured decode wave, reuse and image results.
Usage: summary.py DIR... (each DIR holds one run; the run label is the directory name)."""
import csv, json, re, sys
from pathlib import Path
def f(p):
    try:
        return Path(p).read_text()
    except OSError:
        return ""
for d in map(Path, sys.argv[1:]):
    cfg = d.name
    rows = list(csv.DictReader(open(d / "samples.csv")))
    num = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else None
    mx = lambda k: max((v for v in (num(r, k) for r in rows) if v is not None), default=None)
    boot = dict(re.findall(r"(\w+)=([\w.]+)", f(d / "boot.txt")))
    memf = f(d / "mem-final.txt")
    stat = dict(re.findall(r"^(\w+) (\d+)$", memf, re.M))
    g = lambda k: int(stat.get(k, 0)) / 2**30
    res = [float(x) for x in re.findall(r"engram_resident=([\d.]+)%", "".join(f(d / f"mem-{t}.txt") for t in ("warm", "cold", "25k", "400k", "final")))]
    cold = {}
    for l in f(d / "cold.jsonl").splitlines():
        if l.startswith("{"):
            r = json.loads(l); cold[r["seed"]] = r["ttft_s"]
    dec = {}
    for n in ("25k-c1", "25k-c6", "400k-c1"):
        m = re.search(r"waves \[(\d+)", f(d / f"{n.split('-')[0]}.summary").split(f"{cfg}-{n}.jsonl")[-1]) if f"{cfg}-{n}.jsonl" in f(d / f"{n.split('-')[0]}.summary") else None
        dec[n] = int(m.group(1)) if m else None
    reused = sum(json.loads(l).get("kv_reused_decode_rows", 0) for l in f(d / "chat3.jsonl").splitlines() if l.startswith('{"chain"'))
    img = next((json.loads(l) for l in f(d / "image1.json").splitlines() if l.startswith("{")), {})
    ev = dict(re.findall(r"^(\w+) (\d+)$", memf.split("--- memory.events")[-1].split("---")[0], re.M))
    print(json.dumps({"run": cfg, "cap_gib": round(int(re.search(r"memory\.max (\d+)", memf).group(1)) / 2**30, 1),
        "boot_s": round(float(boot.get("boot_s", 0)), 1), "peak_gib": round(mx("peak_gib"), 1),
        "final": {k: round(g(k), 2) for k in ("anon", "file", "shmem", "kernel", "pagetables", "unevictable")},
        "events": {k: int(ev.get(k, 0)) for k in ("max", "oom", "oom_kill")},
        "engram_pct_min_max": [min(res, default=None), max(res, default=None)],
        "peak_cg_io_some10": mx("cg_io_some10"), "peak_cg_mem_some10": mx("cg_mem_some10"), "peak_host_io_some10": mx("host_io_some10"),
        "peak_nr_dirty": mx("nr_dirty"), "ttft_60k": cold.get(5817), "ttft_196k": cold.get(5818), "decode": dec,
        "reused_rows": reused, "image_ok": img.get("ok"), "fatal": boot.get("fatal_lines"), "fails": boot.get("fails")}))
