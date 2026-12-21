#!/usr/bin/env python3
"""Per-phase free-VRAM floor of one warm_bracket boot (session prompt-small-levers, decode-floor bracket).
usage: vram_phases.py <out dir> LABEL   reads <out>/LABEL.vram (nvidia-smi -lms 250) and <out>/LABEL/runner.log
Per phase (prime steps and arm phases; window = the runner line's time minus the phase's seconds): per GPU the
lowest and second-lowest 250 ms sample, the sample count, and the phase's decode rate from the runner line."""
import datetime
import os
import re
import sys

out, label = sys.argv[1], sys.argv[2]
samples = []
for line in open(os.path.join(out, f"{label}.vram")):
    f = [x.strip() for x in line.split(",")]
    if len(f) == 3 and f[2].isdigit():
        samples.append((datetime.datetime.strptime(f[0][:23], "%Y/%m/%d %H:%M:%S.%f"), f[1], int(f[2])))
for line in open(os.path.join(out, label, "runner.log")):
    m = re.match(r"(\S+)\s+(?:prime (\S+)|(\S+)):\s+([\d.]+) s,(.*)", line)
    if not m:
        continue
    end = datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=None)
    phase = m.group(2) or m.group(3)
    t0 = end - datetime.timedelta(seconds=float(m.group(4)))
    cells = []
    for g in sorted({s[1] for s in samples}):
        v = sorted(x for t, i, x in samples if i == g and t0 <= t <= end)
        cells.append(f"gpu{g} min {v[0]} 2nd {v[1]} n {len(v)}" if len(v) > 1 else f"gpu{g} n {len(v)}")
    rate = re.search(r"(step_ms=[\d.]+|tok_s=[\d.]+)", m.group(5))
    hashes = re.search(r"hashes (\S+)", m.group(5))
    print(f"{label} {phase}: {'; '.join(cells)}; {rate.group(1) if rate else ''} hashes {hashes.group(1) if hashes else '?'}")
