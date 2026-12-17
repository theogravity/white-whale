"""Minimum memory.free (MiB) per GPU index in an nvidia-smi -lms csv (timestamp, index, memory.free)."""
import sys

low = {}
for line in open(sys.argv[1]):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 3 and parts[2].isdigit():
        low[parts[1]] = min(low.get(parts[1], 10**9), int(parts[2]))
print(" / ".join(f"{k}:{v}" for k, v in sorted(low.items())))
