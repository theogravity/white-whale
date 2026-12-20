#!/usr/bin/env python3
"""Per-layer x push window of a prompt capture (plan router-early-fp8-push, steps NC / NX2; not run yet).
usage: push_window.py <capture.sqlite>   (nsys export --type sqlite of /tmp/ww-rx/nsys/<label>.nsys-rep)
For every `route_topk_kernel` on GPU 0 (t = 0 at its end), in ms: the end of the last fused FFN expand slice
(`expand_prepare_halves`) before it, the last `wo_b` result slice landing (15,728,640-byte copies: 3,072 rows x 2,560
BF16 columns), the x push (one 125,829,120-byte copy, or 31,457,280-byte slices) first start and last end, the peer's
first `recipe_rows` start. Prints medians and p10 / p90 over the layers where every anchor was found.
Sizes assume 12,288-row chunks and WW_WOB_SLICES=4 (production)."""
import bisect
import sqlite3
import statistics
import sys

PUSH = {125829120, 31457280}
WOB = 15728640


def main(path):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    kern = {d: sorted((s, e, names[n]) for s, e, n in db.execute(
        "select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId = ?", (d,))) for d in (0, 1)}
    starts = {d: [k[0] for k in kern[d]] for d in kern}
    copies = sorted((s, e, b) for s, e, b in db.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY"))
    cstart = [c[0] for c in copies]
    rows = {k: [] for k in ("expand_end", "wob_last", "push_first", "push_last", "peer_first_rows")}
    for s, e, n in kern[0]:
        if n != "route_topk_kernel":
            continue
        t0 = e
        ms = lambda t: (t - t0) / 1e6
        lo = bisect.bisect_left(starts[0], t0 - 6e6)
        exp = [k for k in kern[0][lo:bisect.bisect_left(starts[0], t0)] if k[2].startswith("expand_prepare_halves")]
        win = copies[bisect.bisect_left(cstart, t0 - 6e6):bisect.bisect_left(cstart, t0 + 12e6)]
        wob = [c for c in win if c[2] == WOB and c[1] <= t0]
        push = [c for c in win if c[2] in PUSH]
        i = bisect.bisect_left(starts[1], t0)
        peer = next((k for k in kern[1][i:i + 4000] if k[2] == "recipe_rows"), None)
        if not (exp and wob and push and peer):
            continue
        rows["expand_end"].append(ms(exp[-1][1]))
        rows["wob_last"].append(ms(wob[-1][1]))
        rows["push_first"].append(ms(push[0][0]))
        rows["push_last"].append(ms(max(c[1] for c in push)))
        rows["peer_first_rows"].append(ms(peer[0]))
    n = len(rows["expand_end"])
    print(f"{path}: {n} layers matched (t = 0 at route_topk end on GPU 0, ms)")
    for k, v in rows.items():
        if v:
            q = statistics.quantiles(v, n=10) if len(v) > 1 else [v[0]] * 9
            print(f"  {k:16s} median {statistics.median(v):7.3f}  p10 {q[0]:7.3f}  p90 {q[-1]:7.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
