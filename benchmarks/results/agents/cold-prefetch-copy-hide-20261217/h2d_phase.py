#!/usr/bin/env python3
"""Cold-upload view of an nsys prompt capture (session cold-prefetch-copy-hide, 2026-12-17).

usage: h2d_phase.py <capture.sqlite> <server.log> [--slot-mb 13.3]

Per full chunk inside the capture (windows from the `prefill-timing` lines, as nsys_prefill.py) and per device:
  - cold-expert uploads (pinned host -> device copies of one full slot): count, MB, link ms, and how the link time
    splits by what that device's kernels were doing at the time (expert kernels / other kernels / no kernel), plus
    the part with no kernel on either GPU (exposed);
  - inbound P2P (other GPU -> this one): link ms, the part overlapping this device's cold uploads (contention), and
    the exposed part.
Prints per-chunk rows and the mean.
"""
import os, sqlite3, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../harness/analysis"))
from nsys_prefill import Index, clip, fam, inter, log_chunks, minus, total, union  # noqa: E402


def main():
    a = sys.argv[1:]
    db = sqlite3.connect(a[0])
    slot_mb = float(a[a.index("--slot-mb") + 1]) if "--slot-mb" in a else 13.3
    sess = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    strings = dict(db.execute("select id, value from StringIds"))
    kernels = [(s, e, d, strings.get(n, str(n))) for s, e, d, n in
               db.execute("select start, end, deviceId, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL")]
    devs = sorted({k[2] for k in kernels})
    kidx = Index(kernels)
    rows = db.execute("select start, end, bytes, srcDeviceId, dstDeviceId, deviceId, srcKind, dstKind, copyKind "
                      "from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    cidx = Index(rows)
    cap0 = min(k[0] for k in kernels); cap1 = max(k[1] for k in kernels)
    chunks = [c for c in log_chunks(a[1], sess) if c["start"] >= cap0 and c["end"] <= cap1 and c["rows"] >= 8192]
    out = []
    for c in chunks:
        A, B = c["start"], c["end"]
        ks = kidx.window(A, B)
        busy = {d: union(clip([(k[0], k[1]) for k in ks if k[2] == d], A, B)) for d in devs}
        expert = {d: union(clip([(k[0], k[1]) for k in ks if k[2] == d and fam(k[3]) == "expert_ep"], A, B)) for d in devs}
        either = union([x for d in devs for x in busy[d]])
        row = dict(pos=c["pos"], wall=(B - A) / 1e6)
        for d in devs:
            cs = cidx.window(A, B)
            cold = [(max(s, A), min(e, B)) for s, e, by, sd, dd, dev, sk, dk, ck in cs
                    if sk in (0, 1) and dk == 2 and dev == d and abs(by / 1e6 - slot_mb) < 0.2]
            ncold = len(cold)
            cu = union(cold)
            inb = union([(max(s, A), min(e, B)) for s, e, by, sd, dd, dev, sk, dk, ck in cs
                         if ck == 10 and sk == 2 and dk == 2 and dd == d and sd != d])
            row[f"d{d}"] = dict(
                cold_n=ncold, cold_ms=total(cu) / 1e6,
                cold_in_expert=total(inter(cu, expert[d])) / 1e6,
                cold_in_other=total(minus(inter(cu, busy[d]), expert[d])) / 1e6,
                cold_dev_idle=total(minus(cu, busy[d])) / 1e6,
                cold_exposed=total(minus(cu, either)) / 1e6,
                p2p_in_ms=total(inb) / 1e6,
                p2p_in_with_cold=total(inter(inb, cu)) / 1e6,
                p2p_in_exposed=total(minus(inb, either)) / 1e6)
        out.append(row)
    keys = ["cold_n", "cold_ms", "cold_in_expert", "cold_in_other", "cold_dev_idle", "cold_exposed",
            "p2p_in_ms", "p2p_in_with_cold", "p2p_in_exposed"]
    print("pos wall | " + " | ".join(f"d{d}: " + " ".join(keys) for d in devs))
    for r in out:
        print(f"{r['pos']} {r['wall']:.1f} | " + " | ".join(
            " ".join(f"{r[f'd{d}'][k]:.1f}" for k in keys) for d in devs))
    if out:
        n = len(out)
        print(f"mean ({n} chunks) wall {sum(r['wall'] for r in out) / n:.1f}")
        for d in devs:
            print(f"  d{d}: " + ", ".join(f"{k} {sum(r[f'd{d}'][k] for r in out) / n:.1f}" for k in keys))


if __name__ == "__main__":
    main()
