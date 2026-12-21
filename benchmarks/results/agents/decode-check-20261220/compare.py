#!/usr/bin/env python3
"""Session decode-check (2026-12-20) tables: this session's N1 / N2 (white-whale:522d84e) against session
decode-matrix's White Whale N1 / N2 (413f851, 2026-12-16), same fixture, contexts ~25k and ~400k, C1-C6.
Prints markdown: aggregate and per-client tok/s with Δ % against the matrix mean and the matrix's run-to-run spread;
hash identity (per row: start function, prompt, reasoning and content sha256) N1 vs N2 and against the matrix;
free-VRAM floor per GPU per context and client count (250 ms sampler, windows from <run>.meta); expert-cache misses
per context (/metrics deltas); attribution boot O1 (flags off) when present. usage: compare.py [RUNS_DIR] [MATRIX_RUNS_DIR]"""
import datetime
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "harness" / "analysis"))
from decode_matrix import cell, load  # noqa: E402

runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs"
mat_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "session-decode-matrix-20261216" / "runs"
RUNS, CTX, CL = ["N1", "N2"], ["25k", "400k"], [1, 2, 3, 4, 5, 6]
LAB = {"25k": "~25k (25,629)", "400k": "~400k (399,929)"}


def cells(d):
    return {(r, x, c): cell(load(d / f"{r}-{x}-c{c}.jsonl")) for r in RUNS for x in CTX for c in CL}


new, old = cells(runs_dir), cells(mat_dir)


def m(data, x, c, f):
    v = [data[(r, x, c)][f] for r in RUNS if data[(r, x, c)]]
    return mean(v) if len(v) == len(RUNS) else None


def f1(v):
    return "n/a" if v is None else f"{v:,.1f}"


def table(field, title):
    print(f"\n### {title}\n")
    print("| Context | C | 12-16 N1 / N2 (413f851) | 12-16 mean | 12-16 spread | 12-20 N1 / N2 (522d84e) | 12-20 mean | 12-20 spread | Δ % vs 12-16 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    worst = []
    for x in CTX:
        for c in CL:
            o, n = m(old, x, c, field), m(new, x, c, field)
            sp = lambda d, mm: None if mm is None else 100 * abs(d[("N1", x, c)][field] - d[("N2", x, c)][field]) / mm
            so, sn = sp(old, o), sp(new, n)
            dl = None if o is None or n is None else 100 * (n - o) / o
            worst.append((dl, x, c))
            rv = lambda d: " / ".join(f1(d[(r, x, c)][field]) if d[(r, x, c)] else "n/a" for r in RUNS)
            print(f"| {LAB[x]} | {c} | {rv(old)} | **{f1(o)}** | {f1(so)} % | {rv(new)} | **{f1(n)}** | {f1(sn)} % | "
                  f"{'n/a' if dl is None else f'{dl:+.1f} %'} |")
    v = [w for w in worst if w[0] is not None]
    if v:
        print(f"\nΔ range {min(v)[0]:+.1f} % ({min(v)[1]} C{min(v)[2]}) to {max(v)[0]:+.1f} % ({max(v)[1]} C{max(v)[2]}); "
              f"mean {mean(w[0] for w in v):+.2f} %")


def rowkeys(d, r, x, c):
    out = []
    for i, w in enumerate(load(d / f"{r}-{x}-c{c}.jsonl")):
        for row in w.get("rows", []):
            out.append((i, row.get("client"), row.get("start_function"), row.get("prompt_sha256"),
                        row.get("reasoning_sha256"), row.get("content_sha256"), row["usage"]["completion_tokens"]))
    return sorted(out, key=lambda t: (t[0], t[1] if t[1] is not None else -1))


def hashes():
    print("\n### Hash identity (every row of every wave, warm-up included)\n")
    print("| Context | C | rows | 12-20 N1 = N2 | 12-20 = 12-16 N1 | 12-16 N1 = N2 |")
    print("|---|---:|---:|---|---|---|")
    for x in CTX:
        for c in CL:
            a, b = rowkeys(runs_dir, "N1", x, c), rowkeys(runs_dir, "N2", x, c)
            o1, o2 = rowkeys(mat_dir, "N1", x, c), rowkeys(mat_dir, "N2", x, c)
            eq = lambda p, q: "n/a" if not p or not q else ("yes" if p == q else
                 f"no ({sum(1 for s, t in zip(p, q) if s != t)} of {len(p)} differ)")
            print(f"| {LAB[x]} | {c} | {len(a)} | {eq(a, b)} | {eq(a, o1)} | {eq(o1, o2)} |")


def vram():
    print("\n### Free-VRAM floor per GPU (MiB, 250 ms samples; lowest / second-lowest in the client count's file window)\n")
    print("| Run | Context | C | GPU 1 min / 2nd | GPU 2 min / 2nd | samples |")
    print("|---|---|---:|---:|---:|---:|")
    floors = {}
    for r in RUNS + ["O1"]:
        meta, csv = runs_dir / f"{r}.meta", runs_dir / f"{r}.vram250.csv"
        if not meta.exists() or not csv.exists():
            continue
        s = []
        for line in csv.read_text().splitlines():
            f = [t.strip() for t in line.split(",")]
            if len(f) >= 3 and f[2].isdigit():
                t = datetime.datetime.strptime(f[0][:23], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                s.append((t, f[1], int(f[2])))
        gpus = sorted({g for _, g, _ in s})
        for line in meta.read_text().splitlines():
            p = line.split()
            if p[:1] != ["window"] or len(p) < 4:
                continue
            name, t0, t1 = p[1], float(p[2]), float(p[3])
            ctx, cc = name.split("-")[1], name.split("-")[2]
            cols, n = [], 0
            for g in gpus:
                v = sorted(x for t, gg, x in s if gg == g and t0 <= t <= t1)
                n = len(v)
                cols.append(f"{v[0]:,} / {v[1]:,}" if len(v) > 1 else "n/a")
                if v and cc != "prime":
                    floors.setdefault((r[0], ctx, g), []).append(v[0])
            print(f"| {r} | {ctx} | {cc} | {' | '.join(cols)} | {n} |")
    if floors:
        print("\nDecode-phase floor (lowest over C1-C6 and both runs): " +
              "; ".join(f"{'N1/N2' if k[0] == 'N' else 'O1'} {k[1]} GPU {k[2]} {min(v):,} MiB" for k, v in sorted(floors.items())))


def misses():
    print("\n### Expert cache (/metrics deltas per context: prime + warm-up + two measured waves per C)\n")
    print("| Run | Context | misses | hits | evictions | miss rate |")
    print("|---|---|---:|---:|---:|---:|")
    for d, tag in ((runs_dir, "12-20"), (mat_dir, "12-16")):
        for r in RUNS + (["O1"] if tag == "12-20" else []):
            prev = None
            order = ["boot"] + (["ctx-4k", "ctx-25k", "ctx-32k", "ctx-128k", "ctx-400k"] if tag == "12-16" else ["ctx-25k", "ctx-400k"])
            for ph in order:
                p = d / f"{r}.metrics-{ph}.json"
                if not p.exists():
                    continue
                e = json.loads(p.read_text()).get("expert_cache", {})
                if prev is not None and ph.replace("ctx-", "") in CTX:
                    dm, dh, de = (e.get(k, 0) - prev.get(k, 0) for k in ("misses", "hits", "evictions"))
                    print(f"| {tag} {r} | {ph[4:]} | {dm:,} | {dh:,} | {de:,} | {100 * dm / max(1, dm + dh):.3f} % |")
                prev = e


print("## Session decode-check tables\n")
table("agg", "Aggregate decode tok/s")
table("client", "Per-client decode tok/s (mean over clients and measured waves)")
table("client_min", "Slowest client per wave (mean of the two measured waves)")
hashes()
vram()
misses()


def vram2s():
    print("\n### decode.sh's own 2 s free-VRAM sampler (whole context call, prime included; the only VRAM record of 12-16)\n")
    print("| Session | Run | Context | GPU 1 min | GPU 2 min | samples |")
    print("|---|---|---|---:|---:|---:|")
    for d, tag in ((mat_dir, "12-16"), (runs_dir, "12-20")):
        for r in RUNS + (["O1"] if tag == "12-20" else []):
            for x in CTX:
                p = d / f"{r}-{x}.vram"
                if not p.exists():
                    continue
                g = {}
                n = 0
                for line in p.read_text().splitlines():
                    t = line.split()
                    for i in range(0, len(t) - 1, 2):
                        g.setdefault(t[i].rstrip(","), []).append(int(t[i + 1]))
                    n += 1
                print(f"| {tag} | {r} | {x} | {min(g.get('1', [0])):,} | {min(g.get('2', [0])):,} | {n} |")


vram2s()


def attribution():
    o = {(x, c): cell(load(runs_dir / f"O1-{x}-c{c}.jsonl")) for x in CTX for c in CL}
    if not any(o.values()):
        return
    print("\n### Attribution boot O1 (522d84e, the six prompt-path flags and F5 off), aggregate and per-client tok/s\n")
    print("| Context | C | 12-16 mean | O1 flags off | N mean flags on | O1 vs 12-16 | N vs O1 | O1 per client | N per client | O1 = N hashes |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for x in CTX:
        for c in CL:
            oc = o[(x, c)]
            if not oc:
                continue
            a, n = m(old, x, c, "agg"), m(new, x, c, "agg")
            same = rowkeys(runs_dir, "O1", x, c) == rowkeys(runs_dir, "N1", x, c)
            print(f"| {LAB[x]} | {c} | {f1(a)} | {f1(oc['agg'])} | {f1(n)} | {100 * (oc['agg'] - a) / a:+.1f} % | "
                  f"{100 * (n - oc['agg']) / oc['agg']:+.1f} % | {f1(oc['client'])} | {f1(m(new, x, c, 'client'))} | {'yes' if same else 'NO'} |")


attribution()
