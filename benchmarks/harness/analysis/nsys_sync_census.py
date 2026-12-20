#!/usr/bin/env python3
"""usage: nsys_sync_census.py <capture.sqlite> <server.log[.gz]> [--json out.json] [--layers 0-19] [--all-calls]

Synchronising CUDA API calls of the prompt path, per full prompt chunk (rows = 12,288), with the GPU idle each one
leaves behind. Written for docs/notes/prompt-sync-diet-2026-12-17.md (light capture: `-t cuda,nvtx`, `WW_NVTX=1`,
`WW_PREFILL_TIMING=1`; chunk windows from the server log as in nsys_prefill.py). Read-only.

CALLS   cudaFree, cudaMalloc, cudaDeviceSynchronize, cudaStreamSynchronize, cudaEventSynchronize, cudaMemcpy (the
        synchronous one), cudaMemcpyPeer, cudaMemset, cudaHostRegister/Unregister, cudaMallocHost/cudaFreeHost/
        cudaHostAlloc, cudaFuncSetAttribute, cuModuleLoad*/cuLibraryLoad*, cudaMemGetInfo (not a sync; listed because
        it counts allocator decisions). Rows are deduplicated by correlation id (nsys lists a call and its versioned
        entry). Threads: the engine thread (most API calls) and every other thread (the per-layer MoE peer workers).
LAYER   index of the call inside its chunk: the number of `attention` NVTX ranges of the engine thread that started in
        the chunk before the call, minus one (-1 = before layer 0's attention: embedding and chunk set-up).
SITE    a label from the call's NVTX context and the kernels launched just before and after it on the same thread;
        SITES below maps the labels to callers in the source (checked against the code, not inferred from a backtrace:
        light captures carry none).
IDLE    a partition of each device's idle time (no kernel, copy or memset on d) inside the chunks: every idle
        instant is charged once, to the engine-thread call in progress at that instant, or, when the engine thread
        is between calls, to the synchronising call that returned last if it returned less than 1 ms before (the
        launch latency after the wait), else to "host code". `both` = instants where neither device is busy, charged
        the same way. Idle that falls inside a peer worker's wait is charged to the engine thread's activity at
        that instant (the engine thread issues most of both devices' work).
GAPS    per layer: time in the chunk with neither GPU running a kernel or a copy, and the host activity in it (the
        engine thread's API calls by name, the rest as host code).
"""
import bisect, collections, json, re, sqlite3, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nsys_prefill import log_chunks, union, minus, clip  # noqa: E402

SYNC = {"cudaFree", "cudaMalloc", "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy",
        "cudaMemcpyPeer", "cudaMemset", "cudaHostRegister", "cudaHostUnregister", "cudaMallocHost", "cudaFreeHost",
        "cudaHostAlloc", "cudaFuncSetAttribute", "cudaMemGetInfo", "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol"}
SYNC_PREFIX = ("cuModuleLoad", "cuLibraryLoad")
CAP = 5_000_000

# (api, regex over "nvtx|prev->next|layer") -> site label. First match wins. Labels are explained in the note.
SITES = [
    ("cudaEventSynchronize", r"^moe\|route_topk", "RouterDrain::arm / RouterRead (router read-back)"),
    ("cudaEventSynchronize", r"ep_(cold|hot)\|recipe_scatter", "recipe_group upload_descriptors (descriptor stage)"),
    ("cudaStreamSynchronize", r"attn_core\|ib_rfinish", "ds4_index_peer_finish (peer index join, layers 2/8/14)"),
    ("cudaStreamSynchronize", r"\|expand->hc_proj|\|19$|\|20$", "move_activation layer 20 (ds_copy_peer_f32)"),
    ("cudaMemcpyPeer", r"", "move_activation layer 20 (ds_copy_peer_f32)"),
    ("cudaMemcpy", r"attn_core\|normalize_rows->transform_heads", "attention prompt index: host-read of tile plan (layers 2/8/14)"),
    ("cudaMemcpy", r"attn_core\|scatter_result_b16->transform_heads", "attention: sync read-back after wkv/scatter (layers 0/2)"),
    ("cudaMemcpy", r"\|expand->unpack", "Engram apply (layers 1/14): host->device row upload"),
    ("cudaMemcpy", r"gather_embed->", "embedding: ids upload"),
    ("cudaDeviceSynchronize", r"", "scratch preflight ds_slot_pool_release / pressure drain"),
    ("cudaFree", r"", "allocator: transient pool reclaim / deferred ds_free collect / native scratch regrow"),
    ("cudaMalloc", r"", "allocator: transient pool miss / native scratch regrow"),
    ("cudaMemGetInfo", r"", "expert cache capacity() / reserve (free-VRAM probe)"),
]


def site_of(api, ctx):
    for a, rx, label in SITES:
        if a == api and re.search(rx, ctx):
            return label
    return "other"


def main():
    a = sys.argv[1:]
    db_path, log_path = a[0], a[1]
    jout = a[a.index("--json") + 1] if "--json" in a else None
    lo, hi = (int(x) for x in (a[a.index("--layers") + 1] if "--layers" in a else "0-19").split("-"))
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    names = dict(db.execute("select id, value from StringIds"))
    sess = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    k0, k1 = db.execute("select min(start), max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    chunks = [c for c in log_chunks(log_path, sess) if c["rows"] == 12288 and c["start"] >= k0 and c["end"] <= k1]
    if not chunks:
        sys.exit("no full chunk inside the capture")
    A, B = chunks[0]["start"], chunks[-1]["end"]
    N = len(chunks)
    # GPU activity per device: kernels, copies (charged to the executing device), memsets.
    act = collections.defaultdict(list)
    kname = {}
    for s, e, d, c, n in db.execute("select start, end, deviceId, correlationId, shortName from CUPTI_ACTIVITY_KIND_KERNEL "
                                    "where end > ? and start < ?", (A - CAP, B + CAP)):
        act[d].append((s, e)); kname[c] = names.get(n, "?")
    for tbl in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        for s, e, d in db.execute(f"select start, end, deviceId from {tbl} where end > ? and start < ?", (A - CAP, B + CAP)):
            act[d].append((s, e))
    devs = sorted(act)
    busy = {d: union(sorted(act[d])) for d in devs}
    bstart = {d: [x[0] for x in busy[d]] for d in devs}
    best = {}
    for s, e, n, g, c in db.execute("select start, end, nameId, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                    "where start >= ? and start < ?", (A, B)):
        if c not in best or e - s > best[c][1] - best[c][0]:
            best[c] = (s, e, names[n].split("_v")[0], g, c)
    main_tid = collections.Counter(v[3] for v in best.values()).most_common(1)[0][0]
    calls = sorted(v for v in best.values() if v[3] == main_tid)
    nv = [(s, e, t) for s, e, t, g in db.execute(
        "select start, end, coalesce(text, (select value from StringIds where id = textId)), globalTid from NVTX_EVENTS "
        "where end is not null and start < ? and end > ?", (B, A)) if g == main_tid]
    att = sorted(s for s, e, t in nv if t == "attention")
    nv_sorted = sorted(nv)
    nv_starts = [x[0] for x in nv_sorted]

    def nvtx_at(t):
        i = bisect.bisect_right(nv_starts, t)
        inside = [(e - s, x) for s, e, x in nv_sorted[max(0, i - 400):i] if s <= t < e]
        return "/".join(x for _, x in sorted(inside, reverse=True))

    def chunk_of(t):
        for i, c in enumerate(chunks):
            if c["start"] <= t < c["end"]:
                return i
        return None

    def layer_of(t, ci):
        c = chunks[ci]
        la = [x for x in att if c["start"] <= x < c["end"]]
        return bisect.bisect_right(la, t) - 1

    def neigh(i, d, seq):
        j = i + d
        while 0 <= j < len(seq):
            if seq[j][4] in kname:
                return kname[seq[j][4]][:24]
            j += d
        return "-"

    # Engine-thread timeline: [start, end, key] per call (sync calls keyed by site, others by API name).
    timeline = []
    rows = collections.defaultdict(lambda: {"n": 0, "host": 0.0, "idle": [0.0] * len(devs), "both": 0.0, "layers": collections.Counter()})
    threads = {"engine": calls, "workers": sorted(v for v in best.values() if v[3] != main_tid)}
    for who, seq in threads.items():
        for i, (s, e, n, g, c) in enumerate(seq):
            sync = n in SYNC or n.startswith(SYNC_PREFIX)
            ci = chunk_of(s)
            if ci is None:
                continue
            if not sync:
                if who == "engine":
                    timeline.append((s, e, None, n))
                continue
            L = layer_of(s, ci)
            in_scope = lo <= L <= hi if L >= 0 else False
            ctx = f"{nvtx_at(s) if who == 'engine' else 'worker'}|{neigh(i, -1, seq)}->{neigh(i, 1, seq)}|{L}"
            label = site_of(n, ctx) if who == "engine" else ("peer worker: " + site_of(n, "ep_cold|recipe_scatter"))
            key = (who, n, label, "L0-19" if in_scope else ("pre-L0" if L < 0 else "L20+"))
            r = rows[key]
            r["n"] += 1; r["host"] += (e - s) / 1e6; r["layers"][L] += 1
            if who == "engine":
                timeline.append((s, e, key, n))
    timeline.sort()
    tl_starts = [t[0] for t in timeline]
    other = collections.Counter()

    def charge(g0, g1, slot):
        """Charge the idle interval [g0, g1) to the engine thread's activity; slot = device index or 'both'."""
        j = max(0, bisect.bisect_right(tl_starts, g0) - 1)
        cur = g0
        last_sync = None
        # the last sync call that ended before g0
        k = j
        while k >= 0 and k > j - 64:
            if timeline[k][2] is not None and timeline[k][1] <= g0:
                last_sync = timeline[k]
                break
            k -= 1
        while cur < g1:
            while j < len(timeline) and timeline[j][1] <= cur:
                if timeline[j][2] is not None:
                    last_sync = timeline[j]
                j += 1
            if j < len(timeline) and timeline[j][0] <= cur:
                s, e, key, n = timeline[j]
                seg_end = min(e, g1)
                dur = (seg_end - cur) / 1e6
                if key is not None:
                    add(key, slot, dur)
                else:
                    other[(n, slot)] += dur
                cur = seg_end
                continue
            nxt = timeline[j][0] if j < len(timeline) else g1
            seg_end = min(nxt, g1)
            dur = (seg_end - cur) / 1e6
            if last_sync is not None and cur - last_sync[1] < 1_000_000:
                add(last_sync[2], slot, dur)
            else:
                other[("(host code)", slot)] += dur
            cur = seg_end

    def add(key, slot, dur):
        if slot == "both":
            rows[key]["both"] += dur
        else:
            rows[key]["idle"][slot] += dur

    for c in chunks:
        A_, B_ = c["start"], c["end"]
        for k, d in enumerate(devs):
            for g0, g1 in minus([(A_, B_)], clip(busy[d], A_, B_)):
                charge(g0, g1, k)
        either = union(sorted([x for d in devs for x in clip(busy[d], A_, B_)]))
        for g0, g1 in minus([(A_, B_)], either):
            charge(g0, g1, "both")
    out = []
    print(f"capture {db_path}: {N} full chunks {[c['pos'] for c in chunks]}, mean wall {sum(c['total_ms'] for c in chunks) / N:.1f} ms")
    print(f"{'thread':7} {'api':22} {'scope':6} {'n/chunk':>8} {'host ms':>8} " + " ".join(f"{'idle d' + str(d):>8}" for d in devs) + f" {'both':>7}  site")
    for key, r in sorted(rows.items(), key=lambda kv: -max(kv[1]["idle"])):
        who, n, label, scope = key
        line = (f"{who:7} {n:22} {scope:6} {r['n'] / N:8.2f} {r['host'] / N:8.2f} " +
                " ".join(f"{v / N:8.2f}" for v in r["idle"]) + f" {r['both'] / N:7.2f}  {label}")
        print(line)
        out.append(dict(thread=who, api=n, site=label, scope=scope, per_chunk=r["n"] / N, host_ms=r["host"] / N,
                        idle_ms={str(d): v / N for d, v in zip(devs, r["idle"])}, both_idle_ms=r["both"] / N,
                        layers=dict(sorted(r["layers"].items()))))
    print("\nidle not charged to a synchronising call (ms per chunk): " + ", ".join(
        f"{n} [{'both' if sl == 'both' else 'd' + str(devs[sl])}] {v / N:.2f}"
        for (n, sl), v in sorted(other.items(), key=lambda kv: -kv[1])[:12]))
    for k, d in enumerate(devs):
        tot = sum(sum(y - x for x, y in minus([(c["start"], c["end"])], clip(busy[d], c["start"], c["end"]))) for c in chunks) / 1e6 / N
        print(f"device {d}: idle {tot:.1f} ms per chunk (no kernel, copy or memset)")
    # Per-layer neither-busy gaps and host activity in them.
    print("\nper layer (mean per chunk): neither GPU busy (no kernel, no copy), and the engine thread's API time inside")
    gaps = collections.defaultdict(lambda: [0.0, collections.Counter()])
    for ci, c in enumerate(chunks):
        la = [x for x in att if c["start"] <= x < c["end"]]
        bounds = [c["start"]] + la + [c["end"]]
        either = union(sorted([x for d in devs for x in clip(busy[d], c["start"], c["end"])]))
        nothing = minus([(c["start"], c["end"])], either)
        cs = [x[0] for x in calls]
        for g0, g1 in nothing:
            k = bisect.bisect_right(bounds, g0) - 2  # -1 = before layer 0
            gaps[k][0] += (g1 - g0) / 1e6
            j = bisect.bisect_left(cs, g0 - CAP)
            covered = []
            while j < len(calls) and calls[j][0] < g1:
                s, e, n, _, _ = calls[j]
                if e > g0:
                    ov = (min(e, g1) - max(s, g0)) / 1e6
                    if ov > 0:
                        gaps[k][1][n] += ov
                        covered.append((max(s, g0), min(e, g1)))
                j += 1
            api = sum(y - x for x, y in union(sorted(covered))) / 1e6
            gaps[k][1]["(host code)"] += (g1 - g0) / 1e6 - api
    for k in sorted(gaps):
        tot, what = gaps[k]
        top = ", ".join(f"{n} {v / N:.2f}" for n, v in what.most_common(4))
        print(f"  layer {k:3}: {tot / N:6.2f} ms  {top}")
    if jout:
        Path(jout).write_text(json.dumps(dict(chunks=[c["pos"] for c in chunks], rows=out,
                                              gaps={str(k): dict(ms=v[0] / N, host={n: x / N for n, x in v[1].items()}) for k, v in gaps.items()}), indent=1))


if __name__ == "__main__":
    main()
