#!/usr/bin/env python3
"""Per-layer activation traces of cuda_pipeline_prefill_selection (WW_ACT_TRACE=1): split by arm, then by prompt step
(prefill-timing lines close a step). For the pipelined arms' double step, lane A's labels ("A attention layer N") are
compared with the serial arm's chunk at the same position ("attention layer N"), and lane B's with the next chunk.
usage: trace_cmp.py <test log> [serial arm name]"""
import collections, re, sys
log = open(sys.argv[1], errors="replace").read().splitlines()
ref_name = sys.argv[2] if len(sys.argv) > 2 else "serial2"
arms = collections.OrderedDict(); cur = None
for l in log:
    if l.startswith("act-trace arm "):
        cur = l.split()[-1]; arms[cur] = [[]]
    elif cur and l.startswith("act-trace "):
        m = re.match(r"act-trace (.*): n=(\d+) sum=(\S+) abs=(\S+) hash=(\w+)", l)
        if m: arms[cur][-1].append((m.group(1), m.group(5), m.group(3)))
    elif cur and "prefill-timing" in l:
        m = re.search(r"pos=(\d+) rows=(\d+)", l)
        arms[cur][-1] = (int(m.group(1)), int(m.group(2)), arms[cur][-1])
        arms[cur].append([])
def steps(arm):
    return [s for s in arms[arm] if isinstance(s, tuple)]
ref = {pos: tr for pos, rows, tr in steps(ref_name)}
for arm in arms:
    if arm == ref_name: continue
    for pos, rows, tr in steps(arm):
        if rows == 12288 or pos not in ref:
            same = ref.get(pos) == tr
            print(f"{arm:20s} pos {pos:6d} rows {rows:6d}: {'identical' if same else 'DIFFERS'} ({len(tr)} trace points)")
            continue
        for lane, base in (("A ", pos), ("B ", pos + rows // 2)):
            mine = [(l[len(lane):], h, s) for l, h, s in tr if l.startswith(lane)]
            want = dict((l, (h, s)) for l, h, s in ref.get(base, []))
            first = next(((l, h, s, want.get(l)) for l, h, s in mine if want.get(l, (None,))[0] != h), None)
            print(f"{arm:20s} pos {pos:6d} lane {lane.strip()} vs serial chunk {base}: {len(mine)} points, " +
                  ("identical" if first is None else f"first difference at '{first[0]}': sum {first[2]} vs {first[3][1] if first[3] else '-'}"))
