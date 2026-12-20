# Session prompt-route-host-path: the host route path of wide prompt layers (2026-12-20)

GPU sessions for the experiment "close the 60k cold-prefill gap via the host route path", for whoever works on cold
prefill against vLLM.

- Design, host timeline and the 60k finding: [prompt-route-host-path note](../../docs/notes/prompt-route-host-path-2026-12-20.md).
- Plan: [prompt-route-host-path](../harness/plans/prompt-route-host-path.md) (§7: the second session).
- Raw data: [results/agents/prompt-route-host-path-20261220/](../results/agents/prompt-route-host-path-20261220/)
  (`bracket/` session 1, `bracket2/` session 2, `analysis/`).

**Verdict: session 1, `WW_ROUTE_SPLIT=1`: not shown (flat, identity holds).** Session 2 (`WW_ROUTE_SPLIT=2`):
[section 3](#3-session-2-ww_route_split2).

## 1. Setup

| Item | Session 1 |
|---|---|
| Branch | `experiment/prompt-route-host-path` from `main` `aea8abf9` (worktree `/home/theo/src/ww-route`) |
| Image | `white-whale:4e73b4d` (`LATEST` not set); later commits change only records and add mode 2 |
| Settings | production settings + harness pins; production's five prompt-path flags checked through `/admin/flags` per arm (`ALL5`); X adds `WW_ROUTE_SPLIT=1` |
| Host | `power1_cap` 225000000; GPUs at stock clocks (`*.meta`) |
| Xid | 0 at the start, after every boot and at the end |
| GPU lock | taken by `session.sh` at 08:28 PST after six refused attempts (another agent's job held it); production stopped 08:28, restored by the restore trap at 08:58 (`production: up`) |
| Suites before the image | `tools/test_all.sh`: every cargo step passed (production features: 1,042 passed); the Python suite's one failure was a stale CONFIGURATION.md, regenerated in the image's commit, then 600 tests OK |

## 2. Session 1: `WW_ROUTE_SPLIT=1` (08:28–08:58 PST)

### 2.1 GPU identity test (step G)

`cuda_route_split_matches`, modes 0 / 1 / verify / 0 after a discarded pass, production settings: passed.

- 1,336 digests per arm (the peer's x landing after every staging, h and x at every fused boundary), the greedy
  tokens and the KV + DSpark snapshots: identical across the four arms.
- Split layers: 120 in mode 1, 120 in verify (120 verified, 0 mismatches), 0 in mode 0.

### 2.2 Cold TTFT (two seeds per size; tok/s = prompt tokens / TTFT)

| Arm | 60k TTFT s (mean) | 196k TTFT s (mean) | 505k TTFT s | 60k tok/s (mean) | 196k tok/s (mean) | 505k tok/s |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 4.11 | 12.78 | — | 14,636 | 15,310 | — |
| X (`=1`) | 4.08 | 12.75 | 34.33 | 14,738 | 15,347 | 14,711 |
| C2 | 4.09 | 12.77 | 34.19 | 14,682 | 15,327 | 14,769 |

| Arm | 60k: 602041 / 5817 (s) | 196k: 602042 / 5818 (s) |
|---|---|---|
| C1 | 4.156 / 4.059 | 12.846 / 12.721 |
| X | 4.127 / 4.031 | 12.747 / 12.756 |
| C2 | 4.138 / 4.051 | 12.844 / 12.694 |

- X against C1 / C2: 60k −0.7 / −0.4 %, 196k −0.3 / −0.1 %, 505k +0.4 % (C2 only, one sample each).
- Control spread: 0.3 % at 60k, 0.1 % at 196k (difference of the control means).
- Identity: every content hash of X equals C1's and C2's and session cmp-1214's references (`3fc17bbcefdd`,
  `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`).
- Lever counters: X split 2,240 layers; the controls 0.
- VRAM floor in the timed prompts (min free MiB, GPU 1 / GPU 2): C1 586 / 762, X 206 / 882, C2 886 / 250.
- Allocation events in the timed prompts: X one kernel-scratch OOM retry on device 1 at the start of its first 196k
  prompt (814 MiB requested with 3.2 GiB physically free, recovered by retry, 0 slots evicted); C1 and C2 none.
  The lever allocates no device memory; it moves host issue timing. One event, not explained.

### 2.3 Planning identity (PV, `WW_ROUTE_SPLIT=verify`)

`plan1` greedy `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0`. 1,520 layers split, 1,520 verified, 0 mismatches.
275 scratch recoveries in the arm, as the production-flag planning runs before (275–276).

### 2.4 Warm c1 decode (W, `warm_bracket.sh C X C`, runtime flips on one primed engine)

| Arm | c1 step ms | tokens / step | Hashes |
|---|---:|---:|---|
| C1 | 17.30 | 5.49 | 3 / 3 |
| X (`=1`) | 17.20 | 5.49 | 3 / 3 |
| C2 | 17.20 | 5.49 | 3 / 3 |

Flat (control spread 0.58 %), as expected: decode never reaches the lever.

### 2.5 Mechanism (nsys, one cold ~196k prompt, 184–185 layers)

Medians, ms after `route_topk` on GPU 0; [note §7.1](../../docs/notes/prompt-route-host-path-2026-12-20.md#71-session-1-mode-1):

| Event | NC (control) | NX (`=1`) |
|---|---:|---:|
| CPU from the routes to the first capacity query | 0.54 | 0.03 |
| GPU 0's hot group launched | 1.18 | 0.72 |
| Peer hot group launched | 1.49 | 1.40 |
| Peer hot kernel starts | 1.50 | 1.41 |
| Worker thread: spawn → hot group | 0.37 | 0.87 |

- On production the host is the peer's floor: its hot kernel starts 0.01 ms after the launch.
- Mode 1 took the 0.54 ms off the engine thread, but the per-layer worker thread ran its decode 3–4× slower than the
  engine thread, so the peer gained 0.09 ms. That explains the flat timed arms.

## 3. Session 2: `WW_ROUTE_SPLIT=2`

Pending.

## 4. Not verified

- The 60k-specific gap is attributed to per-request steps (note §2) from a 2026-12-17 per-step log; no per-step log
  of the production image was taken.
- Why a fresh worker thread runs the decode 3–4× slower (cold core, cold caches; no OS-runtime trace).

## 5. Clean-up (session 1)

- Scratch prefix tier `bracket/prefix-scratch` and the warm bracket's tier for `white-whale:4e73b4d`
  (`~/.cache/white-whale-bracket/2bd3e2b1d18ced98`, 25 GiB) deleted. No `/run/user/1000/ww-auth.*` directories left.
- The captures stay in `/tmp/ww-rs/nsys` until session 2 is analysed (they embed the key; never committed).
