# Session prompt-route-host-path: the host route path of wide prompt layers (2026-12-20)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/prompt-route-host-path` (not merged).

GPU sessions for the experiment "close the 60k cold-prefill gap via the host route path", for whoever works on cold
prefill against vLLM.

- Design, host timeline and the 60k finding: [prompt-route-host-path note](../../docs/notes/prompt-route-host-path-2026-12-20.md).
- Plan: [prompt-route-host-path](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/harness/plans/prompt-route-host-path.md) (§7: the second session).
- Raw data: [results/agents/prompt-route-host-path-20261220/](https://github.com/theogravity/white-whale/tree/experiment/prompt-route-host-path/benchmarks/results/agents/prompt-route-host-path-20261220/)
  (`bracket/` session 1, `bracket2/` session 2, `analysis/`).

**Verdict: `WW_ROUTE_SPLIT` not shown, not kept; production unchanged.**

- Identity holds in both modes: GPU test, every cold hash, planning `61da3309f2d4`, 0 of 3,040 verify mismatches.
- Mode 1 (session 1) and mode 2 (session 2) are flat against both neighbouring controls at 60k, 196k and 505k.
- Mode 2 moved the peer's first expert kernel 0.31 ms earlier per layer (capture). The layer end moved only 0.17–0.29
  ms: the peer is compute-bound once it starts. That is ~0.4–0.7 % per chunk, under the ~1 % noise.
- The 60k-specific gap is not in the route path: it is the per-request step structure (decoder passes at the prefix
  store points, the tail step; [note §2](../../docs/notes/prompt-route-host-path-2026-12-20.md#2-what-makes-60k-different-per-request-steps)).

## 1. Setup

| Item | Session 1 | Session 2 |
|---|---|---|
| Branch | `experiment/prompt-route-host-path` from `main` `aea8abf9` (worktree `/home/theo/src/ww-route`) | same |
| Image | `white-whale:4e73b4d` (mode 1) | `white-whale:b96a8a1` (adds mode 2; `verify` = mode 2 + comparison) |
| Settings | production settings + harness pins; production's five prompt-path flags checked through `/admin/flags` per arm (`ALL5`); X adds `WW_ROUTE_SPLIT=1` | same; X2 adds `WW_ROUTE_SPLIT=2` |
| Host | `power1_cap` 225000000; GPUs at stock clocks (`*.meta`) | same |
| Xid | 0 at the start, after every boot and at the end | same |
| GPU lock and production | taken at 08:28 PST after six refused attempts (another agent's job); production down 08:28–08:58, restored by the restore trap (`production: up`) | taken at 09:50 after six refused attempts; production down 09:50–10:17, restored (`production: up`) |
| Suites before the image | `tools/test_all.sh`: every cargo step passed (production features: 1,042 passed); the Python suite's one failure was a stale CONFIGURATION.md, regenerated in the image's commit, then 600 tests OK | cargo steps passed (1,042); the Python suite's one failure was a link to this report before it existed, then the docs tests OK |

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

09:50–10:17 PST. Plan amendment: [plan §7](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/harness/plans/prompt-route-host-path.md#7-second-session-ww_route_split2-amendment-2026-12-20-before-its-gpu-time).
Raw data in `bracket2/`.

### 3.1 GPU identity test (step G)

Modes 0 / 1 / 2 / verify / 0 after a discarded pass: passed. 1,336 digests, tokens and KV + DSpark snapshots identical
across the five arms; 120 split layers in 1, 2 and verify; 120 verified, 0 mismatches.

### 3.2 Cold TTFT

| Arm | 60k TTFT s (mean) | 196k TTFT s (mean) | 505k TTFT s | 60k tok/s (mean) | 196k tok/s (mean) | 505k tok/s |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 4.07 | 12.76 | — | 14,782 | 15,343 | — |
| X2 (`=2`) | 4.10 | 12.76 | 33.91 | 14,675 | 15,336 | 14,890 |
| C2 | 4.08 | 12.77 | 34.00 | 14,735 | 15,326 | 14,850 |

| Arm | 60k: 602041 / 5817 (s) | 196k: 602042 / 5818 (s) |
|---|---|---|
| C1 | 4.104 / 4.029 | 12.865 / 12.648 |
| X2 | 4.089 / 4.103 | 12.802 / 12.721 |
| C2 | 4.118 / 4.041 | 12.903 / 12.639 |

- X2 against C1 / C2: 60k +0.7 / +0.4 % (seed 5817 slower, seed 602041 faster than both), 196k +0.0 / −0.1 %, 505k
  −0.3 % (C2 only).
- Control spread: 0.3 % at 60k, 0.1 % at 196k.
- Identity: every content hash equals the controls' and session cmp-1214's references.
- VRAM floor (min free MiB, GPU 1 / GPU 2): C1 784 / 774, X2 528 / 868, C2 680 / 1,090.
- Allocation events in the timed prompts: C1 one kernel-scratch OOM retry on device 0 at its first prompt (600 MiB
  requested with 3.1 GiB physically free, recovered); X2 and C2 none. Session 1's X event was the same kind: not
  specific to the lever.

### 3.3 Planning identity (PV2, `WW_ROUTE_SPLIT=verify` = mode 2 + comparison)

`plan1` greedy `61da3309f2d4`; 1,520 layers split, 1,520 verified, 0 mismatches; 277 scratch recoveries in the arm.

### 3.4 Mechanism (nsys, one cold ~196k prompt, 184–185 layers)

Medians, ms after `route_topk` on GPU 0 (`analysis/NC2-*.txt`, `analysis/NX2-*.txt`):

| Event | NC2 (control) | NX2 (`=2`) |
|---|---:|---:|
| Peer hot group launched | 1.48 | 1.16 |
| Peer's first expert kernel | 1.49 | 1.18 |
| GPU 0's hot group launched | 1.17 | 1.01 |
| Peer MoE end (reduce starts) | 12.76 | 12.58 |
| GPU 0 MoE end (last scatter) | 12.09 | 12.09 |
| Layer end (last `finish_peer` slice) | 16.85 (mean 17.07) | 16.55 (mean 16.90) |
| Peer expert busy time | 10.47 | 10.43 |

- The lever works as designed: the peer starts its experts 0.31 ms earlier per layer.
- The peer is busy 10.4 ms of a ~11 ms span, so its end moves 0.18 ms. The layer end moves 0.17 ms (mean) to 0.29 ms
  (median): 3–6 ms per ~0.8 s chunk, 0.4–0.7 %, under the noise. That matches the flat timed arms.
- The worker thread still needs ~0.5 ms from its spawn to its hot group with a ready list: 0.66 ms from the engine's
  `ep_groups` range, which includes the ~0.15 ms peer decode (bench); 0.35 ms in the control. A persistent worker
  could take a further ~0.2–0.3 ms (estimate). It would hit the same compute-bound peer.

## 4. Not verified

- The 60k-specific gap is attributed to per-request steps (note §2) from a 2026-12-17 per-step log; no per-step log
  of the production image was taken.
- Why a fresh worker thread runs the decode 3–4× slower (cold core, cold caches; no OS-runtime trace).
- A second sample of each arm (one session per mode; the plan allows no reruns).
- Mode 2's warm c1 decode: not run (session 1's W with mode 1 was flat; decode never reaches either mode).

## 5. Deviations from the plan

| What | Effect |
|---|---|
| Session 2 (mode 2) added after session 1's captures | written as plan §7 before its GPU time |
| The NVTX split of the worker thread (`analysis/nvtx_worker.py`) was added after session 1 | explains mode 1's flat result |

## 6. Clean-up

- Scratch prefix tiers `bracket/prefix-scratch` and `bracket2/prefix-scratch` and the warm bracket's tier for
  `white-whale:4e73b4d` (`~/.cache/white-whale-bracket/2bd3e2b1d18ced98`, 25 GiB) deleted.
- The captures (`/tmp/ww-rs/nsys`, they embed the key) deleted after the analysis; only the analysis outputs are in
  `analysis/`.
- No `/run/user/1000/ww-auth.*` directory from these sessions. Two others exist (created 09:03 and 09:47, between
  the sessions, during another agent's GPU jobs); not touched.
- Production up after each session (`production: up`); at 10:25 healthy on `white-whale:latest` (another job had
  restarted it after 10:17).
