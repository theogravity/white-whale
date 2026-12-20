# Session router-early-fp8-push: the x push per fused-expand slice (2026-12-19 21:16 – 21:42 PST host clock)

GPU session for the experiment "router early, narrow x push", for whoever works on cold prefill against vLLM.

- Design: [router-early-fp8-push note](../../docs/notes/router-early-fp8-push-2026-12-19.md). The narrow push is not
  bit-identical, and the early router was already in place, so neither was built. The note's §4 lever
  `WW_X_PUSH_EARLY` was measured instead.
- Plan: [router-early-fp8-push](../harness/plans/router-early-fp8-push.md).
- Raw data: [results/agents/router-early-fp8-push-20261219/](../results/agents/router-early-fp8-push-20261219/).

**Verdict: `WW_X_PUSH_EARLY=2` kept as a candidate for promotion; mode 1 not shown.**

- Mode 2 is bit-identical and faster than both neighbouring controls at 196k: −1.5 / −1.8 %, outside the ~1 % noise.
  Both XS2 samples are below all four control samples.
- At 505k: −2.1 % (one sample each).
- At 60k: flat (−0.4 / −0.0 %), no regression.
- Under the plan's rule ("faster than both controls at 60k and at 196k") the 60k column does not show a gain. Under
  the net-benefit rule it is a gain at 196k and 505k with 60k flat. Not merged, not promoted, production unchanged.

## 1. Setup

| Item | Value |
|---|---|
| Branch | `experiment/router-early-fp8-push` from `candidate/prefill-round2` (worktree `/home/theo/src/ww-router`) |
| Image | `white-whale:3688164` (`LATEST` not set), every arm; later commits change only the plan, session scripts and records |
| Settings | production settings + harness pins + the four round-2 levers on in every arm (`WW_PROMPT_SYNC_DIET`, `WW_PROMPT_FUSE_CHAIN`, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD` = 1: production's defaults since the merge); controls = those four; checked through `/admin/flags` per arm |
| Host | `power1_cap` 225000000; GPUs at stock clocks (`*.meta`) |
| Xid | 0 at the start, after every boot and at the end |
| GPU lock | taken by `session.sh`; production stopped 21:17, restored by the restore trap at 21:41 (`production: up`, `white-whale:latest`, healthy) |

## 2. Results

### 2.1 GPU identity test (step G)

`cuda_x_push_early_matches`, modes 0 / 1 / 2 / 0 after a discarded pass, with the round-2 levers on: passed.

- 1,336 digests per arm: the peer's x landing after every layer's staging, plus h and x at every fused boundary.
  All of them are identical across the four arms, as are the greedy tokens and the KV + DSpark snapshots.
- Counters per 3 × 12,288 + 77-token prompt:

| Mode | Stagings | Slice copies | Early free |
|---|---:|---:|---:|
| 1 | 60 | 240 | 0 |
| 2 | 60 | 240 | 59 |
| 0 | 0 | 0 | 0 |

### 2.2 Cold TTFT (two seeds per size; tok/s = prompt tokens / TTFT)

| Arm | 60k TTFT s (mean) | 196k TTFT s (mean) | 505k TTFT s | 196k tok/s (mean) | min free VRAM MiB GPU 1 / 2 |
|---|---:|---:|---:|---:|---|
| C1 | 4.13 | 12.93 | — | 15,132 | 852 / 1,080 |
| XS2 (`=2`) | 4.11 | 12.74 | 34.10 | 15,362 | 586 / 1,086 |
| XS1 (`=1`) | 4.11 | 12.97 | — | 15,084 | 732 / 1,344 |
| C2 | 4.12 | 12.97 | 34.82 | 15,084 | 318 / 680 |

| Arm | 60k: 602041 / 5817 (s; tok/s) | 196k: 602042 / 5818 (s; tok/s) |
|---|---|---|
| C1 | 4.192 / 4.068; 14,324 / 14,789 | 13.007 / 12.860; 15,048 / 15,215 |
| XS2 | 4.157 / 4.073; 14,445 / 14,773 | 12.805 / 12.675; 15,286 / 15,438 |
| XS1 | 4.152 / 4.077; 14,463 / 14,758 | 13.018 / 12.930; 15,036 / 15,132 |
| C2 | 4.165 / 4.067; 14,417 / 14,793 | 13.012 / 12.937; 15,043 / 15,125 |

- 505k: XS2 34.097 s (14,810 tok/s) against C2 34.821 s (14,502 tok/s).
- Against the neighbouring controls (C1, C2):
  - XS2: 60k −0.4 / −0.0 %, 196k −1.5 / −1.8 %, 505k −2.1 % (C2 only).
  - XS1: 60k −0.4 / −0.0 %, 196k +0.3 / −0.0 %.
- Control spread: the two control means differ by 0.2 % at 60k and 0.3 % at 196k.
- Identity: every content and reasoning hash of XS1 / XS2 equals C1's and C2's. All of them also equal session
  cmp-1214's references (`3fc17bbcefdd`, `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`).
- VRAM floor: XS2's lowest free value (586 MiB, GPU 1) lies inside the controls' range (318–852 MiB); no failed
  allocation, no OOM retry in the timed prompts.
- Counters: XS2 1,660 per-slice stagings with 1,660 early frees, XS1 840 stagings, 0 declined. Controls 0.

### 2.3 Planning identity (P2, mode 2)

`plan1` greedy `61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0`. 660 per-slice stagings, 655 early frees, 0 declined.
276 scratch recoveries in the arm, about as many as the candidate bracket's PA with the same four levers (275).

### 2.4 Mechanism (nsys, one cold ~196k prompt, 166 layers matched)

Medians, ms after `route_topk` on GPU 0; `analysis/NC-push-window.txt`, `analysis/NX2-push-window.txt`:

| Event | NC (control) | NX2 (mode 2) |
|---|---:|---:|
| Last `wo_b` result slice lands | −1.13 | −1.07 |
| Last fused expand slice ends | −0.81 | −0.80 |
| x push first copy starts | −0.80 | −2.05 |
| x push last copy ends | 2.56 | 0.65 |
| Peer's first `recipe_rows` | 2.73 | 1.57 |

- The note's mechanism holds: the push ends 1.9 ms earlier, and the peer starts its experts 1.16 ms earlier per layer.
- The early slices delay the last `wo_b` landing by 0.06 ms (median).
- The peer's start (1.57 ms) is now after the push end (0.65 ms): the host route path is the floor, as the note
  predicted (§4.2). The router top-k ends 0.8 ms after the expand, not the ~0.45 ms estimated.

## 3. Not verified

- A second session sample of each arm (two samples per arm-size here; the plan allows no reruns).
- The 60k column: the expected gain per layer is the same, so a smaller effect at 60k than at 196k is not explained.
  The likeliest reason is that fewer of the 60k chunks' layers are push-bound; no capture of a 60k prompt was made.
- Decode: not measured. The lever acts only in the fused prompt chain.

## 4. Deviations from the plan

| What | Effect |
|---|---|
| Step G ran with all four round-2 levers on (the plan's G listed production.env only) | production runs them by default since the merge; identity is checked on the configuration that would ship |

## 5. Clean-up

- Scratch prefix tier `bracket/prefix-scratch` and the captures (`/tmp/ww-rx`, they embed the key) deleted.
- No `/run/user/1000/ww-auth.*` directories were left.
