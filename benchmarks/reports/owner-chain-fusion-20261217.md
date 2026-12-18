# Session owner-chain-fusion: fewer passes on the owner GPU's prompt chain (2026-12-17 18:19 – 19:37 PST host clock)

GPU session for the prompt-path lever "shrink the owner GPU's serial elementwise chain" (`WW_PROMPT_FUSE_CHAIN`). For
whoever works on cold prefill (TTFT against vLLM). Design, profile table and fusion ranking:
[owner chain fusion note](../../docs/notes/owner-chain-fusion-2026-12-17.md); plan:
[owner-chain-fusion](../harness/plans/owner-chain-fusion.md).

Code: branch `experiment/owner-chain-fusion` from `main` `11c29c75` (worktree `/home/theo/src/ww-fuse-chain`); image
`white-whale:b3cad39` (branch commit `b3cad393`, `LATEST` not set) for every arm. Raw data:
[results/agents/owner-chain-fusion-20261217/](../results/agents/owner-chain-fusion-20261217/).

**Verdict: kept, candidate for promotion** (the standing rule: bit-identical and faster than both neighbouring controls
at 60k and 196k, beyond the ~1 % cold-prefill spread). Not merged, not rolled; production unchanged. The one 505k
sample is unresolved (below).

- **Identity holds:** the GPU test compares 1,216 h / x digests per arm (every FFN and attention boundary of every
  chunk), tokens and KV + DSpark snapshots: off / on / off identical. Every cold prompt (60k and 196k, two seeds each;
  505k) is hash-identical to the controls and session cmp-1214; planning greedy `61da3309f2d4` with the flag on.
- **Gain −2.7 % at 60k and −1.9 % at 196k** against the mean of the two neighbouring controls, faster than both at
  both sizes and than all five flag-off boots of the day ([section 2](#2-results)). The plan's 4 % figure was a target,
  not the acceptance rule.
- **505k: unresolved.** One sample: X2 40.80 s against C4 38.85 s (+5.0 %), above the flag-off 505k values of the
  day (38.70–39.16 s) but inside earlier sessions' control spread (38.29–40.13 s, session prompt-mirror-h). The planned
  second sample (run 4: X3 / C5) was **not run**: the session was paused by the user before it got the GPUs. The 505k
  expert and upload counters of X2 and C4 match, and no allocator event fell in the timed window.
- **Why it is smaller than the owner's own saving** ([section 3](#3-why-the-gain-is-2-)): on GPU 0 the two boundary
  chains shrink by ~1.25 ms (FFN) and ~0.9 ms (attention) per layer, and the median layer cycle falls 40.10 → 38.38 ms,
  but the mean falls only 1.07 ms: the long cycles (stores, Engram layers, host-bound expert starts) do not move.
- **Xid 0 → 0** on every boot. CPU cap 225 W (`power1_cap` 225000000), stock GPU clocks (max SM 3090 MHz, 600 W limit).

## 1. What ran

| Run | Arm | Settings | Fixture | Note |
|---|---|---|---|---|
| 1 | G | GPU test `cuda_prompt_fuse_chain_matches` | 3 × 12,288 + 77 tokens | Failed: test harness defect (probe record cleared on stop), [section 6](#6-deviations-from-the-plan) |
| 2 | G | as run 1, after the test-only fix (`6bdfff70`) | same | **Passed** |
| 2 | C1, X1, C2 | `WW_PROMPT_FUSE_CHAIN=0`, `=1` (+ planning, 505k), `=0` (+ 505k) | 5k warm-up, 60k / 196k × 2 seeds | **The flag never reached the engine** (harness override); X1 is a third control |
| 2 | N1 | flag on, nsys | — | Stopped by the new flag check, no capture |
| 3 | C3, X2, C4 | `=0`; `=1` (+ planning, 505k); `=0` (+ 505k) | as run 2 | The bracket; `/admin/flags` checked per arm |
| 3 | N2 | `=1` under nsys (light) | cold 196k `62000,700001`, 8 s from +5 s | Per-chunk and per-layer analysis |
| 4 | X3, C5 | `=1`, `=0`; the 505k prompt alone | 5k warm-up, 505k | **Not run**: queued behind other sessions, stopped before it took the GPU lock when the user paused the work ([plan addendum](../harness/plans/owner-chain-fusion.md#addendum-2026-12-17-1945-after-run-3)) |

- Seeds: `602041` / `5817` (~60k), `602042` / `5818` (~196k), `602043` (~505k), session cmp-1214's prompts; one cold
  boot per arm, fresh prefix tier.
- Every arm: production settings + harness pins (`WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`) + the arm's flag
  value, passed explicitly to the controls too.

## 2. Results

TTFT in seconds; prefill rate = prompt tokens / TTFT; 60k and 196k are the mean of two seeds.

| Arm | Flag | 60k TTFT | 60k tok/s | 196k TTFT | 196k tok/s | 505k TTFT | 505k tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| C1 (run 2) | off | 4.58 | 13,114 | 14.69 | 13,320 | — | — |
| X1 (run 2) | off (not passed) | 4.55 | 13,210 | 14.46 | 13,533 | 38.70 | 13,050 |
| C2 (run 2) | off | 4.59 | 13,101 | 14.55 | 13,456 | 39.16 | 12,897 |
| C3 (run 3) | off | 4.61 | 13,034 | 14.49 | 13,507 | — | — |
| **X2 (run 3)** | **on** | **4.47** | **13,457** | **14.19** | **13,789** | **40.80** | **12,377** |
| C4 (run 3) | off | 4.57 | 13,147 | 14.44 | 13,552 | 38.85 | 12,999 |

| Comparison | 60k | 196k | 505k |
|---|---:|---:|---:|
| X2 against the mean of C3 / C4 | −2.7 % | −1.9 % | +5.0 % (C4 only) |
| X2 against the mean of the five flag-off boots (C1, X1, C2, C3, C4) | −2.5 % | −2.3 % | +4.9 % (X1, C2, C4) |

- Flag-off spread over five boots: 60k 4.55–4.61 s, 196k 14.44–14.69 s. X2 lies below every control at 60k and 196k.
- Counters (`/metrics` `prompt_fuse_chain`, X2, timed prompts): 2,320 fused FFN boundaries (9,280 slices), 2,320 FP16
  copies reused, 2,040 deferred attention-boundary finishes; 2,880 / 2,584 boundaries declined (chunks without the
  sliced halves call or sliced collect: the short last chunks, decode verify passes).
- Planning greedy (X2): `61da3309f2d4`, four task hashes and walls equal to run 2's flag-off X1 (375.8 / 375.6 s).

## 3. Why the gain is ~2 %

N2 (flag on, cold 196k seed `700001`) against P1 (production `c39f589`, cold 196k seed `602042`, the cold-prefetch
session's capture): 8 full chunks each. Different prompts and positions: indicative, not a paired measurement.
Raw: [nsys/](../results/agents/owner-chain-fusion-20261217/nsys/).

| Per 12,288-row chunk | P1 | N2 |
|---|---:|---:|
| Wall (ms) | 899.8 | 883.8 |
| GPU 0 busy / GPU 1 busy | 611.9 / 493.6 | 611.2 / 500.1 |
| Neither busy (copy only) | 163.0 (123.4) | 144.4 (107.5) |
| GPU-0 kernels | 8,506 | 8,823 |
| `interleave` + `f32_to_half` (count, ms) | 40, 10.7 | 0, 0 |
| `expand_prepare_v2` + `expand_prepare_halves` (count, ms) | 37, 36.4 | 148, 35.4 |
| `finish_peer` (count, ms) | 80, 17.1 | 80, 19.0 |

Layer cycle on GPU 0 (route top-k to route top-k, layers 3–13 of each chunk, 88 cycles;
[segments.py](../results/agents/owner-chain-fusion-20261217/segments.py)):

| Segment (ms) | P1 median | N2 median | P1 mean | N2 mean |
|---|---:|---:|---:|---:|
| Router → first expert (read-back behind the x push, host) | 4.13 | 4.27 | 4.60 | 5.00 |
| Experts | 13.97 | 13.95 | 13.92 | 14.06 |
| Owner tail (first `finish_peer` → `wq_b` output) | 4.52 | 3.86 | 6.15 | 5.85 |
| Attention (→ FFN boundary start) | 13.52 | 12.76 | 16.25 | 15.75 |
| FFN window (→ router) | 2.31 | 1.92 | 2.74 | 1.93 |
| **Cycle** | **40.10** | **38.38** | **43.66** | **42.59** |

- **FFN boundary:** the fused slices start right after the owner's last `wo_b` GEMM (the 0.80 ms wait for the last
  peer result slice is gone) and run back to back for 1.12 ms; before, wait + `interleave` + expand + `f32_to_half`
  took 2.37 ms. The last landing now arrives while slices 0–2 run.
- **Attention boundary:** the peer's collect slices have landed by the time the owner's experts end, so finish k +
  expand k run back to back (1.83 ms against 1.86 ms of waits and finishes + 0.92 ms of expand); each `finish_peer`
  slice is slower (0.25–0.27 against 0.21–0.23 ms).
- **The cycle's mean moves 1.07 ms, its median 1.72 ms:** the long cycles keep their length. They are bounded by
  something other than the owner's chain: the router read-back behind the 126 MB x push and the host's descriptor build
  before the experts (4.1–5.0 ms per layer, unchanged), prefix-checkpoint stores, the Engram layers.
- **GPU 0's busy time is unchanged** (611 ms): the chain kernels lost ~10 ms per chunk, the other families varied by
  prompt (experts +3.8, dense +3.1, indexer +2.3 ms; different prompt and positions).
- **505k:** no capture at 505k; the one slow sample is unexplained (section 2).

## 4. GPU identity test

`batch::tests::cuda_prompt_fuse_chain_matches` (run 2, from the branch tree `6bdfff70` = image source + the test-only
fix): one model, a discarded pass, then flag off / on / off through the runtime cell on 3 × 12,288 + 77 tokens.

| Check | Result |
|---|---|
| h and x digests at every FFN and attention boundary of every chunk | 1,216 per arm, identical in all three arms |
| Greedy tokens, KV + DSpark snapshots at every checkpoint | identical |
| On-arm counters | 60 fused FFN boundaries (240 slices), 60 FP16 copies reused, 51 deferred attention-boundary finishes |
| Off-arm counters | unchanged |

- Settings: production.env, the cold-prefetch session's 336-expert subset plan, no hot pin (the production plan's
  61 GiB of pinned cold experts exceed the build wrapper's 32 GiB test cap). Log:
  [G.log](../results/agents/owner-chain-fusion-20261217/bracket/run2-flag-not-passed/G.log).
- The digest is a wrapping sum of splitmix64(index, 8-byte word) (`ds_debug_digest64`, test-only): order-independent,
  so deterministic.
- SASS: every existing kernel of `residual.cu` and `moe.cu` is byte-identical to `origin/main` (443 functions;
  `tools/sass_diff.py`, [sass-diff.txt](../results/agents/owner-chain-fusion-20261217/sass-diff.txt)); the five new
  functions are `expand_prepare_halves` (four instantiations) and the test digest.

## 5. VRAM and allocator

| Arm | Min free MiB in the timed prompts (GPU 1 / GPU 2) | Scratch recoveries (whole arm) | Allocation OOM retries (whole arm) |
|---|---|---:|---:|
| C3 | 942 / 732 | 1 | 1 |
| X2 | 828 / 616 | 469 | 12 |
| C4 | 678 / 24 | 1 | 1 |
| X1 (run 2, flag off, with planning) | 948 / 1,000 | 58 | 25 |

- Every X2 recovery and retry falls in its planning run (from 19:25:36, after the timed window ended at 19:24:51).
  Run 2's X1 ran the same planning with the flag off: 58 recoveries. Planning wall time and outputs are equal, so the
  recoveries cost nothing visible; the cause is not isolated. Candidates: `retired_shared` (+252 MB held on GPU 0 for
  one more layer at each deferred attention boundary) and the FP16 buffer now allocated before the MoE's `weighted`.
- No failed allocation, no out-of-memory error, no CUDA error in any arm.

## 6. Deviations from the plan

| Planned | What happened | Effect |
|---|---|---|
| G before the arms | Run 1: G failed in 80 s with "too few probe points: 0": `probe_record(false)` cleared the record before `probe_take` | Test-only fix `6bdfff70` (the server binary's behaviour is unchanged, so `b3cad39` stayed the image); G passed in run 2 |
| X1 = flag on | The harness override (`override.yml`, generated by `gen_override.py`) forwards only listed names; `WW_PROMPT_FUSE_CHAIN` was not listed, so X1 booted with the flag off (`/admin/flags`: empty, no `prompt_fuse_chain` in `/metrics`) | X1 is reported as a third control. Fix `bb09297a`: the name in `gen_override.py`, `override.yml` regenerated; `arm.sh` now stops an arm whose engine value differs |
| N1 capture | `arm.sh` was edited while N1 ran; bash read the new check mid-script, which found the mismatch and stopped the arm (exit 6, server down, restore trap ran) | No harm; N2 (run 3) is the capture |
| One session | Four driver runs (lock waits between them: other agents' sessions) | Same image for every arm |

## 7. Production

- Each run's restore trap brought production back (`restore.log` per run: `production running`, post-check `up`).
- Other agents' sessions held the GPUs between my runs and after run 3. At the end (20:11 PST): production
  container `white-whale` absent, `tools/ww status` `/health` 503: another agent's harness (`white-whale-bench`,
  image `9c20bcd`, session prompt-sync-diet) held the GPU lock and was booting. Production was not started beside it;
  that run's restore trap restores production at its end. Xid count 0.
- `white-whale:latest` not moved, no pin changed, `white-whale:b3cad39` not rolled.

## 8. Not verified

- The 505k result: one sample, the second (run 4) not run; no capture at 505k.
- The cause of the extra planning recoveries.
- Decode: not measured (the flag acts only on prompt chunks with BF16 streams; the session was paused before a
  decode check).
- F4 (MXFP8 quantization of the `wq_a` input inside the expand) and F5 (`wq_b` BF16 output from cuBLASLt): designed
  ([note §2](../../docs/notes/owner-chain-fusion-2026-12-17.md#2-candidate-fusions-exact-arithmetic-only)), not built.
