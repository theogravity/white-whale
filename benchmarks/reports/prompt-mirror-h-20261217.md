# Session prompt-mirror-h: a residual replica on the peer for prompt chunks (2026-12-17 16:51 – 17:34 PST host clock)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/prompt-mirror-h` (not merged).

GPU session for the "prompt-mirror-h" experiment: does a replica of the residual streams on the peer GPU (layers 0–19)
close part of the cold-prefill gap to vLLM? For whoever works on the prompt path's owner / peer asymmetry. Design:
[prompt-mirror-h note](../../docs/notes/prompt-mirror-h-2026-12-17.md); plan:
[prompt-mirror-h](https://github.com/theogravity/white-whale/blob/experiment/prompt-mirror-h/benchmarks/harness/plans/prompt-mirror-h.md).

Code: branch `experiment/prompt-mirror-h` from `origin/main` `11c29c75` (worktree `/home/theo/src/ww-mirror-h`), image
`white-whale:b6bc372` (`LATEST` not set) for every arm. Raw data:
[results/agents/prompt-mirror-h-20261217/](https://github.com/theogravity/white-whale/tree/experiment/prompt-mirror-h/benchmarks/results/agents/prompt-mirror-h-20261217/).

**Verdict: rejected.**

- **Identity holds everywhere:**
  - every cold prompt (60k and 196k with two seeds each, 505k) is hash-identical in content and reasoning across all
    five arms;
  - planning greedy `61da3309f2d4` with the mirror on;
  - verify mode: 0 mismatches in 2,914 comparisons (planning) and 186 (GPU test);
  - the GPU identity test `cuda_prompt_mirror_matches` passes.
- **It is slower, not faster:** +0.7 to +3.4 % TTFT against the neighbouring controls, in all six size comparisons
  ([section 2](#2-results)). The gate was ≥ 8 % lower TTFT at 60k and 196k.
- **Xid 0 → 0.** VRAM minima of the mirror arms lie inside the controls' range ([section 3](#3-vram-and-allocator)).
- **Production at the end:** `white-whale:latest` (`c39f589`), restored by the harness restore trap after every run,
  health 200, chat answered ([section 5](#5-production)).

## 1. What ran

| Arm | Run | Settings (beyond production + harness pins) | Fixture |
|---|---|---|---|
| C1 | 1 | — | warm-up 5k, then 60k / 196k (seeds 20261217, 20261218), 60k / 196k (20261317, 20261318), 505k (20261417) |
| M1 | 1 | `WW_PROMPT_MIRROR_H=1` | stopped after the first prompt: a foreign request ([section 4](#4-deviations-from-the-plan)) |
| M2 | 1 | `WW_PROMPT_MIRROR_H=1`, inherited from M1 (planned as control C2) | as C1 |
| V | 1 | `WW_PROMPT_MIRROR_H=1 WW_PROMPT_MIRROR_VERIFY=1` | one 60k prompt, planning greedy (four tasks) |
| C3 | 2 | — | as C1 |
| M3 | 2 | `WW_PROMPT_MIRROR_H=1` | as C1 |
| C4 | 2 | — | as C1 |
| T | 3 | GPU test, production env, 90 / 100 GiB build scope | `cuda_prompt_mirror_matches` |

- Host: CPU socket cap 225 W (`power1_cap` 225000000), stock GPU clocks (max 3090 / 14001 MHz, 600 W limit), recorded
  at the start of each run. Each arm a fresh boot with an empty prefix tier.
- Clean bracket: **C3 / M3 / C4** (run 2, the arm settings cleared before each boot). C1 / M2 / C3 is a second,
  looser bracket (M2 follows M1's short boot).

## 2. Results

TTFT in seconds and prefill rate (prompt tokens / TTFT); 60k and 196k are the mean of the two seeds, 505k one prompt.

| Arm | 60k TTFT | 60k tok/s | 196k TTFT | 196k tok/s | 505k TTFT | 505k tok/s |
|---|---:|---:|---:|---:|---:|---:|
| C1 (control) | 4.60 | 13,056 | 14.71 | 13,308 | 38.60 | 13,087 |
| M2 (mirror) | 4.77 | 12,600 | 14.92 | 13,122 | 39.75 | 12,710 |
| C3 (control) | 4.62 | 12,990 | 14.91 | 13,129 | 38.29 | 13,196 |
| **M3 (mirror)** | **4.70** | **12,767** | **15.02** | **13,038** | **39.93** | **12,651** |
| C4 (control) | 4.60 | 13,046 | 14.59 | 13,416 | 40.13 | 12,587 |

| Comparison | 60k | 196k | 505k |
|---|---:|---:|---:|
| M3 against the mean of C3 / C4 | +2.0 % | +1.8 % | +1.8 % |
| M2 against the mean of C1 / C3 | +3.4 % | +0.7 % | +3.4 % |

- Control spread: 60k 4.60–4.62 s, 196k 14.59–14.91 s, 505k 38.29–40.13 s. The mirror's 60k and 196k means lie
  above every control; at 505k M3 lies inside the control range (C4 40.13 s).
- The deltas are inside the ±8 % noise band, but all six point the same way: no gain.
- The path ran as designed (`/metrics`, M3): 93 chunks mirrored, 92 adopted at layer 20, 1 abort, 1,840 FFN
  boundaries without an x push, 1,656 `y` pulls, 184 Engram re-syncs, 0 staging fallbacks.
  - The abort is a boot warm-up chunk whose layer-0 attention took the gathered path (no head-parallel `wo_b` to
    mirror); it continued on today's path, as designed.

### 2.1 Why it does not pay (estimate, not profiled)

No nsys capture was taken (time). From the note's accounting (§2–3) and a fresh 196k profile by the cold-prefetch
agent the same day (production `c39f589`; `docs/notes/cold-prefetch-copy-hide-2026-12-17.md` on branch
`experiment/cold-prefetch-copy-hide`, not on this branch):

- The mirror removes 2.5 GB per chunk of x pushes and the 503 MB hand-off, but adds the owner's attention-output
  halves (1.26 GB), the `y` pulls (2.39 GB) and the Engram re-syncs (1.01 GB): **+1.6 GB per chunk on 0→1**.
- There is no NVLink. P2P copies share the host PCIe paths with the cold-expert H2D uploads (354 / 318 copies per
  chunk per GPU): that agent measured exposed P2P 1→0 time doubling (48 → 96 ms per chunk) when more traffic shared
  the link. Extra 0→1 traffic is not free even when no kernel waits for it directly.
- The peer runs ~3.7 ms per layer of extra residual work (two `expand_prepare` + HC, interleave, FP16 copy), part of
  it on a side stream beside its attention heads.
- The owner's device work is unchanged; the lever could only remove owner idle time (note §3 estimated −2 to −5 %).
  What it removed (the x-push read-back stall, the hand-off) is smaller than what the added traffic and peer work
  cost.

## 3. VRAM and allocator

Minimum `memory.free` (MiB, 1 s samples, boot to end of arm; GPU 1 = owner, GPU 2 = peer) and server-log counts:

| Arm | GPU 1 | GPU 2 | OOM retries | Scratch recoveries |
|---|---:|---:|---:|---:|
| C1 | 462 | 1,028 | 0 | 0 |
| M2 | 718 | 1,092 | 2 | 3 |
| C3 | 516 | 1,148 | 1 | 1 |
| M3 | 834 | 796 | 1 | 5 |
| C4 | 852 | 140 | 2 | 3 |
| V (verify + planning greedy) | 74 | 4 | 29 | 96 |

- Cold single prompts: the mirror arms' minima lie inside the controls' range; no failed allocation, no
  out-of-memory, no CUDA error in any arm.
- V ran planning greedy with the verify mode's host syncs. Its 4 MiB peer minimum has no control in this session
  (session transient-headroom measured 306 / 298 MiB for planning greedy on a control); **not separated: the mirror,
  the verify mode or the fixture**.
- The note's peak estimate (~0.9–1.2 GB more on the peer in layers 0–19) was not measured per phase.

## 4. Deviations from the plan

| Planned | What happened | Effect |
|---|---|---|
| Order T, C1, M1, C2, V | Run 1: T failed in 9 s (`WW_FLASHINFER_DIR` unset); M1's first probe failed its check; C2 ran with the mirror on | T rerun twice (run 3), bracket rerun as run 2 |
| M1 | A 36-token request from another client reached port 8001 during M1's first 60k probe (`requests_started` 2); `cold_prefill.py` stopped the arm. Its text was identical to C1's; its 4.85 s TTFT is contaminated and not used | Run 2's driver runs one probe per prompt and keeps going |
| C2 = control | `lib.sh` `apply_env` exports each arm's settings into the driver's shell, so M1's `WW_PROMPT_MIRROR_H=1` carried into C2 (93 chunks mirrored) | C2 reported as M2; run 2 clears the flags before every boot |
| T before the arms | T ran last (run 3). Second attempt: the build wrapper's 32 GiB memory scope killed the test during the model load (production uses ~64 GiB); third attempt with `WW_BUILD_MEM_HIGH=90G WW_BUILD_MEM_MAX=100G` passed | GPU identity confirmed after the bracket |
| Samplers | Killing the `harness_bg` subshell left its `nvidia-smi -lms` child running; the CSVs kept growing into later arms | Orphans killed by pid; CSVs truncated to each arm's window (the logged minima were taken at arm end and are unchanged) |

- The foreign request was most likely another agent's production check through port 8001 (a 35-token
  "Reply with exactly: ok" request has the same size).

## 5. Production

- Every run's restore trap brought production back (`restore.log`: `production running`, post-check `up`): run 1 at
  17:09:51, run 2 at 17:23:51, the scope-killed T attempt at 17:29:09, run 3 at 17:33:55 (container started 17:32:38).
- At the end: container `white-whale`, image `white-whale:latest` (`c39f589`), `tools/ww status` health 200, a chat
  request answered `ok` (35 prompt tokens). `white-whale:latest` not moved, no pin changed.
- Production was already down under another agent's session when this session started.

## 6. Records

- GPU test `model::batch::tests::cuda_prompt_mirror_matches`: arms C / M / M verify / C on one model, 3 × 12,288 + 77
  tokens; tokens and KV / DSpark snapshots at 4 checkpoints identical; mirror arms 3 chunks, 60 boundaries, 54 pulls,
  6 re-syncs, 0 aborts; verify 186 comparisons, 0 mismatches; flag-off arms count nothing. Log:
  [out2/T.log](https://github.com/theogravity/white-whale/blob/experiment/prompt-mirror-h/benchmarks/results/agents/prompt-mirror-h-20261217/out2/T.log).
- Tables: [table.py](https://github.com/theogravity/white-whale/blob/experiment/prompt-mirror-h/benchmarks/results/agents/prompt-mirror-h-20261217/table.py); per-arm logs
  [run.log](https://github.com/theogravity/white-whale/blob/experiment/prompt-mirror-h/benchmarks/results/agents/prompt-mirror-h-20261217/run.log), [run2.log](https://github.com/theogravity/white-whale/blob/experiment/prompt-mirror-h/benchmarks/results/agents/prompt-mirror-h-20261217/run2.log).
- Not verified: per-phase VRAM peak of the replica; an nsys capture of the mirror's link time and peer side work;
  planning greedy timing with the mirror on (V ran with verify on).
