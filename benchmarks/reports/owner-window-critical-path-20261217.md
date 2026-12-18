# Session owner-window-critical-path: route read-back, hot-before-cold, slice counts (2026-12-17 18:09 – 20:16 PST)

GPU session for the owner-window levers of prompt layers. For whoever works on cold-prefill TTFT against vLLM. Design
and the per-layer critical path: [owner-window note](../../docs/notes/owner-window-critical-path-2026-12-17.md); plan:
[owner-window-critical-path](../harness/plans/owner-window-critical-path.md); raw data:
[results/agents/owner-window-critical-path-20261217/](../results/agents/owner-window-critical-path-20261217/).

Code: branch `experiment/owner-window-critical-path` from `main` `11c29c75`; image `white-whale:88a04fd` (`LATEST` not
set). Host: `power1_cap` 225000000, stock GPU clocks (max 3090 / 13365 MHz, 600 W), Xid 0 → 0 on every boot.

**Verdict: open, measurement pending.** The session was paused by the user before the per-lever cold bracket ran.

- **Slice counts (H3):** flat; production's 4 / 4 / 4 stays ([section 2](#2-held-sweep-run-1)).
- **`WW_ROUTE_READ_SM=1` + `WW_HOT_BEFORE_COLD=1` (H2 + the cold-first join):** layer end −2.0 ms, one cold 196k prompt
  14.89 → 14.39 s (−3.3 %) between two captures of the same image ([section 4](#4-captures-nab-control-and-nab2-levers-on)).
  Held engine: −1 to −5 % against the bracketing controls, inside the held spread.
- **Identity so far:** `WW_ROUTE_READ_SM=verify` on planning: 1,520 of 1,520 read-backs byte-identical, planning
  `61da3309f2d4`; NAB2's 196k text equals NAB's (content `fceeac4a0d97`). Not yet run: the cold-prompt hashes of each
  lever on cmp-1214's prompts.
- **Production:** restored by the harness after every run; `white-whale:latest` (`c39f589`) healthy at the end.

## 1. What ran

| Run | Arms | Result |
|---|---|---|
| 1 (key missing) | held sweep | refused prompts (no API key in the worktree); production restore failed (`~` in `WW_ENV_FILE`); restored by hand at 18:12, ~3 min down |
| 1 | held sweep, 17 runtime arms, 2 × 60k each | [section 2](#2-held-sweep-run-1) |
| 2 | NAB (n), C1, X, C2 | the candidate flags did not reach the cold boots (`override.yml` lacked the names): NAB and X are controls; X ran planning with `WW_ROUTE_READ_SM=verify` flipped at runtime |
| 3 | NAB2 (n, both levers) | then paused: the remaining arms were skipped (arm script swapped for a no-op between arms) |

## 2. Held sweep (run 1)

One boot, 5k warm-up, per arm a flag reset, the arm's flags and two cold ~60k prompts with fresh seeds (TTFT s):

| Arm | Flags | TTFT | Mean |
|---|---|---|---:|
| C1 | — | 4.635, 4.576 | 4.605 |
| WOB1 / WOB2 / WOB8 | `WW_WOB_SLICES` 1 / 2 / 8 | 4.754, 4.698 / 4.543, 4.545 / 4.542, 4.616 | 4.726 / 4.544 / 4.579 |
| C2 | — | 4.564, 4.573 | 4.569 |
| COL1 / COL2 / COL8 | `WW_COLLECT_SLICES` 1 / 2 / 8 | 4.629, 4.615 / 4.600, 4.608 / 4.667, 4.582 | 4.622 / 4.604 / 4.624 |
| C3 | — | 4.571, 4.622 | 4.596 |
| ENG1 / ENG8 | `WW_ENGRAM_RETURN_SLICES` 1 / 8 | 4.639, 4.605 / 4.643, 4.808 | 4.622 / 4.726 |
| A / B / AB | `WW_ROUTE_READ_SM=1` / `WW_HOT_BEFORE_COLD=1` / both | 4.595, 4.724 / 4.680, 4.534 / 4.633, 4.509 | 4.660 / 4.607 / 4.571 |
| C4 | — | 4.748, 4.688 | 4.718 |
| AB2 | both | 4.495, 4.436 | 4.465 |

- Control spread 4.569–4.718 s (3.3 %). No slice count beats its neighbouring controls by more than that; `WW_WOB_SLICES=1`
  is the only clear move (+3 %, slower).
- AB / AB2 are −0.6 % / −5.4 % against C3 / C4 (C4 is the slowest control); A and B alone are inside the spread.
- Counters: A 360 SM read-backs, B 2,547 hot-first groups, AV (both, `verify`) 360 / 360 verified, 0 mismatches.

## 3. Cold controls (run 2)

| Arm | 60k 602041 / 5817 | 196k 602042 / 5818 | 505k | Note |
|---|---|---|---:|---|
| C1 | 4.590 / 4.663 | 14.440 / 15.543 | — | |
| X (control) | 4.574 / 4.585 | 14.428 / 14.428 | 38.536 | planning with `verify`: `61da3309f2d4` |
| C2 | 4.593 / 4.561 | 14.457 / 14.474 | — | |

- Every content hash equals across the three arms and session cmp-1214's (`3fc17bbcefdd`, `c9381c90daa7`,
  `0875c8c13364`, `9cd7e4e2545f`; 505k `46cdedc48ca4`).
- Control spread without C1's 15.54 s outlier: 60k 4.56–4.66 s, 196k 14.43–14.47 s.

## 4. Captures: NAB (control) and NAB2 (levers on)

8 s nsys window from +5 s into one cold ~196k prompt (seed 700001), CUDA + NVTX; per layer, medians, ms after the
router top-k on GPU 0 (P1 = the production capture of session cold-prefetch-copy-hide):

| | P1 | NAB (control) | NAB2 (both levers) |
|---|---:|---:|---:|
| Route read-back ends (copy engine) | 1.63 | 1.62 | — (SM stores) |
| GPU 0 first expert kernel | 4.87 | 4.92 | 3.94 |
| Peer first expert kernel | 4.21 | 4.20 | 3.25 / 3.29 (hot) |
| Peer hot group: issued → runs | 3.12 → 4.73 | 3.04 → 4.90 | 1.45 → 3.30 |
| GPU 0 MoE end / peer reduce start | 14.62 / 16.61 | 14.79 / 16.61 | 13.32 / 14.40 |
| Last `finish_peer` (layer's MoE end) | 20.13 | 20.22 | 18.10 |
| TTFT of the captured prompt | — | 14.885 s | 14.392 s |

- The GPU 0 gap "top-k → shared expert" (300 ms per capture) is gone in NAB2; "shared expert → hot group" 204 → 185 ms.
- GPU 0 still waits for the peer's collect: 542 ms (111 layers, 4.9 ms each).
- The peer's hot group runs 1.8 ms after it is issued in NAB2: it waits for something other than the x push (lands at
  1.6 ms). Not located; the likeliest candidate is its descriptor H2D behind the peer's cold uploads on the copy
  engine (the GPU 0 mechanism of the note §3).

## 5. Not verified

- The per-lever cold bracket (cold-prompt hashes and TTFT of each lever against both neighbouring controls at 60k,
  196k, 505k); planning with `WW_HOT_BEFORE_COLD=1`.
- What holds the peer's hot group for 1.8 ms under the levers.

## 6. Deviations

| What | Effect |
|---|---|
| Run 1's first attempt: the worktree has no `deploy/.env`, and `WW_ENV_FILE` carried a literal `~` | no prompts ran; the restore trap's `tools/ww up` refused; production down 18:10:36 – ~18:12, restored by hand |
| Run 2: `WW_ROUTE_READ_SM` / `WW_HOT_BEFORE_COLD` missing from `benchmarks/harness/override.yml` | the "X" and "NAB" cold boots ran without the levers; used as controls. Fixed (`gen_override.py`) |
| GPU lock contention with two other agents' sessions | run 2 waited 18:19 – 19:37 |
| Usage pause during run 3 | NAB2 finished; the other arms were skipped, production restored by the run's trap (20:16) |
