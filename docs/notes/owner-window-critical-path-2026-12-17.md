<!-- status: promoted
conclusion: Promoted 2026-12-19 (session prefill-round2-combo, image white-whale:d457236): WW_PROMPT_SYNC_DIET, WW_PROMPT_FUSE_CHAIN, WW_ROUTE_READ_SM and WW_HOT_BEFORE_COLD on together in production; cold TTFT 60k / 196k / 505k -10 / -10 / -14.3 % against the neighbouring control, every hash identical, decode flat. Earlier: Per-layer critical path of cold prompt chunks (capture P1, c39f589, 196k): the route read-back waits 1.6 ms behind the x push on the copy engine and the hot expert groups wait for the cold uploads; the peer starts its experts 4.7 ms after the top-k. Built (runtime, default off): WW_ROUTE_READ_SM, WW_HOT_BEFORE_COLD, runtime slice knobs. Measured so far: slices flat; both levers together -2.0 ms per layer and -3.3 % on one cold 196k prompt (capture NAB2); WW_ROUTE_READ_SM verify 0 mismatches, planning 61da3309f2d4. Per-lever cold bracket pending (session paused).
link: ../../benchmarks/reports/owner-window-critical-path-20261217.md
-->
# Owner window: the router round trip and the exchange pattern of prompt layers (2026-12-17)

> **GPU status (2026-12-17, [session report](../../benchmarks/reports/owner-window-critical-path-20261217.md)):**
> measurement pending. Slice counts flat (held sweep); `WW_ROUTE_READ_SM=1` + `WW_HOT_BEFORE_COLD=1` moved the peer's
> experts 0.9 ms earlier and the layer end 2.0 ms earlier (capture NAB2 against NAB / P1), one cold 196k prompt
> −3.3 %; the per-lever cold bracket was stopped by a usage pause before it ran.

Design study for whoever works on cold-prefill TTFT against vLLM (cmp-1214 at 225 W: 60k / 196k / 505k
4.57 / 14.71 / 39.59 s vs 3.88 / 12.89 / 36.06 s). Scope: the router round trip, the read-back and copy ordering
between the dense halves and the expert kernels, and the copy slice counts. Out of scope: the owner's elementwise
kernels (another agent fuses them) and device syncs / `cudaFree` (another agent).
Branch `experiment/owner-window-critical-path`; plan:
[owner-window-critical-path](../../benchmarks/harness/plans/owner-window-critical-path.md).

## 1. Inputs

- Capture P1: production `c39f589`, one cold ~196k prompt, 8 s window at +5 s, CUDA + NVTX (made by the cold-prefetch
  session, `docs/notes/cold-prefetch-copy-hide-2026-12-17.md` on branch `experiment/cold-prefetch-copy-hide`); 178 full layers matched (~9 chunks of
  20 owner layers). Not committed (it embeds the key).
- Tool: [`nsys_owner_window.py`](../../benchmarks/harness/analysis/nsys_owner_window.py) (per-layer anchors, medians);
  the gap census and the issue-time split below are one-off queries of the same capture
  (`benchmarks/results/agents/owner-window-critical-path-20261217/analysis/`).
- Earlier records: [prompt owner rebalance §2.1](prompt-owner-rebalance-2026-12-08.md), [copy hiding §2](prefill-copy-hiding-2026-12-08.md),
  the lanes report (`benchmarks/reports/prompt-lanes-threaded-20261217.md` on branch `experiment/prompt-lanes-threaded`), the device-built
  descriptors of 2026-11-29 ([static expert placement](static-expert-placement.md#device-built-descriptors-2026-11-29-late)).

## 2. Per-layer timeline (P1, median of 178 layers, ms; t = 0 at the end of `route_topk` on GPU 0)

| Event | Median | p10 – p90 |
|---|---:|---|
| Last attention-output half lands on GPU 0 (owner-only window starts) | −2.31 | −4.26 – −2.31 |
| x push 0→1 (125.8 MB) starts / ends | −0.72 / 1.62 | 1.57 – 1.75 (end) |
| Route read-back D2H (0.59 MB) starts / ends | 1.62 / 1.63 | 1.57 – 1.77 (start) |
| Host route wait returns | 1.64 | 1.59 – 1.77 |
| Shared expert on GPU 0 starts / ends | 1.65 / 4.44 | 4.37 – 4.55 (end) |
| Host issues GPU 0's first cold upload / first group (`ep_cold`) | 2.63 / 2.66 | 2.46 – 6.43 |
| Peer worker issues its first cold upload / cold group / hot group | 2.93 / 3.00 / 3.12 | 2.74 – 6.78 |
| GPU 0 first expert kernel (cold) / hot group | 4.87 / 5.17 | 4.42 – 9.42 |
| GPU 1 first expert kernel (cold) / hot group | 4.21 / 4.73 | 3.10 – 8.13 |
| GPU 0 last expert scatter / GPU 1 reduce starts | 14.62 / 16.61 | 11.6 – 18.4 / 13.3 – 20.0 |
| Last `finish_peer` slice on GPU 0 | 20.13 | 17.5 – 23.7 |

- GPU 0 idle between the top-k and its hot group: 2.20 ms; GPU 1 idle from the owner window's start to its first
  expert kernel: 6.61 ms. Peer MoE phase: 10.9 ms busy in a 12.4 ms span (compute-bound; its upload link is busy
  only 3.5 ms of it).
- The peer ends its experts 2.0 ms after GPU 0 (median), so the end of the MoE phase is the peer's: GPU 0's largest
  idle class is "after `recipe_scatter`, before `finish_peer`", 540 ms in 118 of 179 layers (4.6 ms each).

### 2.1 GPU idle census (whole capture, gaps > 20 µs between kernels)

| GPU | Gap (after → before) | Total ms | Count | Mean ms | What waits |
|---|---|---:|---:|---:|---|
| 0 | `recipe_scatter` → `finish_peer` | 540 | 118 | 4.58 | the peer's experts and collect |
| 0 | `route_topk` → shared expert | 300 | 179 | 1.68 | the read-back behind the x push |
| 0 | shared expert → first hot group | 204 | 100 | 2.04 | the hot group behind the cold join |
| 0 | `scatter_result_b16` → `transform_heads`, → `interleave` | 177 + 146 | 179 + 179 | 0.99 / 0.82 | owner tail and attention halves (out of scope) |
| 1 | `pack_bf16` → first expert group | 1,389 | 169 | 8.22 | the owner window, the router round trip, the cold-first join |
| 1 | `reduce_rows_h` → next attention | 1,030 | 170 | 6.06 | the owner's tail and next attention input (out of scope) |

## 3. What holds the peer's start (mechanisms)

1. **Read-back behind the push (H2).** The D2H is queued on GPU 0's legacy stream after `route_topk`, but it runs on
   the copy engine behind the 125.8 MB x push: starts 1 µs after the push ends in every layer (as r80 found). The
   shared expert is stream-ordered behind the D2H, so GPU 0 idles 1.6 ms; the host gets the routes 1.6 ms late.
2. **Host route processing (H1).** Routes → first group issued: 1.0 ms on the engine thread (routes, partition,
   placement capacity query with two `cudaMemGetInfo`, group lists); the peer worker starts 0.3 ms later.
3. **Cold-first join (found here).** `ds_recipe_group_cold` ends with the legacy stream waiting for the cold group, and
   `run_group` issues the cold group first. The hot group, though issued at 3.12 (peer) / 2.73 (GPU 0), runs after
   the cold uploads and cold kernels: peer 4.73, GPU 0 5.17. On GPU 0 its 0.2 MB descriptor H2D also waits 2.2 ms
   (median) behind the next group's 13.3 MB cold uploads on the copy engine. The two GPUs' hot groups are 70–80 % of
   their expert work.
4. **Eager router drain (H4).** `RouterDrain::arm` drops its guard at once (`then_some` builds it eagerly), so the host
   waits for the read-back before issuing the shared expert. On the GPU-router prompt branch the shared expert is
   queued behind the D2H on the same stream anyway, so the eager wait cannot change the GPU order; the host issues the
   shared expert (~60 µs) before its descriptor work. The lanes session's 0.9–3.1 % loss with the lazy variant is
   therefore not a GPU-order effect; the likeliest cause (not established) is that the host allocates the shared
   expert's pooled buffers while earlier kernels still hold them.

## 4. Bounds per layer (median; × 20 per 900 ms chunk)

| Hypothesis | Mechanism removed | GPU 0 idle removed | Peer start earlier | Bound per chunk |
|---|---|---:|---:|---:|
| H1 GPU descriptor build | host route processing (1.0 ms) | 0 | ≤ 1.0 ms, and 0 once the push is the floor (with H2 the host is done at ~1.2 ms, the push lands at 1.6 ms) | ≤ 20 ms (2.2 %) alone |
| H2 read-back off the copy engine | 1.6 ms D2H wait | 1.6 ms | ≤ 1.5 ms (to the push end) | ≤ 30 ms (3.3 %) |
| H2 + cold-first join | + the hot group's wait for cold uploads | + 0.7 ms (hot0 at the shared-expert end) | peer hot at the push end, ~1.7 ms: −3.0 ms | ≤ 60 ms (6.7 %) |
| H3 slice counts | per-copy overhead / engine switches of the exposed P2P | — | — | exposed P2P is 63 + 48 ms per chunk; a slice change moves a fraction of it (estimate ≤ 10 ms) |
| H4 lazy drain | ~60 µs of host issue on the route path | 0 | ≤ 0.06 ms | ≤ 1 ms; moot under H2 (the wait shrinks to ~0.05 ms) |

- The bounds assume the peer's 10.9 ms of expert compute and GPU 0's other idle stay as they are; the layer's end is
  the later of the two MoE ends plus the collect (~3.5 ms after the peer's reduce starts).
- H2 was half-measured before: `WW_PREFILL_COPY_HIDE=1` (push after the read-back, sliced) was flat in r80 and in the
  cold-prefetch session (X3: −0.2 / +1.0 %) because the push then started later and met the cold uploads on the
  copy engine. The built lever keeps the push where it is and takes the read-back off the copy engine.
- H1 is not built: under H2 its gain is ~0, and the existing `WW_GPU_PROMPT_DESC=1` (rounds c46-cold28–30, a wash
  then) lacks resident-first cold experts, so it would upload more.

## 5. Built levers (runtime, `/admin/flags`; unset = today's calls)

| Flag | What it does | Exact because |
|---|---|---|
| `WW_ROUTE_READ_SM=1` | The prompt route read-back (GPU-router branch) is a small kernel that stores the packed routes into the mapped pinned read-back buffer (`route_read_sm`, `ds_moe_router_start_sm`), then records the same event | the same 0.59 MB, byte for byte; `verify` compares each read with a copy-engine read of the device buffer (`/metrics` `route_read_sm_verified`, `_mismatches`) |
| `WW_HOT_BEFORE_COLD=1` | A group with hot and cold experts records the cold side stream's start event, queues the hot kernels, then the cold uploads and kernels (`ds_cold_mark_ready`, `ds_recipe_group_cold_marked`); the legacy stream joins the cold group after the hot kernels | every route writes its own output slot (`recipe_scatter` assigns, no accumulation); hot and cold use separate scratch; the cold kernels wait on what preceded the hot ones |
| `WW_WOB_SLICES`, `WW_COLLECT_SLICES`, `WW_ENGRAM_RETURN_SLICES` (1–8) | Now runtime-switchable (native force cells / an override cell), read per call / per layer's reduce | element-wise copies and per-token work over sub-ranges; `WW_WOB_SLICES` also changes the GEMM row count per slice (identity gate checks it) |

- Code: [src/owner_window.rs](../../src/owner_window.rs), `src/moe.rs` (`RouterRead::start_sm`, `run_cold` / `run_hot`),
  `native/moe.cu`, `native/recipe_prefill.cu`, `native/parallel_dense.cu`; unit test
  `owner_window_and_slice_flags_switch_at_runtime`.
- Not prefix-namespace flags: they move copies and queue order, not arithmetic (CONTRIBUTING, "Prefix-tier epoch");
  the identity gate checks that.

## Correction 2026-12-19: promoted

- Status open → promoted: the four prefill round-2 flags are production settings since 2026-12-19
  ([session prefill-round2-combo](../../benchmarks/reports/prefill-round2-combo-20261219.md); image `white-whale:d457236`).
- Per-lever verdicts: `WW_HOT_BEFORE_COLD` alone −2.2 to −6.2 %; `WW_ROUTE_READ_SM` alone flat (not faster than both controls), ~1.4 % inside the four once the sync diet removes the allocator churn. Both promoted with the other two.
