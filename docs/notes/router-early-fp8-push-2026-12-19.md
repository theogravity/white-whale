<!-- status: promoted
conclusion: Promoted 2026-12-19 (white-whale:3688164): WW_X_PUSH_EARLY=2 is the production default. Measured 2026-12-19 (session router-early-fp8-push). The narrow x push is impossible bit-identically (the int8 step follows a per-expert sign/scale vector); the early router was already in place on candidate/prefill-round2; neither was built. Built instead: WW_X_PUSH_EARLY (runtime, default off). Mode 2 is bit-identical and -1.5 / -1.8 % at cold 196k, -2.1 % at 505k, flat at 60k against the four-lever controls; nsys: push end 2.56 -> 0.65 ms and the peer's experts 1.16 ms earlier per layer. Kept as a candidate for promotion; mode 1 not shown.
link: ../../benchmarks/reports/router-early-fp8-push-20261219.md
-->
# Router early, narrow x push: the owner window after round 2 (2026-12-19)

> **Correction (2026-12-19, later the same day):** `WW_X_PUSH_EARLY=2` was promoted to production (image
> `white-whale:3688164`, merged into `main`) under the net-benefit rule: a gain at 196k and 505k, flat at 60k
> ([ledger, promotion](../../benchmarks/experiment-ledger.md#open-items-2026-12-09)). The text below is unchanged.

> **GPU result (2026-12-19, [session report](../../benchmarks/reports/router-early-fp8-push-20261219.md)):**
> `WW_X_PUSH_EARLY=2` kept as a candidate for promotion. Identity holds; cold 196k −1.5 / −1.8 %, 505k −2.1 %, 60k flat.
> Mode 1 not shown. [Section 7](#7-results-2026-12-19).

Design study for whoever works on cold-prefill TTFT against vLLM. It covers the experiment "issue the prompt router
earlier, and push x to the peer in the form the expert kernels consume".

- Branch: `experiment/router-early-fp8-push`, from `candidate/prefill-round2`. That branch carries the round-2
  levers: sync diet, chain fusion F1–F3, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD`.
- Plan: [router-early-fp8-push](../../benchmarks/harness/plans/router-early-fp8-push.md).
- Sections 1–3 answer the two questions of the brief. Section 4 describes the lever built instead.

Inputs:

| Input | What it gives |
|---|---|
| [Owner-window note](owner-window-critical-path-2026-12-17.md) §2 (capture P1, production `c39f589`) | per-layer timeline: x push −0.72 → 1.62 ms around `route_topk`, 2.34 ms uncontended |
| [Owner-window report](../../benchmarks/reports/owner-window-critical-path-20261217.md) §4 and [NAB2-issue.txt](../../benchmarks/results/agents/owner-window-critical-path-20261217/analysis/NAB2-issue.txt) (capture NAB2, `WW_ROUTE_READ_SM=1` + `WW_HOT_BEFORE_COLD=1`) | push end 2.84 ms after top-k (median; p10 1.83); peer hot group issued 1.45, runs 3.30; first cold uploads issued 1.20 (GPU 0) / 1.57 (peer) |
| [Owner-chain-fusion note](owner-chain-fusion-2026-12-17.md) §1.1 | owner kernel sequence: `wo_b` slices, the expand, `prepare` (router input) 0.30 ms, router GEMM + top-k 0.14 ms |
| [Prompt-sync-diet report](../../benchmarks/reports/prompt-sync-diet-20261217.md) | host route wait 381 → 531 ms per chunk once the syncs were gone |

## 1. What the expert kernels do with x

The peer's prompt groups run the recipe's S8B path ([native/recipe_prefill.cu](../../native/recipe_prefill.cu)
`recipe_group`). Per route row:

| Step | Code | Input → output | Depends on |
|---|---|---|---|
| 1. Gather | `recipe_rows`, recipe_prefill.cu:54–62 (`to_half`, :49–50) | x row of the route's token → FP16 row (`__float2half_rn` of fp32 x, or the FP16 copy unchanged) | the token only |
| 2. Gate / up input | `k_gather_blk`, recipe `kernels/xmoe_do_i8/dof_gemm.cu`:727–751, via `had_in` :621–635 | FP16 row × `suh` of the route's expert (gate, then up), Hadamard-128, rounded to FP16 | **the expert and the projection** (`suh<I>(expert, Gate|Up)`, recipe_prefill.cu:28–30) |
| 3. Quantise | same kernel, :740–748 (`qstore128<true>`) | int8 per (row, 128-column slab), scale = slab absmax / 127 | the result of step 2 |

- The quantisation is deterministic and depends only on its inputs. But it runs after the per-expert sign/scale
  vector and the Hadamard, so a token's int8 rows differ for each of its experts and for gate versus up.
- The only form of x shared by all experts is the FP16 row of step 1. The push already sends exactly that
  (`WW_HALF_STAGE=1`; `Dispatch::x_half` in [src/moe.rs](../../src/moe.rs), "already rounded to half").
- **Verdict:** no narrower wire format is bit-identical. FP8 or int8 per token would round before the `suh` multiply
  and change the expert inputs. No lossy variant was built.

| Wire format per layer (12,288 rows) | Bytes | Identical |
|---|---:|---|
| FP16 x (today) | 125.8 MB | yes |
| FP8 / int8 per token + scales | ~64 MB | **no** (rounds before step 2) |
| Step-3 int8, gate + up, per peer route (~36,900 rows = 12,288 × 6 / 2) | ~389 MB with scales | yes, but 3.1× the bytes |

## 2. The early router on the candidate

Owner GPU order of a prompt layer on `candidate/prefill-round2` with every lever on (legacy stream unless noted):

1. `wo_b` result slices land; the fused expand runs once per slice (F1, F2). It writes x (fp32) and the FP16 copy.
2. `PeerWork::begin`, then the x push on the link's stage stream (`WW_EARLY_STAGE`, `WW_STAGE_STREAM`). It is
   ordered after the whole expand.
3. The router: `prepare` (x → BF16, 0.30 ms), gate GEMM + `route_topk` (0.14 ms), then the read-back kernel
   (`WW_ROUTE_READ_SM`). Owner-chain-fusion note §1.1 has the kernel times.
4. The shared expert, then the host's route wait, partition, descriptors and group launches.

- Nothing on the owner's legacy stream sits between the expand and the router:
  - F2 removed `f32_to_half`;
  - the push runs on its own stream;
  - the HC projection and `mix_update` (W4) run on the side stream.
- With SM stores the read-back no longer queues behind the push. The routes reach the host ~0.5 ms after the
  expand (estimate: 0.30 + 0.14 ms plus launch gaps).
- So the brief's lever is already in place: no step that delays the router can be moved. `WW_ROUTER_EARLY` was not
  built, and the plan has no XR arm.
- The 531 ms of route waits per chunk measure how far the host runs ahead of the GPU, not a GPU delay. The host
  waits because it arrives early.
- The route path is not critical either. In NAB2 the host issued the peer's hot group 1.45 ms after the top-k. The
  push ended at 2.84 ms. The hot kernel ran 0.45 ms later, at 3.30 ms.

### 2.1 What is critical: the push meets the cold uploads

| Capture | x push start → end (ms after top-k) | Duration | Peer hot kernel |
|---|---|---:|---:|
| P1 (production) | −0.72 → 1.62 | 2.34 | 4.73 |
| NAB2 (read-back SM, hot first) | −0.72 → 2.84 (median) | ~3.56 | 3.30 |

- In NAB2 the routes arrive early, so the cold expert uploads start at 1.20 / 1.57 ms, while the push is still
  running. Both flow into the peer GPU's PCIe link (push GPU 0 → 1, uploads host → GPU 1). The push stretches from
  2.34 to ~3.56 ms. The start of NAB2's push is taken from P1: both run the same order.
- The peer's hot group then waits for the push end. NAB2 put this wait down to "something other than the x push"
  because it compared with P1's 1.6 ms push end. The capture's own push end (2.84 ms) explains it.
- With the fused chain the router follows the expand by ~0.45 ms. Measured from the expand end E: push E → E + ~3.6,
  routes E + ~0.5, hot group issued E + ~1.9, peer hot kernel E + ~4.0. All estimates from NAB2 plus the fusion times.

## 3. Bytes per layer and ms per chunk (the two levers as briefed)

| Lever | Bytes per layer | Push time saved | Built |
|---|---|---|---|
| Narrow push | 125.8 → ~64 MB | ~1.2 ms per layer of link | no: not bit-identical (§1) |
| Early router | 0 | 0 (no step to move; route path not critical) | no (§2) |

## 4. Built instead: `WW_X_PUSH_EARLY` (the push per fused-expand slice)

The push carries the same bytes, but starts earlier. With F1 the expand runs once per landed `wo_b` result slice
(4 slices in production). The first three slices are written while the owner still waits for the last one. Their
FP16 rows can cross the link then. In that window the peer GPU's inbound link carries nothing: the `wo_b` results
flow the other way, and the cold uploads start only after the routes.

| Mode | What changes |
|---|---|
| `0` (default) | today: one `x_src_ready` event after the whole expand, then one 125.8 MB copy |
| `1` | the expand records an event after each slice (`ds_hc_expand_prepare_chain`, [native/residual.cu](../../native/residual.cu)); `ds_moe_peer_stage_chain` ([native/moe.cu](../../native/moe.cu)) copies slice k after event k, in row order on the stage stream; the peer waits for `x_staged` after the last slice |
| `2` | mode 1, and the stage stream waits for the previous link use's last reader of the landing buffer (`x_reads_done`, recorded by `ds_moe_peer_end`) instead of a fresh `x_free`. The fresh `x_free` also follows the peer's own `wo_b` GEMMs, queued since then |

- **Runtime flag.** `/admin/flags` changes it. The fused expand reads it once per prompt layer and records the
  events. The same layer's staging uses them only for exactly that FP16 buffer and row count
  (`owner_window::XSlices`). A refused shape returns −2 with nothing queued, and the unsliced copy runs
  (`/metrics x_push_early_declined`).
- **Inert unless** `WW_PROMPT_FUSE_CHAIN=1` ran the sliced FFN expand and `WW_EARLY_STAGE=1` (production) stages
  early. Decode, lanes, the two-chunk pipeline and the copy-hide path keep their copies.
- **Memory:** no buffer. Eight events per device and one per peer link. The VRAM floor cannot move.
- **Not a prefix-namespace flag:** it moves a copy, not arithmetic (CONTRIBUTING, "Prefix-tier epoch").

### 4.1 Identity argument (bit-identical by construction)

- The bytes are the same. Slice k copies rows [k·per, min(k·per + per, rows)) of the FP16 copy into the same
  offsets of the same landing buffer. The slices tile the rows exactly: CPU test `x_push_early_slices_partition_rows`
  checks every count 1–8 against the native mirror.
- Each source slice is final before its copy:
  - event k is recorded on the owner's legacy stream right after the kernel that writes rows of slice k;
  - no later owner kernel writes the FP16 copy (it is the layer's own pool buffer, as today).
- The peer reads nothing early. Its legacy stream waits for `x_staged`, recorded after the last slice, as today.
  Expert groups gather arbitrary rows, so no group starts on a prefix.
- **Earlier readers (mode 2).** Within one link use, only expert groups read `x_early`, through
  `ds_moe_peer_stage_bytes`, and every one of them is queued before that use's `ds_moe_peer_end`. That is where
  `x_reads_done` is recorded. Several events drop the record:
  - another staging (`ds_moe_peer_stage_early`, `_sliced`);
  - a growth that replaces the buffer;
  - a release.

  The next mode-2 staging then waits like mode 1.

### 4.2 Expected per-layer timeline (estimates; t = 0 at the end of the last expand slice E)

Assumptions:

- the expand slices end at E − 1.2, E − 0.8, E − 0.4 and E: one `wo_b` slice per ~0.4 ms (owner-chain-fusion
  note §1.1, A7);
- a slice copy takes 0.585 ms uncontended (2.34 / 4);
- the peer finishes its own `wo_b` GEMMs at ~E − 0.5.

| Event | Candidate (all four levers) | Mode 1 | Mode 2 |
|---|---:|---:|---:|
| Push starts | 0 | ~−0.5 (`x_free` after the peer's `wo_b` GEMMs) | ~−1.2 (slice 0 written) |
| Routes on the host (SM read-back) | ~+0.5 | same | same |
| Cold uploads start (GPU 0 / peer) | ~+1.65 / +2.0 | same | same |
| Push ends | ~+3.6 (contended) | ~+1.9 (~94 % done before the uploads) | ~+1.1 (before the uploads) |
| Host issues the peer's hot group | ~+1.9 | same | same |
| Peer hot kernel starts | ~+4.0 | ~+2.1–2.4 | ~+2.1 (the host route path is now the floor) |

- Peer start earlier by ~1.6–1.9 ms per layer. P1 → NAB2 moved the peer's hot kernel 1.43 ms and the layer end 2.0 ms
  earlier, for −3.3 % TTFT. That scales to **−15 to −35 ms per 12,288-row chunk (−2 to −4 % cold TTFT)** over the
  20 full-row layers. This is an estimate.
- Once the push ends first, the host route path (top-k → descriptors → issue, ~1.4 ms) is the floor. Only then
  would an earlier router pay. Candidates for that step:
  - the device-built descriptors (owner-window H1);
  - per-slice routing: run the gate GEMM per expand slice. It needs the gate projection's per-row bits to be
    independent of the row count; not checked.

### 4.3 Risks

| Risk | Effect | Check |
|---|---|---|
| The early slices share the root complex with the `wo_b` result pulls (the other direction) | the last `wo_b` slice lands later, so E moves | capture NX2: the last `wo_b` slice landing vs the control |
| Contention lower than assumed in production (NAB2 was one capture) | smaller gain | timed arms |
| A host that issues the staging after the GPU reached the expand (host not ahead) | the slices start at issue time: no loss, no gain | capture |
| Mode 2 ordering defect | the peer's landing overwritten while a previous group reads it | mock test `x-push-early` (event ordering, invalidation); GPU identity test (peer landing digest per layer) |

## 5. Tests and gates

| Test | Kind | What |
|---|---|---|
| `owner_window::tests::x_push_early_parse_is_strict`, `x_slices_record_and_match`, `x_push_early_slices_partition_rows` | CPU | parse; the slice record's validity and match; the row partition against the native mirror |
| `runtime_flags::tests::x_push_early_switches_at_runtime` (+ the registry's value list) | CPU | `/admin/flags` boundary, reset, refusal |
| `tests/moe_pressure.cu` `x-push-early` (`tests/run_moe_pressure.sh`) | CPU (mocked CUDA runtime) | each slice copy after its own writer and the landing's earlier readers; row order; one stage stream; the owner not held; the peer after the last slice; mode 2's early free, its invalidation; refusals; a failed slice drains; negative control (an early event lets a copy start too early) |
| `batch::tests::cuda_x_push_early_matches` | GPU, ignored | modes 0 / 1 / 2 / 0 after a discarded pass: peer landing digest after every layer's staging, h and x at every fused boundary, greedy tokens, KV + DSpark snapshots; counters |

Gates of the bracket: [plan §2](../../benchmarks/harness/plans/router-early-fp8-push.md#2-gates).

## 6. Not verified

- Every timing in §2.1 and §4.2 for the candidate configuration: NAB2 had no chain fusion; the fused positions are
  derived.
- The `wo_b` slice landing schedule (assumed even, ~0.4 ms apart).
- Whether the early slices slow the `wo_b` result pulls.
- That the expand's per-slice events fire in time: the host must lead the GPU at the FFN boundary, as P1 showed
  (5–25 ms).

## 7. Results (2026-12-19)

From the [session report](../../benchmarks/reports/router-early-fp8-push-20261219.md):

| Check | Estimate (§4.2) | Measured |
|---|---|---|
| Push start, ms after the top-k (mode 2) | ~1.2 ms before the expand end | −2.05 (control −0.80) |
| Push end, ms after the top-k | before the cold uploads | 0.65 (control 2.56) |
| Peer's first expert kernel | ~1.6–1.9 ms earlier | 1.16 ms earlier (2.73 → 1.57) |
| Last `wo_b` slice landing | risk: later | +0.06 ms |
| Cold TTFT | −2 to −4 % | 196k −1.5 / −1.8 %, 505k −2.1 %, 60k flat |

- Identity: the GPU test, the cold hashes and planning `61da3309f2d4` all pass.
- Mode 1 is flat. The likely cause (no mode-1 capture): its `x_free` waits for the peer's queued work, so the push starts near the expand end.
- The router top-k ends 0.8 ms after the expand, not the ~0.45 ms of §2. The peer now starts after the push ends.
  The host route path is the floor, so an earlier router or a GPU descriptor build is the next step.
