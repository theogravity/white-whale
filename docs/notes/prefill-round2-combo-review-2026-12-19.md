<!-- status: promoted
conclusion: Promoted 2026-12-19 (session prefill-round2-combo, image white-whale:d457236): WW_PROMPT_SYNC_DIET, WW_PROMPT_FUSE_CHAIN, WW_ROUTE_READ_SM and WW_HOT_BEFORE_COLD on together in production; cold TTFT 60k / 196k / 505k -10 / -10 / -14.3 % against the neighbouring control, every hash identical, decode flat. Earlier: Review of combining the three prefill round-2 levers (WW_PROMPT_SYNC_DIET, WW_PROMPT_FUSE_CHAIN, WW_ROUTE_READ_SM + WW_HOT_BEFORE_COLD; branches off main 11c29c75). No correctness hazard between them: every retirement happens after its last reader is enqueued, and the pool fences join every tracked stream. The fusion branch's 8x planning recoveries are one pooled-scratch retry per fused layer (457 of 469, all "evicted 0 slots"): the retained shared-expert output (retired_shared, rows x 5120 fp32 = 240 MiB at 12,288 rows) is still held when the next layer's shared() allocates the same size on GPU 1. Fix: drop retired_shared right after the attention-boundary expand flushed its finish slices. Merge items: FLAGS array length 110, regenerate CONFIGURATION.md, gen_override lists all four names, API.md lacks the fusion and owner-window /metrics fields. Identity of WW_HOT_BEFORE_COLD is not yet hash-gated.
link: ../../benchmarks/experiment-ledger.md
-->
# Review: combining the prefill round-2 levers (2026-12-19)

Read-only review for the merge of three branches into one candidate: interaction hazards, the identity argument and
the fusion branch's scratch-recovery jump. For the agent merging `candidate/prefill-round2` and for whoever runs its
GPU bracket. No GPU, harness or container was used; evidence is code on the pushed branches and their saved raw data.

| Branch | Lever | Head |
|---|---|---|
| `experiment/prompt-sync-diet` | `WW_PROMPT_SYNC_DIET=1` (per-layer pool fences, staged H2D, stream-ordered peer-index join and layer-20 hand-off, mirror headroom) | `f1e7594a` |
| `experiment/owner-chain-fusion` | `WW_PROMPT_FUSE_CHAIN=1` (F1–F3) | `f7a7eaf2` |
| `experiment/owner-window-critical-path` | `WW_ROUTE_READ_SM` (1 or `verify`), `WW_HOT_BEFORE_COLD=1`, runtime `WW_WOB_SLICES` / `WW_COLLECT_SLICES` / `WW_ENGRAM_RETURN_SLICES` | `6d8ddaf8` |

- All three branch from main `11c29c75`. File:line references name the branch; `main` means unchanged there.
- The branch notes and reports (`docs/notes/*-2026-12-17.md`, `benchmarks/reports/*-20261217.md`) exist only on the
  branches, so they are named here, not linked.

## Summary

| Item | Verdict | Severity | Fix |
|---|---|---|---|
| [A](#a-the-fusion-branchs-scratch-recovery-jump) fusion recoveries | One pooled-scratch retry per fused layer, caused by `retired_shared` | Medium (VRAM churn, +240 MiB on GPU 1) | Drop `retired_shared` after the attention-boundary flush |
| [B-i](#b-i-pool-fences-vs-the-slice-wise-finish-and-expand) fences vs slice-wise finish | No hazard | — | — |
| [B-ii](#b-ii-layer-20-hand-off-and-peer-index-join-vs-the-fused-boundaries) layer 20 and peer-index join | No hazard | — | — |
| [B-iii](#b-iii-ww_route_read_sm-vs-staged-h2d-and-the-router-wait) route read vs staged H2D | No hazard; `verify` re-adds a per-layer drain | Low | `verify` only in identity runs |
| [B-iv](#b-iv-ww_hot_before_cold-vs-the-cold-ring-and-the-fences) hot-before-cold vs ring, fences | No hazard | — | — |
| [B-v](#b-v-registrations-metrics-and-harness-names) registrations | Merge conflicts, two doc gaps | Low | Listed in B-v |
| [C](#c-identity-of-the-combination) identity | Holds by construction; `WW_HOT_BEFORE_COLD` not yet hash-gated | Medium (gate gap) | Gate every arm |
| [D](#d-what-the-gpu-bracket-must-watch) bracket watch list | — | — | Table in D |

## A. The fusion branch's scratch-recovery jump

### What the logs show

Source: `bracket/run3/X2.server.log.gz` (flag on) and `bracket/run2-flag-not-passed/X1.server.log.gz` (flag off),
under `benchmarks/results/agents/owner-chain-fusion-20261217/` on the fusion branch.

| | X2 (on) | X1 (off) |
|---|---:|---:|
| Recoveries (report §5) | 469 | 58 |
| Of them `pooled-scratch` | 457 | 39 |
| `pooled-scratch` recoveries that evicted expert slots | 0 | 6 |
| `MoE allocation OOM ... recovery=retry` lines | 12 | 25 |
| Bursts (recoveries less than 1 s apart) | 15 | 12 |
| `pooled-scratch` per burst | 36–40 in 11 bursts; 1, 1, 18, 22 in the others | 0–6 |

- Every X2 `pooled-scratch` line is `device=0` (GPU 1, the owner) with `evicted 0 slots`.
- The sizes are 240 MiB (182 of them) and 180–237 MiB: rows × 5120 × 4 bytes, so a full or shorter chunk's
  `[rows, DIM]` fp32 buffer (`DIM` = 5120, `src/model.rs:54`).
- A burst lasts 1.03–1.20 s with a median gap of 36–38 ms between lines: one chunk, one retry per layer cycle. With
  about 36 fused layers per chunk (layer 20, the Engram layers 1 and 14 and the last are not deferred), that is every fused layer.
- Flag off, the same chunks have 0–6 retries: the pool settles after the first layers.

### Where the retry comes from

- A pooled transient miss goes to `new_plain_scratch` (`src/runtime.rs:2770`, main). Production runs
  `WW_RESERVE_ON_FAIL=1` and the 240 MiB buffer is below the 256 MiB preflight size (`src/runtime.rs:1188–1191`), so
  the first `cudaMalloc` is tried bare.
- A refused `cudaMalloc` retries once with `ScratchAttempt::Reservation` (`src/runtime.rs:1219–1229`). That pass
  frees idle pool buffers first and evicts expert slots only if they are not enough (`src/moe.rs:1357–1376`).
- Any retry logs `scratch recovery: pooled-scratch` and counts in `scratch_recoveries` (`src/runtime.rs:2417–2421`).
  "evicted 0 slots" therefore means: the pool had a quarantined or wrong-size idle buffer, freed it and allocated
  the 240 MiB again.

### Why the flag causes it

- Flag on, a deferred BF16 finish reads the MoE's `shared_out`
  (`[rows, 5120]` fp32) after `forward` returns. `forward` parks it in `retired_shared`
  (fusion `src/moe.rs:10105–10107`) and drops it in the *next* layer's `forward`, after the router wait
  (fusion `src/moe.rs:9715`).
- The next layer's `shared()` allocates its own `[rows, 5120]` output before that drop (fusion
  `src/moe.rs:9660`, via `shared_experts.w2`, `src/moe.rs:8249–8257`). So one more 240 MiB buffer is live at
  every fused layer's allocation than flag off. The report's "+252 MB held on GPU 0" is this buffer.
- In planning the expert cache has grown into the free memory during decode. With one buffer more in the working set
  than the pool can hold, each layer's `shared()` misses, the `cudaMalloc` is refused and the reservation pass trades
  an idle buffer for it. Flag off, the working set fits after the first misses.
- The timed cold prompts had none of these (report §5: every X2 recovery is in planning). The cold boots start with
  free memory, so the extra buffer is simply allocated once.
- Candidates from the task, checked:

| Candidate | Finding |
|---|---|
| The fused expand needs a larger or differently shaped scratch | No. Its `input` and `h_inv` are the same sizes; the extra `half` (rows × 5120 × 2 bytes) only moves earlier from `forward` to the expand (fusion `src/residual.rs:820, 844`) |
| The slice-wise finish keeps buffers alive across the boundary | Yes: `retired_shared`, as above |
| `WW_PROMPT_BUFFER_RELEASE` frees something the fused path reallocates | No sign of it. The retries are per layer, not per chunk; the release frees chunk-level buffers between prompts |
| A counter now counts a benign retry | Partly: each one is a real refused `cudaMalloc` and a real free-and-allocate, not a recount |

### Cost

- Time: each retry is a refused `cudaMalloc`, idle frees (`WW_FREE_BATCH=1` polls their fence) and a 240 MiB
  `cudaMalloc`. Planning wall time and outputs were equal (375.8 s against 375.6 s, report §2), so the cost is below
  that run's resolution. The per-chunk cost is not measured.
- VRAM: +240 MiB on GPU 1 at every fused layer, at the point where GPU 1 is fullest (expert dispatch).

### Fix

- Release `retired_shared` as soon as no kernel can be enqueued on it: in `src/batch.rs` right after the
  attention-boundary expand and `flush_deferred_finish` (fusion `src/batch.rs:1133`), take it out of the device cache
  and drop it.
- That keeps the pool's rule ("no CUDA work is enqueued on a retired pointer after the owning Rust handle is
  released", `native/pool_lifetime.cuh:1–3`). The finish slices run on the owner's legacy stream, and every snapshot
  joins that stream (`native/pool_lifetime.cuh:65–85`).
- The buffer's lifetime then matches flag off (dropped within the layer that made it). Under `WW_PROMPT_SYNC_DIET`
  the next layer's fence covers it at once.
- Keep `retired_weighted` (fp32 `WW_DEFER_FINISH`) as it is; it is off in production.

### Measurement that settles it

One planning run per arm, outside a timed window:

- Arms: fusion only, and fusion with the fix.
- Settings: `WW_SCRATCH_RECOVERY_TRACE=1` (idle buffers and bytes, physical free, before and after each retry) and
  `WW_ALLOC_TRACE=1` (call-site histogram of fresh allocations).
- Expected without the fix: the 240 MiB call site is `shared` → `linear_dev`, once per fused layer.
- Expected with the fix: `pooled-scratch` retries per chunk back to 0–6, as in X1.

## B. Interaction hazards

### B-i. Pool fences vs the slice-wise finish and expand

Verdict: **no hazard.** `advance_now` only shortens the quarantine. A snapshot covers the work enqueued before it
(`src/scratch_epoch.rs:55`, sync-diet), and each buffer the fused kernels read is retired after its last reader is
enqueued:

| Buffer the fused kernels read | Retired when | Evidence |
|---|---|---|
| `shared_out`, `weighted`, peer `compact` (finish slices) | Next layer's `forward`, after the router wait; the slices are flushed in the same layer | fusion `src/moe.rs:9713–9715`, `10081`, `10105–10107`; `src/batch.rs:1133` |
| `y16` (finish output, expand input) | After the expand and the flush | fusion `src/batch.rs:1116, 1133` |
| `wo_b` halves (`parts`, `landing`) | Not pool memory: the link's persistent buffers; the next halves call waits for the owner's legacy stream first (`h_packed`) | fusion `native/parallel_dense.cu` (`TpDeferred`; `cudaStreamWaitEvent(l->owner.transfer, l->h_packed)`) |
| FP16 `half` | Held in `Runtime::fuse_x_half` until `forward` takes it; dropped there if the key misses | fusion `src/moe.rs:9408` |
| Attention output `y` | Not written under the deferral; flushed before any other reader | fusion `src/residual.rs:852`; `src/batch.rs:1014` |

- The fences join every tracked stream on both devices: legacy, peer transfer, cold and side streams
  (`ds_create_stream` registers them, `native/pool_lifetime.cuh:91–100`; production has `WW_FREE_ALL_DEVICES=1`).
- Error paths: `InterleaveGuard` and `DeferredFinishGuard` cancel without launching a kernel (fusion
  `src/prompt_fuse.rs`, `native/moe.cu` `ds_moe_deferred_cancel`).

### B-ii. Layer-20 hand-off and peer-index join vs the fused boundaries

Verdict: **no hazard.**

- The fusion never defers across layer 20: the attention-boundary deferral needs `next != 20` (fusion
  `src/batch.rs:1070`). At the top of layer 20 (sync-diet `src/batch.rs:857`, fence then hand-off) no deferral is
  pending, and `retired_shared` on GPU 1 was dropped in layer 19's `forward`.
- The stream-ordered hand-off (`ds_copy_peer_f32_async`, sync-diet `src/runtime.rs:2885`) reads `h` and `mix` behind
  an event of the source's legacy stream. The fused expand of layer 19 writes both on that stream, and the side-stream
  projection joins as before.
- The peer-index join (sync-diet `src/attention.rs`, `finish_with`) sits inside the attention, before its `wo_b`
  halves call. It only lets the host issue that call earlier. The fused expand waits on the call's own events
  (`hs_last`, `od[k]`), not on a host wait.
- `fuse_x_half` checks the device and address before use (fusion `src/moe.rs:9408`), so the owner change at layer 20
  cannot pick up a stale copy.

### B-iii. `WW_ROUTE_READ_SM` vs staged H2D and the router wait

Verdict: **no hazard; one rule for `verify`.**

- Separate pinned memory, separate lifetimes:
  - the route buffer is `RouterRead::host`, `cudaMallocHost`, regrown only after its `ready` event (owner-window
    `native/moe.cu:2913–2924`);
  - the staged slots are a per-device ring of `cudaHostAlloc(..., Portable)` slots, reused only after their copy's
    event (sync-diet `native/dense.cu:851–892`).
- The guarantee the fusion's drops rely on holds in SM mode. `scores()` waits on `ready`, which the SM path records on
  the legacy stream after its store kernel (owner-window `src/moe.rs` `RouterRead::scores`; `native/moe.cu:2913`).
- `RouterDrain::arm` returns `None` for prompt reads in both modes (`on_up` is 0: owner-window `src/moe.rs:1599, 1627`).
  The wait sync-diet exposed is `scores()` itself; `WW_ROUTE_READ_SM` shortens it by taking the read off the copy
  engine. This is the intended complement, not a conflict.
- `verify` adds `rt.to_host(&packed)`, a synchronous copy and a legacy-stream drain per layer (owner-window
  `src/moe.rs:9742`). It undoes part of the sync diet. Use it in identity runs only, never in a timed arm (Low).

### B-iv. `WW_HOT_BEFORE_COLD` vs the cold ring and the fences

Verdict: **no hazard.**

- Ring slots: the copy for a slot waits on that slot's `slot_free`, recorded on the cold stream after its kernels
  (owner-window `native/recipe_prefill.cu:466`). Issue order does not change that chain.
- Cold scratch: separate from the hot scratch. Growing it drains the cold stream first (`recipe_group_cold`).
- Join: the legacy stream still waits on the cold group's `done`, now after the hot kernels
  (owner-window `native/recipe_prefill.cu:470`). `run_cold` allocates no pooled transient between the hot issue and
  that join.
- Fences: the cold and copy streams are created through `ds_create_stream` (`native/recipe_prefill.cu:327–328`), so
  every snapshot joins them whatever the order.
- Performance note: with hot-first, a cold-scratch regrow (`ds_cold_scratch_prepare`: stream sync, `cudaFree`) now
  runs with the hot kernels in flight. It is rare: the first wide group of a prompt after `WW_PROMPT_BUFFER_RELEASE`,
  with no old buffer to free.

### B-v. Registrations, `/metrics` and harness names

No duplicate names. Items for the merge:

| Item | Detail | Fix |
|---|---|---|
| `FLAGS` array length | Each branch edits `[Flag; 103]` (to 104, 104, 108) in `src/runtime_flags.rs` | 103 + 1 + 1 + 5 = `[Flag; 110]` |
| `env_registry::FLAGS` / `BOOL01` | Four new names on shared sorted lines | Keep sorted; the registry tests check them against the toml |
| `gen_override.py` `EXTRA` | One long line, each branch adds its names | All four: `WW_PROMPT_SYNC_DIET`, `WW_PROMPT_FUSE_CHAIN`, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD`; regenerate `override.yml`. Both fusion and owner-window lost a run to a missing name |
| `CONFIGURATION.md` | All three regenerate it | Merge the toml, then `python3 tools/gen_configuration.py`; never hand-merge |
| `/metrics` shape | Sync diet: flat `prompt_sync_diet_*`; owner window: flat `route_read_sm*`, `hot_before_cold_groups`; fusion: nested object `prompt_fuse_chain` | No collision. Harness readers must use both shapes |
| `/metrics` presence | Fusion's block appears only after a fused layer ran; the other two while the flag is on | Arm checks read `/admin/flags`, not `/metrics` (fusion's `arm.sh` already does) |
| `API.md` | Documents `prompt_sync_diet_*` only | Add `prompt_fuse_chain.*` and `route_read_sm*` / `hot_before_cold_groups` |
| Runtime `WW_WOB_SLICES` | Owner window makes it runtime; the fusion's deferral needs `ns ≤ 8` and its gain needs more than one slice; its GPU test checks the environment value 4 | Do not flip slice counts in fusion arms; record them per arm |
| Prefix key | No branch bumps `PROMPT_PATH_EPOCH` or lists a flag in `PROMPT_NUMERICS_FLAGS` | Correct under [CONTRIBUTING](../../CONTRIBUTING.md#prefix-tier-epoch) only while the combined identity gate passes |

## C. Identity of the combination

No lever changes which arithmetic a value goes through. The order of every floating-point reduction is fixed per
element:

- **Sync diet:** no kernel change. The staged copies deliver the same bytes at the same stream position; the fences
  change only which addresses are reused.
- **Fusion:** the finish is per element. `finish_peer` sums the `top_k` slots in rank order `r = 0..top_k` with
  `__fadd_rn`, then adds `shared_out` and rounds to BF16 (fusion `native/moe.cu:3379–3400`).
  - Slicing by tokens computes each element once, with the same code.
  - The expand and prepare are row-local per slice.
  - The FP16 copy is `__float2half_rn` of the stored value, as `f32_to_half`.
- **Route read:** the same bytes, compared bit for bit in `verify` (1,520 of 1,520 in planning and 360 of 360 in the
  held sweep, owner-window report).
- **Hot before cold:** the same jobs go to the same kernels with the same CTA limits and their own scratch. Each route
  writes its own `weighted` row (`recipe_scatter`, `native/recipe_prefill.cu:74–78`). The cross-route sums happen
  later:
  - in `finish_peer`, in rank order;
  - in `ds_moe_peer_reduce`, in the host-built `offsets` / `ids` order from `remote` (`src/moe.rs`, `forward`).

  Group issue order reaches neither.
- **Fusion with hot before cold:** the deferred finish slices wait on the collect's `landed[k]` events, which follow
  the whole MoE group. Group order cannot change what a slice reads.
- **Caveat:** the recipe's down kernel `dof::k_d_out` accumulates with atomic adds (comment at
  `native/recipe_prefill.cu:74`; its source is outside `native/`).
  - Hot-first runs hot and cold kernels concurrently, which changes block scheduling.
  - Determinism then rests on the same property the existing two-run references rely on.
  - `WW_HOT_BEFORE_COLD` has no hash gate yet: the owner-window report lists planning and the cold prompts with it as
    not run. **The combined bracket must gate it.**

## D. What the GPU bracket must watch

Besides TTFT, per arm (counter names as each branch adds them to `/metrics`):

| Watch | Where | Expect |
|---|---|---|
| Identity | Planning `61da3309f2d4` (`WW_PREFIX_TURN_STEPS=0`), cold content hashes | Equal in every arm, including hot-before-cold alone |
| Flags reached the engine | `/admin/flags` per arm | All four names as planned (the override trap) |
| `scratch_recoveries`, `scratch_recovery_failures` | `/metrics` top level; plus `pooled-scratch` lines per chunk in the server log | Failures 0; with fusion and without the fix, about 36 per planning chunk, with the fix 0–6 |
| `prompt_sync_diet_pool_allocations` per `prompt_sync_diet_chunks` | `/metrics` | Not above sync diet alone (12.6 per chunk, sync-diet report §4) |
| `prompt_sync_diet_staged_waits`, `_host_waits_kept` | `/metrics` | 0 |
| `prompt_sync_diet_layer_fences`, `_peer_index_joins`, `_peer_moves`, `_mirror_allocs`, `_avoided_per_chunk` | `/metrics` | Close to sync diet alone (16.4 avoided per chunk) |
| `prompt_fuse_chain.ffn_layers`, `ffn_slices`, `half_reused`, `attn_layers` vs `ffn_declined`, `attn_declined` | `/metrics` | Same ratio as fusion alone |
| `route_read_sm`, `route_read_sm_verified`, `route_read_sm_mismatches` | `/metrics` | Mismatches 0; `verify` only outside timed arms |
| `hot_before_cold_groups` | `/metrics` | Non-zero on hot-first arms |
| VRAM floor per GPU | `*.vram.gz`, timed window and planning | Not below the single-lever arms; lowest seen: 24 MiB free on GPU 2 (fusion control C4), 234 MiB (sync diet round 1) |
| `MoE allocation OOM` retries | Server log | Not above controls |
| Xid count | Host | Unchanged; a new Xid stops the session |

## Correction 2026-12-19: promoted

- Status open → promoted: the four prefill round-2 flags are production settings since 2026-12-19
  ([session prefill-round2-combo](../../benchmarks/reports/prefill-round2-combo-20261219.md); image `white-whale:d457236`).
- Identity held on every arm, as section C argued (`WW_HOT_BEFORE_COLD` hash-gated: identical). The section A fix did not remove the planning recovery jump (264 with fusion against 45 flag off; `WW_ROUTE_READ_SM` alone 318), so `retired_shared` is not its only cause; no time cost. Open item in the ledger.
