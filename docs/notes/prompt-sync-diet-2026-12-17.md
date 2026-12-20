<!-- status: promoted
conclusion: Promoted 2026-12-19 (session prefill-round2-combo, image white-whale:d457236): WW_PROMPT_SYNC_DIET, WW_PROMPT_FUSE_CHAIN, WW_ROUTE_READ_SM and WW_HOT_BEFORE_COLD on together in production; cold TTFT 60k / 196k / 505k -10 / -10 / -14.3 % against the neighbouring control, every hash identical, decode flat. Earlier: Measured 2026-12-17 (session prompt-sync-diet): kept, candidate for promotion. WW_PROMPT_SYNC_DIET (runtime, default off) is bit-identical (GPU test, cold-prompt and planning hashes) and faster than both neighbouring controls at every size in two rounds: 60k -3.1 to -3.9 %, 196k -2.9 to -8.3 % (-2.2 to -3.4 % on the seed without the slow control prompt), 505k -4.7 %. Per 12,288-row chunk cudaFree 23 -> 3.5, cudaMalloc 22 -> 1, stream syncs and synchronous uploads 15 -> 0; most of the freed idle moves to the router read-back wait. Decode flat. Not merged.
link: ../../benchmarks/reports/prompt-sync-diet-20261217.md
-->
# Prompt sync diet (2026-12-17)

> **GPU result (2026-12-17, [session report](../../benchmarks/reports/prompt-sync-diet-20261217.md)):** kept, candidate
> for promotion. Identity holds; −3.1 to −3.9 % at 60k, −2.9 to −8.3 % at 196k, −4.7 % at 505k against both
> neighbouring controls; decode flat. Section 7.

Design study for the experiment "remove device-wide synchronisations and synchronous frees from the single-lane prompt
path". For whoever works on cold prefill (TTFT against vLLM). Branch `experiment/prompt-sync-diet` (from `main`
`11c29c75`); plan: [prompt-sync-diet](../../benchmarks/harness/plans/prompt-sync-diet.md). Sections 1–6 were written
before the GPU bracket; results go in section 7.

Background:

- vLLM leads cold single-prompt TTFT on the 1214 pack at the 225 W CPU cap: 60k / 196k / 505k 4.57 / 14.71 /
  39.59 s against 3.88 / 12.89 / 36.06 s ([BENCHMARKS.md](../../BENCHMARKS.md), session cmp-1214).
- Three levers that moved work or copies between the GPUs were rejected on 2026-12-17: the peer residual replica
  (prompt-mirror-h), threaded prompt lanes (prompt-lanes-threaded) and the cold-expert prefetch
  (cold-prefetch-copy-hide). Their reports live on their branches (`benchmarks/reports/*-20261217.md`).
- The cold-prefetch profile of one cold 196k prompt (production `c39f589`) found, per 12,288-row chunk: wall 900 ms,
  neither GPU busy 163 ms, of which 123 ms under a copy: ~40 ms with no kernel and no copy anywhere.
- The lanes session counted 231 `cudaFree` and 16 `cudaDeviceSynchronize` in 6 s of the single-lane control, and
  found that making the router read-back lazy (`WW_ROUTER_DRAIN_LAZY=1`) was 0.9–3.1 % slower: "the host then
  queues further ahead and the allocator churns more".

## 1. Census: the synchronising calls per chunk

Data and tools:

| Item | Value |
|---|---|
| Timing capture | `/tmp/ww-cpf/nsys/P1.sqlite` (session cold-prefetch step 1): production `c39f589`, cold `62000,602042` (195,738 tokens), 8 s from +5 s, `-t cuda,nvtx`, `WW_NVTX=1 WW_PREFILL_TIMING=1`; 8 full chunks (positions 73,728–159,744), mean wall 899.8 ms |
| Call-site capture | step 1 of the plan, A1: same image, prompt and window, plus `--cudabacktrace=memory:20000,sync:20000` (backtraces of memory and sync calls over 20 µs); 6 full chunks; host timings slowed by the backtraces, counts and callers only |
| Census | `benchmarks/harness/analysis/nsys_sync_census.py` (header: definitions); outputs `census/P1-sync.txt`, `census/A1-sync.txt` in the [raw data](../../benchmarks/results/agents/prompt-sync-diet-20261217/) |
| Callers | `benchmarks/harness/analysis/nsys_callchains_v0.py` on A1: `census/A1-callchains.txt` |
| GPU idle | a partition of each GPU's idle time (no kernel, copy or memset) inside the chunks: each idle instant is charged once, to the engine-thread call in progress, or to the sync call that returned less than 1 ms before (the launch latency after the wait). `both` = neither GPU busy |

### 1.1 Ranked table (P1, per full chunk, layers 0–19 unless stated)

GPU 0 owns layers 0–19 (head-parallel attention with GPU 1 as the peer); layer 20 runs on GPU 1 after the hand-off.
Idle columns in ms per chunk; device idle in total: GPU 0 173.5 ms, GPU 1 275.7 ms.

| # | Call | Per chunk | Host ms | Idle GPU 0 / GPU 1 / both | Caller (A1 backtraces) | Verdict |
|---:|---|---:|---:|---|---|---|
| 1 | `cudaEventSynchronize` | 20 | 381.3 | 56.7 / 134.1 / 1.4 | `RouterDrain::arm` / `RouterRead` in `moe::forward`: the host waits for each layer's routes | keep ([6.1](#61-kept)) |
| 2 | `cudaFree` | 23 | 89.0 | 32.3 / 34.7 / 11.7 | 45 of 102 in A1 from the deferred-free collect inside `ds_alloc_f32` (`Runtime::new_plain_scratch` ← `buffer`), 29 from `Dev::drop` → `ds_free`, the rest pool reclaim, peer-index stage regrow, cold scratch | remove (A) |
| 3 | `cudaMalloc` | 22.4 | 19.0 | 14.7 / 16.5 / 13.1 | `Runtime::new_plain_scratch`: transient-pool misses in `moe::forward`, `residual::expand_prepare_to`, the head-parallel projections, `device_select` | remove (A) |
| 4 | `cudaMemcpy` H2D | 3 | 24.1 | 11.3 / 7.9 / 0.3 | `attention::append_resident_at` → `Runtime::to_device`: rotary table of the compressed rows | remove (B) |
| 5 | `cudaEventSynchronize` | 169 | 165.5 | 2.2 / 10.6 / 0.4 | `recipe_group` `upload_descriptors`: the descriptor staging ring | keep ([6.1](#61-kept)) |
| 6 | `cudaStreamSynchronize` | 2 | 12.8 | 2.4 / 10.4 / 0.1 | `ds_copy_peer_f32` (`move_activation`, layer-20 hand-off of h and mix) | remove (D) |
| 7 | `cudaMemcpy` H2D | 4 | 10.0 | 9.7 / 8.4 / 4.8 | `attention::device_freqs` → `ds4_attn_upload`: the chunk's rotary tables on both GPUs | remove (B) |
| 8 | `cudaMemcpy` H2D | 2 | 6.6 | 1.4 / 8.1 / 0.2 | `EngramRows::apply` → `ds_engram_unpack` (layers 1 and 14) | remove (B) |
| 9 | `cudaStreamSynchronize` | 3 | 29.7 | 7.5 / 0.8 / 0.1 | `ds4_index_peer_finish` (`device_select_ptr`, the dense index layers 2 / 8 / 14) | remove (C) |
| 10 | `cudaMemcpy` H2D | 1 | 4.4 | 0.05 / 6.4 / 0.05 | `residual::initial_mix` → `to_device` (before layer 0) | remove (B) |
| 11 | `cudaMemGetInfo` | 52.8 | 3.2 | 1.1 / 6.3 / 0.9 | expert-cache capacity and reservation probes | not a sync; falls with A |
| 12 | `cudaDeviceSynchronize` | 0.5 | 5.4 | 0.4 / 2.1 / 0.0 | scratch preflight `ds_slot_pool_release` (a new plain scratch of ≥ 64 MiB) | remove (A: falls with the misses) |
| 13 | `cudaEventSynchronize` | 43.5 | 0.1 | 0.2 / 12.5 / 0.1 | short waits in the MoE (already complete when called) | keep |
| — | peer workers: `cudaEventSynchronize` | 188 | 163.1 | (on the workers' threads) | per-layer MoE peer-group threads, `upload_descriptors` | keep ([6.1](#61-kept)) |

- No `cudaMemcpyPeer` wait of note (2 per chunk, 0.02 ms), no `cudaHostRegister`, `cudaFuncSetAttribute` or module
  load inside the chunks.
- Layer 20 (the rest of the chunk): 7 `cudaMemGetInfo`, 3 `cudaMalloc`, 2.5 router read-backs; 1.4–1.9 ms idle per GPU.

### 1.2 Neither GPU busy, no copy: 36.5 ms per chunk

| Host activity in those gaps | ms per chunk |
|---|---:|
| `cudaMalloc` | 13.5 |
| host code (no CUDA call) | 11.2 |
| `cudaFree` | 8.3 |
| `cudaMemGetInfo` | 1.1 |
| other calls | 2.4 |

- Per layer: 0.5–4.7 ms; the largest are layer 19 (4.7 ms: the layer-20 hand-off and its frees), layers 0 / 13 / 2
  (3.6 / 3.6 / 3.4 ms: chunk set-up, the Engram layers' allocations, the first index layer).
- The allocator owns 22 of the 36.5 ms. Host code is the rest: the engine thread computing between two launches
  while both queues are empty.

## 2. Why the pool misses

- The transient pool (`WW_TRANSIENT_POOL_MIB=12288`) reissues a returned buffer only after a fence that covers its
  last use on every registered stream of both GPUs (`scratch_epoch::Epoch`, `ds_scratch_snapshot`; on since
  `WW_FREE_ALL_DEVICES=1`).
- The fence is lazy: a snapshot is taken only after 16 returns or 8 misses with a fitting quarantined buffer, and it
  covers the work issued *at the snapshot*. A prompt layer returns a handful of large buffers, so a snapshot comes
  every few layers and completes a layer later.
- So the next layers miss and allocate (`cudaMalloc`, a reservation that can evict expert slots, a large-scratch
  preflight with a device sync), the expert cache's capacity checks then reclaim idle buffers, and their deferred
  frees run as device-synchronising `cudaFree` calls at the next allocation (`collect_deferred` in `ds_alloc_f32`).
- This also explains the lazy router drain: a host that runs further ahead lengthens the quarantine and adds misses.

## 3. The levers (`WW_PROMPT_SYNC_DIET=1`)

All four are bit-exact by construction: the same kernels read the same bytes in the same stream order; only host
waits, copy staging and which pooled buffer a transient gets change.

| Lever | Change | Sites | Why it is exact |
|---|---|---|---|
| A: per-layer pool fences | at the top of each prompt layer, every pool publishes a completed fence and fences its returns at once (`Epoch::advance_now`, `Runtime::prompt_layer_fence`) | `Model::forward_layers` | same fence, taken earlier: a buffer is still reissued only after its last use on every registered stream completed. The pool already reissues buffers today; A changes which buffer a transient gets and when, not what is computed |
| B: staged uploads | the host copies the data into a pinned slot, the copy runs on the legacy stream (`ds_staged_h2d`), the slot is reused after its event | `append_resident_at`, `device_freqs`, `initial_mix`, `EngramRows::apply` | same bytes at the same position of the legacy stream as the synchronous copy; every reader is on that stream (below) |
| C: peer-index join | an event on the peer's stream after its tiles; the owner's legacy stream waits for it (`ds4_index_peer_finish_async`) | `device_select_ptr` | every later owner kernel (the picks' readers, the next writers of what the peer read) runs after the tiles |
| D: layer-20 hand-off | `ds_copy_peer_f32_async`: the destination's legacy stream waits for an event of the source's, then `cudaMemcpyPeerAsync` (the decode hand-off's path, `WW_DECODE_PEER_MOVE`) | `Runtime::move_activation` | same copy, same stream position on the destination |

Readers audited for B (the synchronous copy also protected readers on other streams by returning only after the copy):

| Upload | Readers |
|---|---|
| compressed-row rotary table (`append_resident_at`) | the two `ds4_attn_transform` launches right after it, legacy stream |
| chunk rotary table (`device_freqs`, per GPU) | the query rotations of that GPU's layers, legacy stream; the previous chunk's rotations precede the copy on the same stream |
| initial mix | the residual kernels on the legacy stream (the side-stream tails of `WW_PROMPT_PEER_WORK` start after `prepare`, and the flag is off in production) |
| Engram records | the unpack kernel right after it, legacy stream |

C and D drop a host wait that also protected buffers the peer reads. They run only with the allocator's all-stream
lifetime fences (`WW_FREE_ALL_DEVICES=1` or `WW_ASYNC_TRANSIENTS=1`; production has the first): then a pooled
buffer is reissued, and a deferred free released, only after both GPUs' legacy streams passed it, and a plain
`cudaFree` on the owner waits for the owner's stream, which waits for the peer's event. Without the fences both
sites keep the host wait (counted as `host_waits_kept`).

## 4. Flag, counters and tests

| Item | Value |
|---|---|
| Flag | `WW_PROMPT_SYNC_DIET=0|1`, default off, runtime-switchable (`/admin/flags`, not idle-only): read once per prompt chunk into `Runtime::sync_diet` (single item, `target_prefill`); decode, batched steps and the prompt lanes never see it |
| Off | exactly today's calls (the readers branch on `rt.sync_diet` only) |
| Prefix tier | not a prompt-numerics flag: no `PROMPT_PATH_EPOCH` bump (bit-identical by construction; to be confirmed by the identity gate) |
| `/metrics` | `prompt_sync_diet_*`: chunks, layer fences, pool allocations, staged uploads / waits / slots, peer-index joins, peer moves, host waits kept, `avoided_per_chunk` (staged uploads + joins + moves per chunk; the allocator calls avoided by A show as fewer pool allocations) |
| CPU tests | `scratch_epoch` (`advance_now`: one fence per layer, no coalescing, errors publish nothing), `sync_diet` (parse, chunk rule, counters), `runtime_flags` (runtime switch and reset) |
| GPU test | `cuda_prompt_sync_diet_matches` (`#[ignore]`): off / on / off on one model, tokens and KV snapshots identical, counters > 0 only when on |

## 5. Expected effect (estimate)

- Upper bound from the census: A removes ~47 / 51 ms of idle per chunk on GPU 0 / 1 (rows 2, 3, 11, 12), B ~22 / 31
  ms (rows 4, 7, 8, 10), C and D ~10 / 11 ms. That is ~9 % of GPU 0's 900 ms chunk.
- Idle removed is not wall time removed: GPU 0 still waits for GPU 1's peer work and for the router read-back. The
  bracket decides; the gate is ≥ 4 % lower TTFT at 60k and 196k.
- Memory: A keeps about two layers of prompt transients pooled instead of allocating new ones, which should lower the
  VRAM peak; B adds up to 16 pinned host slots per GPU (the largest upload is the Engram records, ~42 MB).

## 6. Not attempted

### 6.1 Kept

- **Router read-back** (row 1): the host builds each layer's expert groups from the routes, so it must wait for them.
  The lazy variant (shared expert issued before the wait) was measured slower by the lanes session; with A the reason
  it gave (allocator churn) may change, so it is a follow-up, not part of this flag.
- **Descriptor staging** (row 5 and the peer workers): a two-stage ring per expert group; eight stages measured no gain
  (lanes session §7).

### 6.2 Out of scope

- The prompt lanes and the two-chunk pipeline (`forward_layers_lanes`, `forward_layers_two_chunks`).
- Decode steps (the decode arena already avoids the pool there).

## 7. Results

Session [prompt-sync-diet](../../benchmarks/reports/prompt-sync-diet-20261217.md), two rounds (C / X / C each; round 2
adds lever E, below, and a 505k control).

| Round | 60k X vs controls | 196k X vs controls | 505k | Identity |
|---|---|---|---|---|
| 1 (A–D) | 4.44 vs 4.60 / 4.58 s | 14.03 vs 14.45 / 15.09 s | 37.25 s | GPU test, hashes, planning `61da3309f2d4` |
| 2 (A–E) | 4.43 vs 4.57 / 4.61 s | 13.90 vs 15.15 / 14.65 s | 37.14 vs 38.98 s | the same |

| Per full chunk, layers 0–19 (nsys) | Production | Round 1 | Round 2 |
|---|---:|---:|---:|
| `cudaFree` / `cudaMalloc` | 23.0 / 22.4 | 5.9 / 3.75 | 3.5 / 1.0 |
| Stream syncs, synchronous uploads, device syncs | 5 / 10 / 0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| Neither GPU busy, no copy | 36.5 ms | 5.8 ms | 5.6 ms |
| Router read-back waits | 381 ms | 507 ms | 531 ms |
| Chunk wall | 900 ms | 866 ms | 865 ms |

- Lever E (added in round 2): the peer-index key mirror on the peer GPU grows with headroom (`mirror_target`: up to
  1.5 × its need, at most a third of the 256 MiB budget's slack) instead of a free and an allocation, each a device
  sync of the peer, at almost every chunk. Frees 5.9 → 3.5 per chunk; its own TTFT effect is inside the noise.
- §5's estimate held for the idle (GPU 0 −38 ms per chunk) but not for the wall: about two thirds of the removed idle
  became longer waits for the routes, which the host now reaches earlier. That wait is the next lever (§6.1).
- Decode: planning greedy and a warm C1 bracket flat; decode VRAM floor unchanged. The prompt-phase floor fell on
  one GPU per round (no failed allocation).

## Correction 2026-12-19: promoted

- Status measured → promoted: the four prefill round-2 flags are production settings since 2026-12-19
  ([session prefill-round2-combo](../../benchmarks/reports/prefill-round2-combo-20261219.md); image `white-whale:d457236`).
- In the bracket, sync diet + fusion (XB) were −6 % at 60k and 196k; with the two owner-window levers (XA) −10 / −10 / −14.3 % at 60k / 196k / 505k.
