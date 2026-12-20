<!-- status: rejected
conclusion: Status 2026-12-20: rejected, not merged; the layer-3 divergence finding stands, its fix (per-lane indexer picks) stays on the branch. Prompt lanes stage 2 (lane B on its own host thread; two consecutive chunks of one session) is bit identical but not faster: pair / serial 1.010-1.059 (gate 0.85), cold TTFT +0.3 to +5.1 %. The lanes' kernels share a GPU 1-2 % of the time: allocator churn with device-wide syncs and per-layer cross-lane fences serialise them. The 2026-11-30 WW_PIPELINE_PREFILL divergence is located and fixed (shared indexer picks). Default-off code kept.
link: ../../benchmarks/reports/prompt-lanes-threaded-20261217.md
-->
# Prompt lanes stage 2: threaded issue and same-session pairs (2026-12-17)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/prompt-lanes-threaded` (not merged).

> **GPU result (2026-12-17, [report](../../benchmarks/reports/prompt-lanes-threaded-20261217.md)):** identity holds
> (GPU tests, cold prompts up to 505k, planning task hashes); pair / serial 1.010–1.059 against the 0.85 gate; cold
> TTFT +0.3 to +5.1 % against the same image with the flags off; rejected. Sections 8–9 below.

Design of the `prompt-lanes-threaded` experiment (branch `experiment/prompt-lanes-threaded`), for whoever reviews
or runs it. Written before the GPU session; results go into a dated section at the end and the session report
(`benchmarks/reports/prompt-lanes-threaded-20261217.md`).

Prior art: [prompt lanes stage 1](prompt-lanes-2026-12-08.md) (`WW_PROMPT_LANES=2`), the
[interleave design and simulation](prefill-interleave-2026-12-08.md), the
[two-chunk pipeline](context-parallel-attention.md#two-chunk-pipelining-tried-2026-11-30-0110)
(`WW_PIPELINE_PREFILL=1`), the [r80 report](../../benchmarks/reports/r80-prefill-round-20261208.md) §2 and §4.

## 1. Summary

| Change | Flag | What it does |
|---|---|---|
| (a) threaded issue | `WW_PROMPT_LANES_THREADED=1` | Lane B runs on its own host thread. One issue baton serialises the engine; a lane hands it over while it waits for its router read-back and between halves, so one lane's host wait no longer stalls the other lane's issue |
| (b) same-session pairs | `WW_PROMPT_LANES_SAME_SESSION=1` | A prompt step carries two consecutive chunks of one session (the `WW_PIPELINE_PREFILL` step rule); they run as lanes A and B on the lane streams, B one attention half behind A |
| divergence fix | (part of b) | Lane B's indexer picks, rotary table and peer flash pages live in a second, swapped set in `AttentionState` |

- Both flags need a boot with `WW_PROMPT_LANES=2` (lane B's streams and objects are created at boot). Both are
  runtime-switchable; unset is exactly today's path.
- Why both: the r80 go-on failed on host coupling (one thread, lanes alternate), and stage 1 never helps a single
  prompt (it pairs chunks of two different sessions). The cold single-prompt TTFT is where vLLM leads
  ([BENCHMARKS.md](../../BENCHMARKS.md): 60k / 196k / 505k 4.57 / 14.71 / 39.59 s against 3.88 / 12.89 / 36.06 s).

## 2. The same-prompt divergence of 2026-11-30

### 2.1 What was seen

- `WW_PIPELINE_PREFILL=1` (`forward_layers_two_chunks`, `src/batch.rs`) issues per layer L: A attention, B attention,
  A MoE, B MoE, all on the legacy stream ([ledger](../../benchmarks/experiment-ledger.md), "Two-chunk prompt
  pipelining").
- Per-lane traces: identical for layers 0–2 of the first paired chunk, then lane A's layer-3 attention differs (sums
  −2.10e4 against −2.24e4).
- The 2026-11-30 hypothesis named a shared CSA compressor pending row. It does not fit: chunks are 8192 or 12288 rows
  (even), so the ratio-2 compressor never carries a pending row across the A/B boundary.

### 2.2 Located (code reading, GPU check pending)

The indexer runs only at the source owner layers and its result is reused by the group's other layers:

| Layers | Compressed source (`source()`, `src/attention.rs`) | Indexer (`select`) runs at |
|---|---|---|
| 2–7 | owner 2, ratio 2 | 2 |
| 8–13 | owner 8, ratio 2 | 8 |
| 14–19 | owner 14, ratio 2 | 14 |
| 20–39 | owner 20, ratio 1 | 20, 24, 28, 32, 36 |

- `select` writes per-session fields of `AttentionState`: `picks` (one device buffer per GPU), `width`, `selected`,
  `blocks`, `device_blocks`. Layers 3–7 read them (`forward_group`: `select` only when
  `layer == owner || [24, 28, 32, 36]`).
- In the two-chunk order, B's layer-2 attention runs between A's layer 2 and A's layer 3. It overwrites the picks with
  B's rows, so A's layer 3 attends with B's selection. B's own layers 3–7 read B's picks and stay correct.
- This predicts exactly the observation: layers 0–2 identical, A's layer 3 first to differ.
- Two more per-session caches break under interleaving, but only cost time on one in-order stream:

| Field | Under interleaving | On one stream | On two lane streams |
|---|---|---|---|
| `picks`, `width`, `selected`, `blocks`, `device_blocks` | overwritten by the other chunk | **wrong result** | wrong result and a write race |
| `freqs` (rotary table per device, tagged with `pos, n`) | rewritten for the other chunk's rows | recomputed (correct, slower) | in-place rewrite races with the other lane's readers |
| `peer_pages` (peer copy of a source's flash pages) | A sees more rows than its own (`p.rows > compressed`) | dropped and re-copied in full each layer (correct, much slower) | same, plus frees under the other lane |

- Per-layer state is not affected: each layer's window ring and the compressed source rows are written once per chunk
  at that layer; A's layer L always precedes B's layer L, as in serial order.

### 2.3 How it is verified

1. CPU: a unit test that drives `select`'s bookkeeping through the swap (lane B's set is separate, swapping twice
   restores lane A's).
2. GPU test `cuda_pipeline_prefill_selection` (ignored): one prompt, serial against `WW_PIPELINE_PREFILL` with the old
   shared picks (test hook) and with the per-lane set. Expected: shared differs, per-lane is bit identical (KV
   snapshots at every checkpoint, first token).
3. Activation traces (`WW_ACT_TRACE=1`) of the same arms: the first differing label must be `A attention layer 3`
   with shared picks, none with per-lane picks.

## 3. Change (b): two consecutive chunks of one session

### 3.1 Scheduling

- The step rule's `pipeline` input (`plan_step`, `src/model.rs`) becomes `WW_PIPELINE_PREFILL || same-session lanes`.
  A step then carries `2 × chunk` rows when both chunks are full, between the same store points, not observed by the
  drafter and not an interruptible turn. Chunk boundaries are the serial ones (prefix-grid restore points stay valid).
- Chunk A gets `skip_decoder = true`, as its serial run does (`skip_replay_chunk`: the next chunk follows with
  ≥ 128 rows). Chunk B gets the step's own decision (128-row decoder tail before a store point).
- Store points cut steps, so a prefix store never falls inside a pair; it runs in `prefill_prepare` before it.
- Pairs per prompt (checkpoints at chunk × 2^k, `last_compute`, `last_prefix`; chunk 12288; the cold-prompt
  fixtures of session cmp-1214, seed set a; checked by `same_session_double_steps_split_into_the_serial_chunks`):

| Prompt (tokens) | Full chunks | Paired | Pairs |
|---|---:|---:|---:|
| 60k (60,050) | 4 | 2 | 1 (24,576–49,152) |
| 196k (195,738) | 15 | 12 | 6 |
| 505k (504,976) | 41 | 38 | 19 |

- In a step with several prefilling sessions, a same-session double is never paired across sessions (its rows would
  change GEMM shapes); it runs as its own pair.

### 3.2 Per-layer dependency graph

Same lanes as stage 1 (lane streams, swapped lane resources, publish fences, fenced slot frees, lane tags, legacy
barrier). New for one session:

| Edge | Kind | Why |
|---|---|---|
| A.attn(L) → B.attn(L) | GPU: B's streams wait for A's marks on both GPUs (`ds_prompt_lanes_publish`); host: B issues attn(L) only after A issued it | B attends to A's rows: layer L's window ring, and at owner layers A's compressed rows and index keys (and the peer mirrors of both) |
| B.attn(L) → A.attn(L+1) | GPU fence + host order, as above | Alternating attention halves keep every shared buffer (source growth, peer mirrors, peer-index cache) in one total order. Costs no overlap: one lane's attention still runs beside the other lane's MoE |
| lane picks, `freqs`, `peer_pages` | per lane (swapped around lane B's attention half) | §2.2 |
| layer 20 onward | serial after the join, A then B | as stage 1 |

```
GPU 0 (owner)  A.attn(L) | A.owner+experts(L) .................. | A.attn(L+1) | A.experts(L+1)
                         | B.attn(L) (waits A.attn(L))  | B.owner+experts(L) | B.attn(L+1) ...
GPU 1 (peer)   A heads   | A experts | B heads | B experts | A heads ...
```

### 3.3 Exactness argument

- Each chunk runs stage 1's lane body (`lane_attention`, `lane_moe`, `lane_tail`): `forward_layers`' calls with the
  same arguments, shapes and order; stage 1 showed it bit identical to the serial path (r80 §2).
- What a chunk reads from the session state is what serial order gives it: A's layer L reads state written by chunks
  before A (serial: same); B's layer L reads A's layer-L writes (serial: A ran all layers first; B's layer L only
  depends on A's layer L, never on A's later layers, because every source is written at its owner layer).
- Picks, rotary table and peer pages are per lane, so no chunk reads another chunk's selection.
- Gate: bit identity, not the argument (§7).

## 4. Change (a): lane B on its own host thread

### 4.1 Why not two fully concurrent issuers

- The engine is one `&mut Runtime`: expert slot maps, LFU, pools, lazily uploaded weights and the cold stream are
  shared and host-serialised by construction (stage 1 §3). Making them concurrent is a rewrite.
- Inside expert dispatch a lane holds slot state (`acquire_for_group`, `borrowed`, `group_start`), and with
  `WW_PROMPT_THREADS=1` its peer worker thread runs; the other lane must not touch the caches then.

### 4.2 Design: an issue baton

- Each lane thread enters its lane's native streams once (`ThreadLane::enter`, thread-local, as the MoE peer worker
  does). Lane A runs on the engine thread, lane B on a scoped thread for the pair.
- The baton (`runtime::lanes::Baton`: mutex + condvar) is held while a lane issues. On acquire the lane's resources are
  installed (`swap_lane_resources` when the other lane's are) and its per-issue context is restored (`rt.device`, the
  one-shot `moe_y_b16`); on release that context is saved.
- Hand-over points (the only places another lane can run):

| Point | Why it is safe |
|---|---|
| The router read-back wait in `moe::forward` (`lanes::wait_unlocked`) | No slot is acquired yet and no worker thread runs; the lane holds only its own buffers and raw handles (peer link, router event) |
| Between halves (`after attention`, `after MoE`), when the other lane waits | Nothing in flight on the host |
| A host-order dependency not met yet (§3.2) | The lane has not started the half |

- Ordering, fences, slot rules and the legacy-stream barrier are stage 1's; the baton only changes which lane's next
  half the host issues, and when.
- Errors: a failing lane drains both lanes, marks itself dead and releases the baton; dependency waits treat a dead
  lane as done. A same-session pair fails as a whole.

### 4.3 What it does not hide

- Host time inside expert dispatch (r78: `ep_cold` ~240, `ep_groups` ~215, `ep_hot` ~120 ms per chunk, launches plus
  descriptor-stage and ring waits) stays under the baton. If those waits dominate, the overlap stays small; the GPU run
  measures each lane's baton wait and hold time (`/metrics prompt_lanes`).
- Not modelled: the two lanes' kernels sharing SMs and bandwidth when they do overlap.

### 4.4 What the r80 data predicts (read before the GPU run)

The r80 pair data was re-read for this design (`benchmarks/results/agents/r80-20261208/L2.server.log.gz`, capture
`/tmp/r80/nsys/L2N2-pair.sqlite`, 2 × 196k, 4.1 s window; light trace: CUDA API and NVTX, no backtraces):

| Item | Single chunk (r80 L2, CN capture) | Pair step (two chunks, L2 / L2N2) |
|---|---:|---:|
| `router_wait_ms` (prefill-timing) | 0.0–0.1 | 0.1 |
| host `moe_ms` | ~481 | 1048–1188 |
| host `attention_ms` | ~410 | 338–477 |

Engine-thread blocking calls in the L2N2 window (4,092 ms), by innermost NVTX range:

| Range | Call | ms | Calls |
|---|---|---:|---:|
| `moe` (outside the expert-dispatch ranges) | `cudaEventSynchronize` | 933 | 181 |
| `ep_cold` | `cudaEventSynchronize` | 569 | 370 |
| `ep_hot` | `cudaEventSynchronize` | 325 | 469 |
| `moe` | `cudaFree` (device-wide sync) | 306 | 147 |
| `attn_core` | `cudaMemcpy` (synchronous) | 241 | 38 |
| `moe` | `cudaDeviceSynchronize` | 194 | 54 |
| `attn_core` | `cudaStreamSynchronize` (peer-index finish) | 193 | 14 |

- The router read-back is not where the engine thread waits: its event has completed by the time the host reads it.
  So the hand-over point of §4.2 that the r80 report named will rarely fire.
- The waits are inside the MoE half (two per layer outside the dispatch, plus the dispatch's own) and inside the
  attention core. Several are device-wide (`cudaFree`, `cudaDeviceSynchronize`): they wait for both lanes' queued work
  whatever thread issues. A single-lane capture (`CN-p100`, 8.1 s) has 38 `cudaFree` in `moe`; the pair window has 147
  in half the time.
- Prediction: the threaded arm alone moves the pair / serial ratio little. Its value here is the measurement: the
  per-thread wait attribution with backtraces (step 2b) says which waits a second iteration would have to release or
  remove.

## 5. Expected gain (estimates)

From the [simulation](prefill-interleave-2026-12-08.md#3-expected-prime-time-and-first-token-times) (`pairs2`, two
chunks per step on separate streams): a pair costs 0.78 (loose) to 0.81 (strict) of two serial chunks; realistic
derating by a third gives ~0.87. Per prompt (chunk times from the r78 profile, 0.9–1.25 s by position):

| Prompt | Pairs | Saved, simulated | Saved, derated | TTFT today | Expected |
|---|---:|---:|---:|---:|---:|
| 60k | 1 | 0.35–0.40 s | ~0.24 s | 4.57 s | 4.2–4.3 s (−5 to −8 %) |
| 196k | 6 | 2.1–2.5 s | ~1.6 s | 14.71 s | 12.2–13.1 s (−11 to −17 %) |
| 505k | 19 | 7.5–8.7 s | ~5.5 s | 39.59 s | 31–34 s (−14 to −22 %) |

- The 60k prompt cannot reach the 10 % win bar: only 2 of its 4 full chunks can pair (store points at 12,288 and
  24,576). 196k and 505k can.
- The six-client prime (the fallback measurement, cross-session pairs) keeps the stage-1 estimate: −25 to −35 s of
  ~204 s.

## 6. VRAM

| Item | GPU 0 | GPU 1 | Source |
|---|---:|---:|---|
| Lane B grow-only buffers, measured r80 | 4.91 GiB | 3.05 GiB | r80 §4 `lane_b_bytes` |
| Lane B attention-local set (picks 12,288 × 512 × 4 B, rotary table, peer pages of 3 sources) | ~0.03 GiB + peer pages | ~0.1–0.4 GiB (peer pages, prompt-length dependent) | computed |
| Free in prompt phases on the 1214 pack | 0.2–0.9 GiB | | ledger open items |

- Admission is stage 1's: before each pair, `reserve_transient` asks the expert cache for lane B's missing bytes; a
  refusal runs the two chunks serially (counted). The memory comes out of the expert cache (evictions).
- `WW_PROMPT_BUFFER_RELEASE=1` frees lane B's classes after the prompt (stage 1); the attention-local set is dropped
  at the prompt's last chunk.
- If admission refuses on 1214, the bracket lowers `WW_MOE_CACHE_GIB` (or raises `WW_MOE_HEADROOM_MIB`) for both arms
  and reports the decode cost of that setting (warm bracket `c1`).

## 7. Risks and gates

| Risk | Guard |
|---|---|
| A cross-lane alias missed (same session shares `AttentionState`) | Bit identity of KV snapshots and first token, serial vs paired, in a GPU test; cold-prompt hashes in the bracket |
| Aliasing under the baton: two threads hold references into the runtime | Hand-over only at the three points of §4.2; the wait passes the runtime through an opaque call; identity test catches a miscompile |
| Host still the critical path (EP waits) | Measured: baton wait / hold per lane; pair / serial ratio |
| Memory: admission refuses pairs, or evictions add uploads | Refusals and `uploads_x1000` reported; cache trade measured on decode |
| Xid / fault (cross-lane write) | Xid count before and after each boot; a new Xid stops the session |

Gates, in order (plan: [prompt-lanes-threaded](https://github.com/theogravity/white-whale/blob/experiment/prompt-lanes-threaded/benchmarks/harness/plans/prompt-lanes-threaded.md)):

1. Divergence located and fixed: shared picks differ, per-lane picks bit identical (§2.3).
2. Identity of the new paths: same-session pairs (threaded and not) bit identical to serial (GPU test).
3. Pair / serial ≤ 0.85 (same boot, `WW_PREFILL_TIMING` pair lines against single chunks at equal positions).
4. Cold single prompts, control / candidate / control: ≥ 10 % lower TTFT at 196k with identical outputs; 60k reported.

## 8. Two host-side settings added during the session (2026-12-17)

The first captures showed where the engine thread blocks; two settings came out of it, both default-off and
outputs-neutral (same kernels, same order):

| Setting | What | Measured |
|---|---|---|
| `WW_ROUTER_DRAIN_LAZY` (runtime) | `RouterDrain::arm` builds its guard with `bool::then_some`, which evaluates the guard eagerly and drops it at once when the read is not on the copy stream, so the host waits for the router read-back before it issues the shared expert. `=1` (and every threaded lane) skips that wait; the wait then happens in `scores` | the eager wait is 48 % of the engine thread's time on a cold 196k prompt (capture N S), but `=1` makes single chunks 0.9–3.1 % slower; default kept |
| `WW_RECIPE_DESC_STAGES` (boot, 2..16) | pinned descriptor buffers per lane and GPU for the S8B prompt groups (was a fixed pair) | 8: no gain (cross-boot S arms +3 %, threaded pairs 1.047) |

Without the lazy drain a threaded lane never released the baton in the router wait (the eager drop waited first);
the §4.4 prediction that this wait "rarely fires" was wrong for that reason. With it, each lane spends ~2 s per 7 pairs
in released waits, and the pairs are still not faster.

## 9. Results and what remains (2026-12-17)

Full numbers: [report](../../benchmarks/reports/prompt-lanes-threaded-20261217.md).

| Gate | Result |
|---|---|
| Divergence located and fixed | yes: shared picks make lane A's attention differ from layer 3; per-lane picks give 20 / 20 identical layers and identical KV |
| Identity of the new paths | yes: same-session (one thread, threaded, drafter-observed pairs), cross-session threaded, cold prompts 60k–505k, planning task 1 |
| Pair / serial ≤ 0.85 | no: 1.010–1.059 on four boots |
| ≥ 10 % lower cold TTFT at 196k | no: +0.3 % (60k +5.1 %, 505k +3.1 %) |

Why (captures with backtraces):

- The lanes' kernels share GPU 0 for 1–2 % of their busy time; GPU utilisation is the single-lane one.
- Device-wide syncs: `cudaFree` 231 → 803, `cudaDeviceSynchronize` 16 → 147 in a 6 s window (serial → threaded),
  from allocator churn and the scratch preflight's slot-pool release under the extra lane-B memory.
- Cross-lane publish fences: 160 per pair, 80 beyond the attention fences, so each lane's MoE half also waits for
  the other lane.
- Lane B on the 1214 pack: 5.32 / 3.34 GiB; with lanes on, planning task 2 failed out of memory twice (flags off:
  4 / 4 tasks).

Reopen only with: a per-lane transient pool sized at boot (no `cudaFree` / `cudaMalloc` churn, no preflight releases
inside a pair); fills and table clears that do not publish every layer; lane-indexed resources so host waits inside
the expert dispatch can be released; lane-B admission against its measured working set.

