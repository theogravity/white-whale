# Two-home decode with one issuing host thread per home (`DS4_HOMES_THREADS=1`, 2026-12-05)

Status: design plus implementation on branch `experiment/two-home-threads` (from `candidate/r68`), behind
`DS4_HOMES_THREADS=1` (requires `DS4_HOMES=2` and the merged expert pass, `DS4_HOMES_MERGE=1`; default off).
Release build clean, CPU unit tests pass. **No GPU run yet; nothing here is a performance claim.**
TODO item 1, lever 2 of the [404k coding profile](../benchmarks/reports/profile-coding-404k-20261205.md).

Background: [session-parallel attention](session-parallel-attention.md) (the two-home design; `DS4_HOMES=2`
`DS4_HOMES_MERGE=1` was exact but −11–13 % at C4/C6 and −17 % in round 31), ledger rows "Session-homed
attention, step 3a/3b", "Two homes + merged expert pass … re-tested", "Two-home decode profile (`ph6`)" and
"… re-run with grouped attention", the graph design note on `experiment/decode-step-graphs`
(`docs/decode-step-graphs-2026-12-05.md`, §8 item 2), and [research note](research-vllm-gap-2026-12-05.md) §4 item 4.

## (a) The existing two-home path, per layer, and where one thread serialises it

Line numbers are `candidate/r68` (`4ce7554`).

Step level:

1. `Model::decode_group` → drafts first. With sessions on two homes the batched drafter is bypassed: drafts are
   proposed **one session at a time**, each under its home (`src/model.rs:1454`).
2. `forward_batch` (`src/batch.rs:97`): items with two distinct homes (`:121`) are reordered home-major
   (`:130–158`) and run through `forward_layers_lanes(…, split, [home_a, home_b])` (`:157`, `:248`).
3. Per lane: `embed` and `initial_mix` on its home (`:272–292`).

Per layer (`for layer in 0..40`, `src/batch.rs:293`):

| # | Work | Where | Device |
|---|---|---|---|
| 1 | Layer 20 only: `move_activation` of `h`, `mix` (a no-op: lanes stay on their home) | `batch.rs:295–303` | — |
| 2 | **Lane A**, then **lane B**, each after `bind` (`set_home` + `cudaSetDevice`, `:236`): Engram apply (layers 1, 14), drafter feature capture (37–39), `prepare(attn)`, `attend` → `attention::forward_group` (`wq_a` `attention.rs:2328`, q norm, `wq_b` **tensor-parallel over both GPUs** `:2402`, `wkv`, grouped attention + indexer per session, `wo_a` `:2613`, `wo_b` **tensor-parallel** `:2615`), `expand`, Engram gather for layers 1/14 (host) | `batch.rs:305–367` | lane's home (+ the TP peer half on the other GPU) |
| 3 | Per lane `prepare(ffn)` | `batch.rs:377–387` | lane's home |
| 4 | `moe::forward_two_homes` (`moe.rs:5550`): preconditions (`:5567`), peer link (`:5576`) | | |
| 4.1 | Step 1, **side A then side B**: router GEMM (`:5592`), top-k (`:5603`), route read-back start (`:5608`), shared expert (`:5609`, 10 kernels), zeroed rank slots (`:5612`), activation copy (`:5614`) | `moe.rs:5582–5619` | each side's device |
| 4.2 | Step 2: each side pulls the other's routes and activation | `:5621–5646` | both |
| 4.3 | Step 3 (host): `router.scores` for A then B (**two `cudaEventSynchronize` per layer**), `routes_from_gpu` (`:5659`), `expert_stats` (`:5662`), per side `capacity()` (`:5686`) + `acquire` per expert + `ds_moe_build_decode` | `:5648–5717` | host, then both |
| 4.4 | Step 4: expert kernels per side (`ds_moe_run_resident`, `:5730`) | `:5719–5745` | both |
| 4.5 | Steps 5–7: exchange of the foreign token blocks (`ds_homes_add` `:5769`), release (`:5780`), `ds_moe_finish` (`:5787`) | `:5747–5796` | both |
| 5 | Per lane `expand` with the MoE output | `batch.rs:391–396` | lane's home |

Where the single host thread serialises the lanes:

- **Row 2.** All of lane A's ~80–100 launches and their host work (pool allocations, pinned uploads of the
  grouped-attention descriptors and RoPE tables, the indexer set-up per session) are issued before the first of
  lane B's. Each lane's GPU time is about its issue time (the step-3b profile), so GPU A finishes its segment
  when the host turns to lane B and idles until step 4.1; GPU B idles while lane A is issued. That is the
  "one GPU alone" time the two-home design wanted to remove, and the profile showed the two attention phases
  overlapped only 25 % of the time.
- **Rows 3 and 4.1.** The FFN entry and the router/shared-expert segment of each side are issued back to back as
  well (another ~25 launches per side).
- **Row 4.3.** The two route read-backs are waited for one after the other, and the two sides' expert acquisition
  (`capacity()`, LFU touches, misses, descriptor builds) runs serially on the host while both GPUs wait. In the
  single-home profile this host block (`res_acquire` + `res_wait`) is 61 ms of a 117 ms 404k step.
- **The TP projections in row 2** put work for lane A onto GPU B and vice versa, so even with two threads the
  lanes are not fully independent (see the risks).

## (b) Design: one issuing thread per home

### Threads and the per-layer rendezvous

- The inference worker (the scheduler thread) issues **lane A** (home `devs[0]`, the first session's home).
  A **helper thread**, spawned per target pass with `std::thread::scope` and bound to `devs[1]` by its first
  `bind` (`cudaSetDevice` on that thread), issues **lane B**. Scoped threads borrow the lane's sessions, buffers
  and attention state without `'static` lifetimes or unsafe lifetime erasure. Spawn + join cost is one thread per
  pass (tens of µs against a ~100 ms pass); a persistent thread is a follow-up if the counters show it matters.
- Per layer each thread runs its **home segment** (`batch.rs:209` `home_segment`):
  1. apply the previous layer's MoE output (`expand`), 2. layer 20's move, 3. `lane_attention` (rows 2 of the
  table: Engram apply, capture, `prepare(attn)`, `attend`, `expand`, Engram gather; shared with the
  single-threaded path, `batch.rs:135`), 4. `prepare(ffn)`, 5. **step 1 of the merged pass for its own side**
  (`moe::two_homes_side`, `moe.rs:5743`: router GEMM, top-k, read-back start, shared expert, zeroed slots,
  activation copy). Everything in the segment runs on the lane's home device (TP peer halves excepted).
- **Rendezvous** (`homes_threads::drive`, `src/homes_threads.rs:333`): the worker sends the helper
  `Go { layer, input = y_B of layer−1, token }`, runs its own segment, then waits for
  `Done { layer, result, token }`. The worker alone then runs **steps 2–7** of the merged pass
  (`moe::two_homes_finish`, `moe.rs:5781`; both devices, host routing and acquisition), keeps `y_A` for its next
  segment and sends `y_B` with the next `Go`. After layer 39 a `Stop { y_B }` makes the helper apply its last
  output and return. One rendezvous (two one-slot mailboxes: spin `DS4_HOMES_THREADS_SPIN_US`, default 20 µs,
  then park on a condvar) per layer, 40 per pass.
- `DS4_HOMES_MERGE=1` semantics are preserved exactly: `forward_two_homes` is now `two_homes_ready` +
  `two_homes_side(A)` + `two_homes_side(B)` + `two_homes_finish`, the same calls in the same order, and the
  single-threaded path still calls it.
- **Stage 2 (designed, not implemented):** move steps 3–4 per side onto the threads as well (each thread waits for
  its own route read-back, acquires its parity's experts in its own device cache, builds and launches its expert
  kernels), with a second rendezvous before step 5 (the exchange) and per-direction `HomesLink` slots. That
  overlaps the two sides' `res_wait` + `res_acquire` host time, the largest block in the profile. It needs the
  `expert_stats` recorder and the route vectors made per-side (both are already per-call state) and nothing else
  from the ownership model below, because each side's acquisition touches only its own `DeviceCache`.

### Engagement (per pass) and fallback

`Model::homes_threads_ready` (`batch.rs:265`) engages the threads only if the flag is on, the pass has two
distinct homes, the merged pass is on and its preconditions hold for the whole pass (`two_homes_ready`: GPU
dispatch, slot tables, fused resident MoE, no MoE CUDA graphs, verification pass, ≤ 512 rows), it is not a
prompt pass, `DS4_DECODE_TP` is off, no lane is dead at entry, and `Runtime::prepare_threads` succeeds (below).
Otherwise the pass runs on one thread exactly as before and `serial_steps` is counted.

**No allocation on a device the thread does not hold.** During a threaded pass a reservation on a device whose
expert cache is with the other thread can only reclaim idle pooled transients; the serial path would evict experts
instead, so such an allocation could fail where the serial pass succeeds (review finding, Major). Before lending,
while the worker still holds both caches, `Runtime::prepare_threads` therefore (1) returns "run serially" until
every layer's tensor-parallel attention weights (`wq_b`, `wo_b`) are resident on both homes (their upload
reserves room on the peer device; the serial passes upload them), and (2) for each home and its lane's row count
grows the TP link staging (`ParallelDense::presize_peer`) and the dedicated peer context's scratch
(`ds_dense_presize`, `native/dense.cu`: the `short_input`/`partial`/`counters` buffers `ds_project` would resize)
for every resident TP layer weight. Growth is monotonic, so after the first threaded pass of a row count this
allocates nothing. With that, the only allocations in a pass are on each thread's own device. Any remaining
allocation on the other device (a TP weight that is not `wq_b`/`wo_b`, should one appear) still fails the pass
cleanly rather than evicting. If every session of a lane fails in attention mid-pass, the threads stop
after that layer's rendezvous (`Flow::Stop`), the survivors' expert pass of that layer runs per lane
(`moe::forward_dev`, as the single-threaded path does for a dead lane) and the remaining layers run serially
(`stopped_steps`).

### Ownership: who holds what during a threaded pass

The rule is **per-device ownership**: for the duration of one pass, every piece of host-side state that belongs
to device `d` is held by exactly one `Runtime`, and native per-device state is touched only by the thread whose
runtime holds `d`. `Runtime::lend_lane(devs[1])` (`runtime.rs:2810`) moves the second home's state into a new
lane `Runtime` that the helper owns; `restore_lane` (`runtime.rs:2873`) moves it back (plus anything the lane
cached meanwhile). The second device's expert cache is the one piece both threads need within a layer (the
helper for its segment, the worker for steps 2–7): it travels as a `LentCache` token in the `Go`/`Done`
messages (`moe.rs:729`, O(1) moves) and is attached to whichever runtime holds it only for the duration of that
work (`MoeCache::with_lent`, `moe.rs:785`, detaches on success and on error). Rust's ownership then guarantees no
two threads hold it at once.

**Native state**

| Structure | Where | Rule while two threads issue |
|---|---|---|
| `ds_capture_streams[16]` | `native/dense.cu:3`, `stream.cuh:7` (thread-local) | Per thread. The helper's array is all null, so `ds_stream()` is the device's legacy stream on both threads, as on the single-threaded path. Graph capture (not on this branch) would record only the capturing thread; the graph prototype and this mode must not be combined without per-thread capture streams. |
| `error_message[256]` | `dense.cu:20` (thread-local) | Per thread. Every `checked()`/`cuda()` reads `ds_dense_error()` on the thread that made the failing call, right after it. |
| `read_through` buffer | `src/weights.rs:302` (thread-local `RefCell<Vec<u8>>`) | Per thread; used by expert uploads, which run on the worker (steps 3–4). The helper's copy, if ever used, is freed when the scoped thread exits. |
| cuBLAS handle + scratch (`Context`) | `dense.cu:64–80`, one per device in `Runtime::contexts` | Not thread-safe, so one thread per `Context`: device `d`'s context is used only by the thread holding `d` (the lane runtime gets only its own entry). The peer half of a tensor-parallel projection uses a **dedicated context per TP link on the peer device** (`Runtime::tp_peer_contexts`, created on the first threaded pass, `tp_peer_context` `runtime.rs:2731`), never the peer device's own context. |
| TP link (`ds_tp_*` events, transfer streams; Rust `Link` staging) | `native/parallel_dense.cu:402`, `src/parallel_dense.rs:262` | One link per direction, keyed by its home. The lane runtime takes the link homed on its device (`take_home`/`absorb`, `parallel_dense.rs:276`), so each thread owns the link of the projections it issues. The peer half is enqueued on the peer device's legacy stream from the issuing thread (CUDA API calls are thread-safe; ordering on that stream interleaves with the other thread's work, see risks). Staging growth on the peer is a raw allocation on the link's own buffers. |
| Lifetime registry, `ds_lifetime_mutex` | `native/pool_lifetime.cuh:91` | Global mutex; snapshots join readers on all devices' streams. Serialises both threads' fence calls (correct; contention cost per fresh transient and per free). Its sticky `failure` is process-wide: a failure seen by one thread fails the other thread's next allocator call. |
| Deferred-free collector (`deferred_mutex`, `deferred[16]`, `deferred_error[16]`) | `dense.cu:163–167` | Global mutex. `ds_free_collect` switches the calling thread's device and restores it. Frees of device `d`'s buffers can happen on either thread (a `Dev` dropped on the worker during steps 2–7). |
| `async_mutex`/`async_ptrs` | `dense.cu:224` | Mutex (async transients only; off in production). |
| Pinned upload rings `pinned_rings[16]` | `dense.cu:622` (no lock) | Per device; only the thread holding `d` uploads to `d` during the segments (the lane runtime refuses buffers and work on other devices; the worker's segment never uploads to the lent device). Steps 2–7 run while the helper is parked. |
| MoE per-device statics: `DeferredFinish deferred[16]` `moe.cu:1743`, `counts_mirrors[16]` `:2071`, `prompt_descs[16]` `:2149`, `configure_slot_pool` once-flags `:645`, `ds_slot_free` side streams `:763` | `native/moe.cu` | Per device; reached only by the holder of that device's expert cache (slot frees come from its evictions) or by steps 2–7 on the worker. `call_once` is thread-safe. |
| MoE graph contexts (`graph_mutex`) | `moe.cu:434` | Mutex; MoE graphs are excluded by `two_homes_ready`. |
| `HomesLink` events (peer access, per slot/side) | `native/homes.cu`, Rust `homes_link` static `Mutex` (`moe.rs`) | Used only in steps 2–7 (worker). Created once before the first threaded pass (`two_homes_link`). |
| Magic statics (`static const bool on = …`), `flash_mla.cu:49` init mutex, `recipe_prefill.cu` init | various | Immutable after a thread-safe initialisation. |
| CPU-expert publishers `publishers[8]` | `cpuexp.cu:439` | MoE steps only (worker); off in production. |
| The legacy default stream of each device | CUDA | Each thread issues its lane on its home's legacy stream. TP peer halves of the other lane land on the same stream from the other thread. |

**Rust state**

| Structure | Owner / lock |
|---|---|
| Scheduler, sessions, sampling, prefix and swap tiers, drafter state, step timing | Worker only (the helper exists only inside `forward_layers_lanes`) |
| `Runtime::weights` (`Arc<Weights>`, mmaps) | Shared read-only |
| `Runtime::matrices`, `vectors` (`name@device` keys) | Split by device suffix at lend, merged back at restore (one pass over the maps per threaded pass; `lend_ms_per_step` counts it). A miss on the lent device on the worker, or on another device in a lane, is an error (`ensure_owned`, `runtime.rs`) instead of a duplicate upload. |
| `Runtime::attention_scratch` (`Workspace`, one `GpuBuffer` per device) | Split per device (`attention.rs:1773`); creating a workspace for a device the runtime does not hold is an error |
| `Runtime::moe_cache` → `DeviceCache` per device (slots, LFU `clock`/`frequencies`/`eviction_order`, router read-back, descriptor storage, resident scratch, slot table) | One runtime at a time, by ownership: the second device's cache is the `LentCache` token (above). `MoeCache::device()` never creates a cache for a lent device (`moe.rs:918`); the lane view counts every device as lent, its own included, so it can only use the attached token. |
| Allocation gates (`reserve_transient`, `reserve`, scratch preflight/recovery, `capacity()`) | Per `DeviceCache`, hence per owner. A reservation for a device whose cache the thread does not hold could only reclaim idle pooled transients; `prepare_threads` pre-sizes everything that could need one (TP staging, dedicated peer context scratch, TP weight residency) before lending, so in a pass none happens. Both threads do measure free memory on their own GPU concurrently with the other thread's allocations on the other GPU, and the worker measures both GPUs in steps 2–7; residency and eviction decisions can therefore differ from the serial path's (which experts stay cached, when transients are reclaimed). Outputs do not depend on residency. |
| `MoeCache::reclaimable` (weak pool references), `execution_devices` | Cloned into the lane view; the pools themselves are mutex-protected |
| `MoeCache::metrics` | Lane view starts at zero; folded back at restore |
| Transient pools (`Arc<Mutex<Pool>>` per device, decode arena inside) | Shared; every checkout/return under the pool's mutex. Each thread allocates only on its own device (the lane runtime refuses others, `runtime.rs` `buffer`/`buffer_on`/`on_device`); returns may happen on either thread. |
| `Runtime::contexts` | Lane gets only its own device's pointer and never destroys it (`Drop` skips lanes) |
| `Runtime::parallel` (TP links), `tp_peer_contexts` | Link homed on the lane's device moves to the lane; dedicated peer contexts are owned (and destroyed) by the worker's runtime. They hold buffers on **both GPUs permanently** once created (one context per direction, each on its link's peer device): a cuBLAS handle and its workspace (a few MiB to a few tens of MiB, driver-dependent) plus decode scratch of `splits × (rows/2) × batch × 4 B` for the largest TP projection (`wq_b`, 16384 peer rows: ~2.6 MB per split at 40 rows) and the link staging (`batch × cols` and `batch × rows/2` floats). Estimate: tens of MiB per GPU; measure the VRAM floor on the GPU run. |
| `upper_rows`, `lower_rows` | Worker only (prompt head-parallel and `DS4_DECODE_TP` paths; threads are not engaged on either) |
| Per-session attention state, `h`/`mix`/features, Engram rows, error slots | Per lane; the two lanes' sessions are disjoint `&mut` borrows |
| `Arc<Engram>` | Shared immutable data; each thread gathers its own lane's rows on the host |
| Statics: `phase` counters, `decode_arena` counters, `batch` pass counters, `PEER_PAGES_BYTES` | Atomics. `phase::ATTENTION` (and the other `DS4_PREFILL_TIMING` phases) sum both threads' time, so with threads they can exceed wall time; use `homes_threads` waits and nsys for wall-clock attribution. |
| `alloc_trace`, `LOOKAHEAD`/`PREV_ROUTES`, `homes_link` | `Mutex` (the latter two are not on the merged path) |
| `OnceLock` flags | Immutable after initialisation |

**`unsafe` crossings.** `HomesSide` (`moe.rs:5737`) carries two raw device pointers into its side's descriptor
storage to the worker; they are only passed to native calls that bind that device, and the storage is owned by
the same `DeviceCache` that travels with the token. The existing `unsafe impl Send for Runtime`
(`runtime.rs:1210`) now covers a lane runtime moving to the helper; its comment states the per-device ownership
rule. Every native call issued by the helper is an existing FFI call on an unchanged code path; its thread-safety
rests on the table above (per-device ownership, native mutexes, thread-local error and capture state). The helper
state itself is `Send` without `unsafe`.

### Errors, panics and the sticky-error path

- A CUDA (or any) error on either thread ends the loop after that layer's rendezvous: the token always comes back
  in `Done`, the helper is sent `Stop` without input and joined, the lent state is restored, and the pass returns
  the error (both messages if both failed). The scheduler then fails the affected requests exactly as it does
  for an error on the single-threaded path (`failed_steps`).
- Native fatal paths (`require_retirement` → `ds_release_trace_exit`, `Could not retire peer work`, the slot-table
  `abort`) terminate the process from whichever thread hits them, as today. The allocator's sticky `failure` is
  process-wide.
- A panic on either thread closes both mailboxes (drop guards), so the other thread never waits for a vanished
  peer; the helper's panic is resumed on the worker after the join. If the helper dies holding the token, the
  runtime has lost that device's cache, so the worker panics, which is what any engine panic does today.
- `restore_lane` always completes every move and clears the lent state, so `lent` can never stay set. An
  inconsistency it finds (a lane returned to the wrong runtime, a duplicate device cache, which is leaked rather
  than freed) sets the model's `gpu_fault`, so every later step fails with "engine marked unavailable" instead of
  running on caches that cannot be trusted.
- The worker refuses allocations and work on the lent device while it issues its own segment (`Runtime::segment`,
  set around `home_segment` on the worker; `buffer`, `buffer_on`, `on_device`), with a clear error, so "the worker
  never touches the lent GPU in its segment" is enforced, not just observed. Outside the segment (steps 2–7, token
  attached) it may. Dense-context lookups are `ctx(device)?` everywhere (no `contexts[&d]` indexing), so a runtime
  asked for a context it does not hold errors instead of panicking.

## (c) What stays on the worker thread

- Scheduler, admission, per-session sampling, finish/verify, prefix and swap tiers: unchanged.
- **Drafter: stays on the worker, serial, in this change.** It runs before the target pass, on layer 39's home
  per session; under two homes it is proposed **per session** rather than batched (`model.rs:1454`). Threading it
  would need the same lending for the draft layers' state and would confound the target-pass A/B. The first fix
  for drafter time under two homes is batching per home (one batched propose per home), lever 4 of the profile;
  only then is a per-home drafter thread worth considering.
- Embedding and `initial_mix` for both lanes (once per pass), steps 2–7 of the merged expert pass, the readout,
  vocabulary head and logits slicing per lane (pass tail), all prompt passes.

## (d) Expected gain and risks

Arithmetic from the 404k coding profile (light trace, single home, 116.9 ms per step; untraced ~98–107 ms):

- Owner-only attention phase: **27.4 ms wall per step** (686 µs per layer), 22.5 GPU-ms inside it, of which
  attention core 5.4 + `attend` 0.9 + q/kv prep 1.6 + indexer 6.2 ≈ **14.1 ms is per-session work** that splits
  with the sessions; the rest is mostly dense projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, residual
  `prepare`/`expand`), which at ~6–40 rows are weight-read bound and cost about the same for 3 sessions as for 6.
- With two homes and perfect overlap, a layer's attention phase costs max(lane A, lane B) ≈ dense + half the
  per-session work: **saving ≈ 7 ms per step** against single home (14.1 / 2), and **at most ~13.7 ms** (half of
  27.4) if the dense part also halved, which it does not. The expert pass is unchanged (one merged pass, same
  kernels).
- Against the serial two-home path the saving is larger: serial issue makes the phase ≈ two dense passes plus all
  per-session work (that is the −11–13 %); the threads should recover that first.
- Costs that the threads add or keep: 40 rendezvous per step (the worker's wait is reported as
  `wait_ms_per_step_main`; wake-up latency 5–50 µs each when parked, ≤ ~2 ms per step), lending and restoring the
  weight maps once per pass (`lend_ms_per_step`, a few hundred µs at most, estimate), one thread spawn per pass.
- Costs of two homes that threads do not remove (ledger round 31: "GPU time per token is ~30 % higher than single
  home"): the two exchanges and pulls per layer, the second route read-back wait (step 3), duplicated dense
  weights (~2.5 GiB per GPU of expert-cache room at 404k, where misses are already 29.9 per step), and per-session
  drafting. Net against single home is therefore **somewhere between a loss and +7 ms per step**; only the GPU
  A/B/A decides. Stage 2 (per-side acquisition on the threads) is what attacks the largest block (61 ms of host
  routing/acquisition per step), and it builds on this change.

Risks:

1. **Each lane's GPU time ≈ its issue time** (step-3b profile). Two threads overlap the issue, so they should
   overlap the GPU work; if the CUDA driver serialises launches from two threads on two devices (per-process
   locks), the overlap shrinks. The nsys capture below measures it directly (both-busy share).
2. **Synchronous allocator calls serialise both threads.** The profile counts 852 `cudaFree` and 490 `cudaMalloc`
   per 404k step (each `cudaFree` synchronises its device and takes driver locks) plus the lifetime mutex on every
   fence. Lever 1 (`DS4_LAZY_CAPACITY=1`, the decode arena) should be in both arms; without it the threads may
   spend their segments waiting on each other's frees.
3. **Tensor-parallel `wq_b`/`wo_b` couple the lanes.** Each lane's TP projection enqueues its peer half on the
   other home's legacy stream, interleaved with that home's own segment, and waits for it on its own stream. The
   overlap is then limited by queue depth on the other device. Mitigations if the capture shows it: put the peer
   half on a link-owned non-blocking stream (the thread-local `ds_capture_streams[peer]` hook makes that a small
   native change), or `DS4_DECODE_FULL_DENSE=1` (rejected at single home: 4.03 GiB of copies, −15 %).
4. **CUDA context switches.** Each thread stays bound to its home; `cudaSetDevice` is a thread-local update.
   TP peer halves switch devices twice per projection (~4 per layer per lane).
5. **Host CPU.** Two spinning/parked threads plus the 24 rayon threads; the spin is capped at 20 µs per wait.
6. **Xid 31 (TODO item 2) is open.** Changed launch interleaving may change its timing; any fault stops the run.

## (e) Bit-identity

Outputs must not change. Argument: (1) every kernel of the threaded pass is a kernel of the single-threaded
two-home pass with the same inputs (`lane_attention`, `two_homes_side`, `two_homes_finish` are the same code
the single-threaded path runs); (2) per device the enqueue order is the same (lane B's expand, segment and side-1
work on B in layer order; steps 2–7 between them on the worker, while the helper is parked); cross-device
dependencies are the same event waits as before; (3) the merge order is fixed (side A = `devs[0]`, side B =
`devs[1]`, zero-initialised rank slots, `own += received`); (4) the only scheduling differences are the TP peer
halves interleaving on the other device's stream and the dedicated peer context, and neither changes values
(the context holds scratch only; the decode MXFP8 path does not reuse a previous call's quantised input across
contexts). Pool addresses may differ; values do not. Identity is still a GPU gate (below), against the
single-threaded two-home path first. Against single home the two-home path was reported identical in rounds 3b
and `gattn1`; the lanes path does not use `DS4_FUSE_RESIDUAL`'s fused `expand_prepare`, so re-check that
class on the current production profile before attributing any difference to the threads.

## Implementation (this branch)

| File | Change |
|---|---|
| `src/homes_threads.rs` (new) | Flag and validation, one-slot mailboxes, the generic per-pass driver (`drive`: rendezvous, token ownership, error and panic propagation), `/metrics` counters, unit tests with fake lanes |
| `src/batch.rs` | `Lane` and the per-lane steps hoisted out of `forward_layers_lanes` (`lane_attention`, `lane_moe`, `move_lane20`, shared by both paths); `home_segment`; `homes_threads_ready`; `forward_lanes_threaded` |
| `src/moe.rs` | `forward_two_homes` split into `two_homes_ready` / `two_homes_side` / `two_homes_finish` (same calls, same order); `LentCache`, `MoeCache::{lend, give_back, with_lent, lane_view, absorb_lane}`; no cache creation for a lent device |
| `src/runtime.rs` | Lane fields, `lend_lane`/`restore_lane`, ownership guards on uploads/allocations/binding of a lane, dedicated TP peer contexts, lane `Drop` |
| `src/parallel_dense.rs` | Links as `[Option<Link>; 2]` with `take_home`/`absorb` |
| `src/attention.rs` | `Workspace::{split_off, absorb}`; no workspace creation for a device held elsewhere |
| `native/dense.cu` | `ds_dense_presize`: grow a context's decode scratch for a shape ahead of time |
| `src/api.rs`, `src/model.rs`, `src/main.rs` | `homes_threads` in `/metrics` (only with the flag), validation at open, reset after warm-up |

With the flag unset the threaded code is never entered; the single-threaded path runs the same calls in the same
order (`forward_two_homes` is a composition of the split functions; the per-lane code moved into functions
unchanged). The guards added on the default path are an `Option` check in `layer()`/`buffer()`, an ownership check
when an attention workspace is looked up, and checks on cache misses only.

`/metrics` → `homes_threads` (present only with `DS4_HOMES_THREADS=1`): `homes_threads_steps`, `layers`,
`serial_steps`, `stopped_steps`, `failed_steps`, `wait_ms_per_step_main` (worker waiting for the helper's
segment), `wait_ms_per_step_helper` (helper waiting: steps 2–7 plus the worker's lag), `max_wait_ms_*`,
`lend_ms_per_step`. With `DS4_STEP_TIMING=1` a `homes-threads …` line is printed every 256 threaded steps.

Tests (CPU only): `homes_threads::tests` (complete pass, helper error, helper error in its final step, worker
error, both, merge error, merge panic, early stop, partial range, helper panic, worker panic, segments genuinely
concurrent, mailbox close and put waking a taker proven to be parked on the condvar, flag gate; 20× with 8 test
threads and 200× earlier, clean), `moe::tests::lent_device_cache_is_never_recreated`,
`runtime::tests::lend_lane_moves_one_device_and_restores_it` (under `fake_cuda`; includes the worker's segment
guard and a failed restore clearing the lent state).

**Not covered by CPU tests:** the glue in `forward_lanes_threaded` (restoring the lent state after an error, the
stopped path that finishes the survivors' expert pass, the final expands after layer 39), `prepare_threads` and
`ds_dense_presize`, and the real `home_segment`/`two_homes_*` calls. They need a model and GPUs; only the GPU
run below exercises them.

## GPU validation plan (for a later agent; not run here)

All arms on one boot sequence of the same image, production profile (`benchmarks/harness/production.env`) plus
`DS4_HOMES=2`, 600 W per GPU, fresh prefix tiers per arm, `DS4_STEP_TIMING=1`. Arms: **S** = single home
(production default), **T0** = `DS4_HOMES=2 DS4_HOMES_MERGE=1`, **T1** = T0 + `DS4_HOMES_THREADS=1`. Include
`DS4_LAZY_CAPACITY=1` in every arm (candidate r68 default). Record Xid count before and after every boot
(`xid_count` in `harness/lib.sh`); any new Xid or CUDA error stops the run.

1. **Identity.** Greedy single-session hashes: T1 vs S (a single session never enters the two-home path, so
   this checks the flag is inert there). Then the C6 25k (`edit_scaling.py --clients 6`) and 404k coding
   (`long_decode.py --histories …/vllm-gap-coding-20261205/histories.json --clients 6 --output 768`) waves with
   output hashes: **T1 must equal T0 bit for bit**; T0 vs S as a class check (see (e)). `/metrics` must show
   `homes_threads_steps` > 0 and `failed_steps` = 0 in T1.
2. **Throughput A/B/A.** 25k C6 and 404k coding, T0 / T1 / T0 and S / T1 / S, ≥ 3 waves per arm, median upstream
   tok/s; report `step-timing` (draft/forward/finish ms), `homes-threads` wait and lend ms, and expert fetches
   per step. Gate: T1 beats S on the 404k coding fixture and holds the 25k C6 result.
3. **nsys light capture** (`nsys-light.yml`: CUDA + NVTX only, `DS4_NVTX=1`), 6 s into wave 2 of the 404k
   coding run, for S, T0 and T1; `benchmarks/harness/analysis/nsys_families.py`: both-busy share must rise and
   one-GPU-alone share fall in T1 against T0; check that the attention phase windows of the two homes overlap
   (NVTX ranges now come from two threads) and how long the TP peer halves wait in the other home's queue.
4. **400k needle gate** (`quality.sh` needles at ~400k) and the six-session 400k prime + decode
   (`long_ctx.sh`, `WORDS=127000`) on T1, plus `mixed.sh` for state-dependent faults. VRAM floor per GPU
   (two homes hold dense weights on both GPUs).
5. **Xid watch** across all T1 boots, with `DS4_RELEASE_TRACE=1` on one boot.

**Watch list for the GPU agent** (from the review):

- Boot log: `two-home decode: one issuing host thread per home` (flag active) and **`warm-up concurrent decode
  failed`** (the warm-up's two-home wave is the first threaded pass; a failure there is a bug, not noise).
- Error strings that point at this change: `held by the other two-home thread`, `worker's two-home segment`,
  `two-home lane of device`, `no dense context for device`, `no dedicated TP peer context`, `pre-sizing … for a
  threaded two-home pass`, `two-home helper thread exited`, `second home (helper thread)`, `restoring the two-home
  lane`, `engine marked unavailable`.
- `/metrics` → `homes_threads`: `homes_threads_steps` rising, `failed_steps` = 0, `stopped_steps` = 0 (or explained
  by request errors), `serial_steps` small after warm-up (it counts passes before the TP weights are resident),
  `max_wait_ms_main`/`max_wait_ms_helper` (a value near the pass time means one thread stalled).
- A hang (no progress, both threads idle): `gdb -p <pid> -batch -ex 'thread apply all bt'` inside the container
  (or `eu-stack -p <pid>`); look for `homes_threads::Slot::take` on one thread and where the other is blocked.
- Xid count before/after every boot (`xid_count`), and the VRAM margin per GPU at the 404k peak: two homes hold
  dense weights on both GPUs, and the dedicated peer contexts add tens of MiB per GPU (above).

## Effort estimate for what remains

- GPU validation as above: 1–1.5 days of exclusive GPU time, plus analysis.
- Likely follow-ups depending on the capture: TP peer half on a link-owned non-blocking stream (0.5–1 day + a
  validation round); batched per-home drafting (1–2 days); stage 2, per-side route wait and acquisition on the
  threads with a second rendezvous (2–3 days + validation); O(1) lending via per-device weight maps if
  `lend_ms_per_step` matters (0.5 day); a persistent helper thread if spawn cost shows up (0.5 day).
- Realistically 1–2 weeks to a promotable result if the first capture shows the overlap; if it does not
  (driver serialisation, allocator syncs, TP coupling), the two-home direction stays shelved behind lever 1 and
  the graph work.
