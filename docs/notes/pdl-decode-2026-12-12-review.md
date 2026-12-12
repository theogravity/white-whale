<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/pdl-decode (68df9995 on 0dbca445), merged with main 70dfce51 as review/pdl-decode-rebased (merge 89c1385a, fix e89de801). Flag off (WW_PDL=0): arithmetic and kernel set unchanged (no unconverted kernel's SASS changed), but every converted kernel carries +4 to +20 SASS instructions (median +13: a uniform __constant__ load, a predicated PREEXIT, ACQBULK, a uniform branch at entry, PREEXIT at exit; ACQBULK waits for the constant load because the check-mode early trigger sits before it). Registers changed in 9 of 296 functions of the six TUs; on the production configuration (WS R=8 TB=4, MX tiles 4) none changes occupancy (WS stable_dot 93/94 -> 96 stays in the 96 bucket); off it, stable_dot<float,false,4> (non-WS fallback) 40 -> 42 registers drops from 48 to 40 warps/SM. mix_update grew 586 -> 952 instructions (warp-divergence fallback paths for its shuffles). Estimated flag-off cost 10-30 us per step (about 1,000 converted launches x one extra constant-cache access), below plan step 2's +-0.1 ms resolution; a compile-time gate for the check mode removes it. Waits: every converted definition waits first (correct); triggers are a performance concern only, since griddepcontrol.wait waits for the predecessor's completion and flush regardless of where it triggered. Legacy stream: cudaLaunchKernelEx with the attribute on stream 0 is defined (the attribute is opportunistic, no stream restriction documented); the probe must also run with a busy blocking stream (prompt lanes are blocking streams), fallback a redirected non-blocking decode stream with entry/exit event fences. Cargo PENDING (build slot held by GPU session Q), Python 333 OK (5 skipped). GPU order: probe (+ blocking-stream arm), plan step 2 (flag-off guard), identity + racecheck, bracket.
link: pdl-decode-2026-12-12.md
-->
# Review: programmatic dependent launch on the decode chains (`WW_PDL`), 2026-12-12

Independent CPU-only review of `feature/pdl-decode`, for whoever runs the [GPU plan](../../benchmarks/harness/plans/pdl-decode.md)
or merges the branch.

- Design: [PDL note](pdl-decode-2026-12-12.md).
- Plan: [pdl-decode](../../benchmarks/harness/plans/pdl-decode.md).
- No GPU, no container. SASS and resource usage from `cuobjdump` on the production-feature objects (`sm_120`,
  `recipe-prefill,flashinfer-prefill`) of the branch and of `main` built from identical sources.

## 1. Verdict and branches

**MERGE-with-fixes.** One small fix is pushed. No finding blocks the GPU plan. One item changes its order (§6): run
plan step 2, the flag-off guard, before the identity and the bracket.

| Branch | Commit | Content |
|---|---|---|
| `feature/pdl-decode` | `68df9995` | reviewed (base `0dbca445`) |
| `review/pdl-decode-rebased` | merge `89c1385a` | `origin/main` `70dfce51` merged. Conflicts in `src/runtime_flags.rs` (FLAGS 69 + 1 = 70), its tests, `gen_override.py` and the notes index. `CONFIGURATION.md`, `override.yml` and `docs/notes/README.md` regenerated |
| | `e89de801` | fix L1 (static check) |
| `review/pdl-decode` | this note | on top of the rebased branch |

## 2. Flag-off cost and identity (`WW_PDL=0`)

### 2.1 What changed in the binaries

- **Arithmetic and kernel set unchanged.** Of the functions present on both sides, every kernel whose SASS differs is
  one of the 26 converted definitions. Launch sites pass the old default arguments explicitly (`nullptr, nullptr,
  nullptr, 0`, `mx_project<…,1>`), and `round_output != 0` is the old implicit `int → bool`. Greedy identity holds by
  construction.
- **Per converted kernel, +4 to +20 SASS instructions** (106 converted instantiations: median +13; histogram
  +4:1, +7:2, +11:1, +12:17, +13:26, +14:8, +15:12, +17:3, +18:7, +19:13, +20:15). Example, `mx_sum`:

  ```
  LDCU UR4, c[0x3][URZ]          // ww_pdl_check_delay_ns
  ISETP.NE.U64.AND P0, …, UR4    // EarlyTrigger && delay
  UISETP.NE.U32.AND UP0, …, UR4  // if (delay)
  @P0 PREEXIT                    // check-mode trigger at entry
  ACQBULK                        // griddepcontrol.wait
  BRA.U !UP0, …                  // skip the spin
  … CS2UR SR_GLOBALTIMERLO loop (check mode only)
  … body …
  PREEXIT                        // ww_pdl_trigger()
  ```

- **One outlier:** `mix_update` (`native/residual.cu:397`) grew from 586 to 952 instructions. The compiler now emits
  warp-divergence fallback paths for the shuffles of `update_mix`'s 20-round loop (`BRA.DIV` 0 → 10,
  `WARPSYNC.COLLECTIVE` 0 → 40, `SHFL.IDX` 40 → 80). The fast path gains one `BRA.DIV` check per shuffle site; the
  slow copies are never taken. It is one small kernel per layer.
- **`griddepcontrol.wait` without the attribute:** `ACQBULK` returns at once when the grid has no programmatic
  prerequisite. The guide says only that it "will block until all primary kernels the secondary kernel is dependent on
  have completed and flushed results to global memory"; without the attribute there is no such kernel.
  `launch_dependents` (`PREEXIT`) with no programmatic dependent is a no-op.
- **The constant load is not hoisted off the critical path.** It is the second instruction of every converted kernel,
  issued beside the first parameter load, so a constant-cache hit costs little. But `ACQBULK` is ordered after the
  predicated `PREEXIT`, which depends on the load (`native/pdl.cuh:71`). So every converted kernel's body starts one
  constant-bank access later than on `main`. That is tens of cycles on a hit, an L2 round trip on a miss. Bank 3 is
  per TU, six lines in all, read by every converted kernel, so it should stay hot.

### 2.2 Registers and occupancy (`cuobjdump --dump-resource-usage`, 296 functions in the six TUs)

Nine functions changed; the other 287 are identical. Occupancy is for 128-thread CTAs on sm_120 (64 K registers,
48 warps, allocation in 8-register steps):

| Kernel | main → branch regs | Occupancy | On the production path? |
|---|---|---|---|
| `stable_dot<float, 8, 4/8/16>` (WS, `dense.cu`) | 93 → 96 | 96-register bucket both: 5 CTAs/SM, unchanged | yes (`WW_STABLE_DOT_WS=1`, R 8, TB 4), mode 5 |
| `stable_dot<bf16, 8, 4/8/16>` (WS grouped, `dense_grouped.cu`) | 94 → 96 | unchanged | yes (grouped dense) |
| `mx_project<true, 8, false>` | 78 → 80 | 80 bucket both, unchanged | head with 8 token tiles only (`WW_HEAD_TOKEN_TILES=8`, not production) |
| `mx_project<true, 8, true>` | 76 → 70 | 6 → 7 CTAs/SM (better) | same, not production |
| `stable_dot<float, false, 4>` (plain, `dense.cu:1124`) | 40 → 42 | **48 → 40 warps/SM (12 → 10 CTAs)** | only the non-WS fallback: mode-5 projections whose rows per group are not a multiple of 8, or `WW_STABLE_DOT_WS=0` |

- The hot kernels named in the brief are unchanged in registers: `mx_project<false, 1/2/4, *>`, `mx_sum` (plain and
  grouped), `route_topk_kernel` (both), `build_decode_descriptors(_fast)`, the hop poller, `prepare` /
  `expand_prepare(_v2)`, `qkv_prep`, `normalize_rows_v2`.
- **Not HIGH:** no occupancy change on the production configuration. The `stable_dot<float, false, 4>` drop is
  **Medium** only if a production mode-5 shape falls back. Plan step 2 shows it if it does (`stable_dot_ws_launches`
  against the projection count, or an nsys kernel list).

### 2.3 Flag-off cost statement

- **Estimate: 10–30 µs per decode step.** About 1,000 converted launches per GPU per step (≈ 25 per layer × 43
  layers; the first `WW_PDL=1` arm's `pdl_launches_last_step` gives the real count). Each costs ~10–15 extra issued
  instructions plus one constant-bank access ahead of the body, ~10–30 ns.
- **The host side is negligible:** two relaxed loads and a thread-local read per launch.
- **Plan step 2 cannot resolve this.** Its gate is C1 404k within ±0.1 ms, and 30 µs is ~0.25 % of a ~12.6 ms
  planning step. Step 2 can only catch a gross regression, such as a fallback shape hitting the occupancy drop.
- **If a cheaper default path is wanted** (recommended before promotion, not blocking): compile the check mode only
  into a test build (`-DWW_PDL_CHECK`). The production `ww_pdl_wait()` is then `griddepcontrol.wait` alone and the
  trigger `launch_dependents` alone, +2 instructions per kernel. The `mix_update` divergence paths should go too
  (needs a rebuild to confirm).
- **Runtime-only alternative:** move the check-mode trigger to after the wait. The constant load then overlaps
  `ACQBULK`. Check mode still amplifies: successors become resident during the 2 µs spin and the body.

## 3. Findings (ranked)

| # | Severity | Where | Finding | Status |
|---|---|---|---|---|
| M1 | Medium | `native/pdl.cuh:68-80` (all converted kernels) | Flag-off cost, §2: +4–20 SASS per converted kernel, the constant load ahead of `ACQBULK`, `mix_update` 586 → 952 instructions, `stable_dot<float,false,4>` 48 → 40 warps/SM. Estimated 10–30 µs per step, under plan step 2's resolution | Open: compile-time check-mode gate (§2.3), or accept and measure in step 2 |
| M2 | Medium | probe `native/pdl.cu:67`, plan step 0 | The probe tests an **idle** legacy stream. The legacy stream implicitly synchronizes with every *blocking* stream. Prompt-lane streams are blocking (`native/lanes.cu:79`, `cudaStreamDefault`), as is `recipe_prefill.cu:566`. While a lane has work queued, a legacy launch has a non-kernel dependency, and the driver may then serialize it fully. The probe can say "honoured" while mixed prefill + decode steps get little | Open: add a probe arm with a blocking stream carrying a kernel enqueued between primary and secondary (or a long kernel running throughout). Plan step 3's mixed run (#13) is the end-to-end check |
| M3 | Medium | plan steps 0–2 order | Merging the branch ships M1 to production even if the probe says "not honoured" (the flag is then inert). The flag-off guard is therefore the merge gate, independent of the lever's value | Open (plan): run step 2 right after the probe (§6) |
| L1 | Low | `src/pdl_tests.rs:137` `kernels()` | The scanner skipped only `__launch_bounds__(…)` before the kernel name. A definition written `__global__ void __maxnreg__(64) k(…)` (or `__cluster_dims__`) was taken for a declaration and dropped. If another overload of `k` parsed, the dropped one escaped the wait check (a false negative). No such definition exists today | **Fixed** (`e89de801`): any `__x__(…)` attribute is skipped; negative case "second definition behind another attribute" |
| L2 | Low | `native/pdl.cuh:96-110` | Check mode only: `ds_pdl_check_ns` is process-wide, so prompt-lane and drafter launches through `ww_launch` also sync the TU constant (`cudaMemcpyToSymbolAsync` on *their* stream) and spin. A constant update on a lane stream can race kernels of the same TU still in flight on the decode stream (which delay they read is undefined). Timing only: waits and arithmetic are unaffected, and the delay is 0 or 2 µs either way | Open: note only (debug mode) |
| L3 | Low | `src/pdl.rs` `parse`, runtime registry | `WW_PDL=check` is accepted at boot and through `/admin/flags` in production. Effect: ~2 µs spin per converted kernel, so roughly +2 ms per step, and early triggers. No wrong tokens. `/admin/flags` needs the API key | Open: accept (the boot line says "debug only"), or refuse `check` unless `WW_TEST_PACK`/a test env is set |
| L4 | Low | `src/model.rs:3623` | Arming is thread-local. Decode launches issued from another thread (e.g. a homes worker thread) stay plain. Not a correctness issue, but the counter is per arming thread | Open: read `pdl_launches_last_step` against the expected count in step 3 |
| L5 | Low | design note §2, "Trigger" column | The note says a trigger must follow the last global write. Correctness does not depend on it (§4.2), only performance: a CTA that triggers early lets successor CTAs occupy SMs while it still runs | Open: wording only |

## 4. Answers to the review questions

### 4.1 Flag-off cost and identity

§2. Arithmetic is unchanged; there is a code-size and latency cost, no occupancy change on the production
configuration, and one fallback kernel loses occupancy.

### 4.2 Wait placement under PDL semantics

- **(a) Reads before the wait:** none. The static check requires `ww_pdl_wait();` as the literal first statement of
  every definition of every `ww_launch`ed kernel, and all 26 comply (`stable_dot`, `mx_project`, `mx_sum`, `prepare`:
  all overloads and both TUs).
  - The only read before `griddepcontrol.wait` is `ww_pdl_check_delay_ns` (`__constant__`, bank 3), written only by a
    stream-ordered copy (a full dependency). Kernel parameters and `__grid_constant__` structs are also fine.
  - Device functions called first, `extern __shared__` declarations, `#if`-wrapped waits and macros: the
    `starts_with` rule rejects all of them (conservative: a `#if` before the wait fails the test).
- **(b) Mixed attribute / plain neighbours:**
  - A plain kernel after a triggering one waits for full completion.
  - An attributed kernel after a plain one overlaps only that kernel's tail and waits for it.
  - Transitivity holds because every attributed kernel waits before completing: a chain completes in stream order.
  - Event waits, copies, memsets and host functions between kernels stay full dependencies.
- **"Trigger as the last statement":** not a correctness rule.
  - `griddepcontrol.wait` waits for the prerequisite grid's **completion and flush**, not for its triggers. The
    trigger only lets the successor's CTAs be scheduled.
  - The trigger takes effect once every CTA of the grid has issued it or exited. A CTA whose thread 0 triggers while
    other threads still store (`hc_proj_sum`'s and `window_out_rot`'s early returns, `hop_poll_kernel`'s
    `threadIdx.x != 0` return at `native/hop.cu:177`, `qkv_prep`'s head blocks) is still correct.
  - No consumer depends on a trigger for data.
- **Cross-GPU readers:**
  - `hop_signal_kernel` waits, then `__threadfence_system()`, then releases. The flush guarantee of the wait replaces
    the kernel boundary it relied on before. The identity test's check arm exercises it in flag mode.
  - `hop_push_kernel` publishes after its own stores, inside one kernel, as on `main`.
  - Peer writes (`remote` in `prepare`, `route_topk`) are published by later signals or events that follow full
    completion.

### 4.3 Cross-GPU pollers and resident successors

- **Production mode:**
  - The poller's predecessor triggers at its end, so the poller (1 CTA × 32 threads) may sit resident at its wait for
    the tail of that kernel. That is negligible.
  - The poller triggers only after its spin, so no successor is resident while it polls. The hop side-stream push
    that the peer's progress needs never competes with waiting successors on this GPU.
- **Check mode:**
  - Kernels trigger at entry, so a chain of converted kernels can become resident one after another. Each launch
    still requires every CTA of the previous grid to be resident or done.
  - So the waiting CTAs before a poller belong to kernels whose predecessors are all resident and need no other
    stream. They drain, and the side push gets SMs: no deadlock, at most a delay.
  - The cascade stops at the poller, whose `EarlyTrigger = false`.
  - With grids of a few hundred CTAs (`mx_project`) on 188 SMs the delay is real, but check mode is a debug mode.

### 4.4 The legacy default stream

- **Defined, not refused.** `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization` on
  stream 0 is defined. The attribute "signals that the kernel will use programmatic means to resolve its stream
  dependency, so that the CUDA runtime should **opportunistically** allow the grid's execution to overlap with the
  previous kernel in the stream" (`driver_types.h`, CUDA 13.5). Neither the attribute nor the programming guide's PDL
  section names a stream restriction.
- **Worst case it is ignored**, and the waits are then no-ops. It cannot be incorrect. `pdl_refused` covers the
  error case.
- **Implicit synchronization:** a legacy launch also depends on every blocking stream's prior work. The engine's side
  streams are almost all non-blocking (hop side, HC side, upload, MoE, CP mirror), but the prompt-lane streams and the
  recipe-prefill batch stream are blocking (M2).
- **What the probe must show:**
  1. non-blocking: secondary entry before the primary's end (asserted today);
  2. legacy, idle: printed today, should be asserted or at least recorded as the go / no-go;
  3. legacy with a busy blocking stream: new arm (M2);
  4. in every arm, the post-wait stamp after the primary's end and the primary's stamp read back (asserted).
- **Fallback if legacy is not honoured:**
  - During the armed window, point `ds_capture_streams[d]` (the hook decode graphs and lanes already use) at a
    per-device non-blocking decode stream.
  - Add an event fence at entry (legacy → decode stream) and at exit (decode stream → legacy).
  - Audit every call inside the window that names the legacy stream explicitly (`nullptr`, `ds_lane_or_legacy()`
    outside a lane, synchronous `cudaMemcpy`), since those lose ordering with the decode stream. This is the note's
    "+3 days".
- **Why only legacy-stream hop pushes are converted:** `ww_launch` arms only `stream == ds_stream()`. The side-stream
  pushes (`dp.side`, non-blocking) are fed by event joins, which are full dependencies, so PDL could relax only the
  edge between consecutive side pushes. That is correct and leaves little on the table.

### 4.5 Graph refusal, check mode, counters

- **Refusal is complete for both flags.**
  - Boot: `pdl::configured` uses `decode_graph::mode()` and `WW_MOE_CUDA_GRAPH == "1"`, the same parse as the
    features.
  - Runtime: `condition_refusal` covers the view's `WW_DECODE_GRAPH` and the boot `WW_MOE_CUDA_GRAPH`. A MoE-graph
    boot already refuses every runtime change.
  - Tests: `graph_boots_refuse_pdl` and the runtime-flag test.
- **Check mode in production:** not refused (L3); timing-only.
- **Counters:** one thread-local increment per attributed launch, four relaxed atomics per step. Cheap.

### 4.6 Tests and plan

- **Static check:**
  - Conservative on `#if`, macros and calls before the wait: each fails the test.
  - A kernel name it cannot resolve at a `ww_launch` site fails ("names no __global__ kernel"). The raw attribute and
    `griddepcontrol` are banned outside `pdl.cu{h}`.
  - Remaining false-negative risks: an overload hidden behind an attribute (fixed, L1), and a new selector function
    returning an unlisted kernel (fails as "names no kernel" unless the selector's name matches a kernel). `ww_launch`
    is header-only, so every site is in a scanned `.cu`/`.cuh`.
- **Identity test (`cuda_pdl_decode_identity`):**
  - Covers ~2k and ~34k prompts, arms 0/1/check/0, ≥ 200 steps, tokens and target attention snapshot, and
    non-vacuity (launch count).
  - It cannot tell "honoured" from "attribute accepted but serialized". On a non-honoured legacy stream the check arm
    still exercises only the HC side stream.
  - So read the probe first: an identity pass on a non-honoured stream proves little about the waits.
- **Plan gates:**
  - G2 (≥ −0.2 ms/step or +1.5 %, both seeds), flat guards, racecheck and the mixed run are right.
  - Add `pdl_launches_last_step` against a hand count of the converted sites (L4).
  - Record the measured per-step launch count in the note so M1's estimate can be replaced by `launches × measured
    per-kernel cost`.

## 5. Tests run (CPU)

| Suite | Result |
|---|---|
| `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (rebased branch + fix) | **PENDING**: build slot held by the GPU session. Run when free: `WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff nice -n 10 cargo test --release --locked --features recipe-prefill,flashinfer-prefill` on `e89de801` |
| `python3 -m unittest discover -s tests` | 333 OK (5 skipped) |
| `gen_configuration.py --check`, `gen_notes_index.py --check`, `check_names.py` | clean |
| `cuobjdump` resource usage / SASS, branch vs `main` | §2 |

## 6. GPU test order

1. **Probe** `cuda_pdl_probe` (5 min), with the blocking-stream arm if added (M2). A non-blocking failure stops
   everything.
2. **Plan step 2, the flag-off guard** (new image at `WW_PDL=0` against the production image, C1 / plan1, ~45 min).
   This is the merge gate whatever the probe says (M3). A regression beyond the control spread means the compile-time
   gate (§2.3) before anything else.
3. **Identity + racecheck** (plan step 1). Meaningful for the decode stream only if the probe said "honoured".
4. **Held warm bracket** (plan step 3) only if the probe said "honoured". Add the mixed run's `pdl_launches_last_step`
   and, if possible, one nsys capture of a planning step to confirm overlap (launch gaps between converted kernels
   below ~0.3 µs).
