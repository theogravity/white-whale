<!-- status: rejected
conclusion: Status 2026-12-20: rejected (WW_ROUTE_SPLIT flat, not kept), not merged; reopen only with a lever that shortens the peer expert phase. The 60k per-request lead is the ledger open item. Measured 2026-12-20 (session prompt-route-host-path, two GPU sessions): WW_ROUTE_SPLIT not shown, not kept. Per wide prompt layer the host took 1.17 ms from the routes to the peer's hot launch, 0.54-0.57 ms of it building, sorting and splitting all 73,728 routes. Mode 1 (decode per device, the peer's on its per-layer worker thread) flat: the fresh worker ran the decode 3-4x slower, the peer gained 0.09 ms. Mode 2 (both lists on the engine thread) moved the peer's first expert kernel 0.31 ms earlier per layer, but the peer is compute-bound: the layer end moved 0.17-0.29 ms (0.4-0.7 % per chunk), flat in the timed arms. Identity holds everywhere (GPU test, hashes, planning 61da3309f2d4, 0 of 3,040 verify mismatches). Found: the 60k-only gap against vLLM is per-request step structure (decoder passes at the prefix store points, the tail step; estimate ~10 % of 60k TTFT vs ~4.5 % at 196k), not the per-layer route path.
link: ../../benchmarks/reports/prompt-route-host-path-20261220.md
-->
# Prompt route host path (2026-12-20)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/prompt-route-host-path` (not merged).

> **GPU result (2026-12-20, [session report](../../benchmarks/reports/prompt-route-host-path-20261220.md)):** not
> shown, not kept. Identity holds; both modes flat. Mode 2 moved the peer's experts 0.31 ms earlier per layer, the
> layer end 0.17–0.29 ms: the peer is compute-bound. [Section 7](#7-results-2026-12-20).

Design study for whoever works on cold-prefill TTFT against vLLM. It covers the host's work in a wide prompt layer
between the GPU router's read-back and the expert launches, and asks whether it explains the 60k shortfall.

- Branch: `experiment/prompt-route-host-path`, from `main` `aea8abf9` (production `white-whale:3688164`, five
  prompt-path flags on).
- Plan: [prompt-route-host-path](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/harness/plans/prompt-route-host-path.md).
- Cold prefill against vLLM before this study (session router-early-fp8-push, same host settings): 60k 14,609 vs
  15,501 tok/s (−5.8 %), 196k +1.1 %, 505k +5.7 % ([BENCHMARKS.md](../../BENCHMARKS.md)).

Inputs:

| Input | What it gives |
|---|---|
| Capture NAB2 (owner-window session, `WW_ROUTE_READ_SM=1` + `WW_HOT_BEFORE_COLD=1`, one cold ~196k prompt) | CUDA API rows with thread ids: the host sequence per layer. Not committed (it embeds the key) |
| [`host_route_segments.py`](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/results/agents/prompt-route-host-path-20261220/analysis/host_route_segments.py) | per-layer segments from those rows; output `NAB2-segments.txt` next to it |
| [Router-early report §2.4](../../benchmarks/reports/router-early-fp8-push-20261219.md) (capture NX2, production flags) | the peer's first expert kernel 1.57 ms after the top-k, the x push done at 0.65 ms |
| [`step_structure.py`](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/results/agents/prompt-route-host-path-20261220/analysis/step_structure.py) on the sync-diet session's per-chunk log (`round2/N2.server.log`, `WW_PREFILL_TIMING=1`) | per-step times of one cold 195,753-token prompt; the step plan per prompt size |
| `route_host_bench` (CPU test in `src/moe.rs`, `--ignored --nocapture`) | CPU time of each host step for one 12,288-row layer |

## 1. Host timeline per layer

Medians of 184 layers of NAB2, ms. t = 0 at the end of `route_topk` on GPU 0:

| Event | t | Segment |
|---|---:|---:|
| Routes on the host (the read-back wait returns) | 0.28 | — |
| First capacity query (`cudaMemGetInfo`) | 0.85 | 0.57 ms of CPU, no CUDA call: `routes_from_gpu` (decode, counting sort, ranks), the partition by device, the retired-buffer drops |
| Last capacity query ends | 0.94 | 0.09 ms: both devices' `Placement::prepare` |
| GPU 0's hot group launched (`recipe_rows`) | 1.17 | 0.20 ms: the plan's peer count, the worker spawn, `group_lists` of the first slice, the descriptor upload |
| Peer worker's first CUDA call | 1.27 | — |
| Peer's hot group launched | 1.48 | 1.17 ms after the routes reached the host |

- GPU 0 is not held by the host: its shared expert runs until ~2.7 ms, so its hot group starts at ~3.2 ms anyway.
- The peer is. With production's flags (capture NX2) the x push ends at 0.65 ms and the peer's first expert kernel
  starts at 1.57 ms: the peer waits ~0.9 ms per layer for the host.
- The peer's experts end the MoE phase (2.0 ms after GPU 0's in capture P1), so the peer's start moves the layer end.

### 1.1 Share of a 60k chunk

| Quantity | Value |
|---|---|
| Full-row MoE layers per 12,288-row chunk | 20 |
| Chunk wall at 60k (4.11 s / 4.9 chunks; includes the per-request steps of §2) | ~0.84 s |
| Host route path to the peer's launch, per chunk (1.17 ms × 20) | 23 ms, 2.8 % |
| Of it on the peer's critical path (≤ 0.9 ms × 20, NX2) | ≤ 18 ms, ≤ 2.2 % |

- The same share applies at every prompt size: the path costs the same per chunk at 60k and at 505k. It cannot be
  the reason 60k trails vLLM while 196k and 505k lead.

## 2. What makes 60k different: per-request steps

A fit of TTFT against prompt tokens over the three sizes (quadratic, exact through three points) gives White Whale
an intercept of 0.44 s against vLLM's 0.11 s. White Whale's per-token slope is lower (60.5 vs 61.6 µs per token).
The 60k gap (0.24 s) is a cost per request, not per chunk.

The per-step log of one cold 196k prompt shows where it comes from. Production runs `WW_PREFILL_BOUNDED_REPLAY=1`.

- A step that ends at a prefix store point, or near the prompt's end, runs the decoder layers 21–39
  (`skip_decoder=false`). The others skip them.
- Store points: the powers of two from 12,288, the last full chunk, the last 64-token block (`checkpoints()` in
  `src/model.rs`).
- The prompt's last fewer-than-64 tokens are their own step, a full 40-layer pass.

| Step kind (sync-diet N2 log, 2026-12-17 image) | Cost |
|---|---|
| Decoder step, extra over the neighbouring skip steps | 48–100 ms, median 80 ms (4 pairs) |
| Tail step (41 rows) | 97 ms, plus 53 ms of host gap before it |
| Gap before the last-full-chunk store step | 59 ms |

| Prompt (tokens) | Steps | Decoder steps (incl. the tail) | Tail rows |
|---|---:|---:|---:|
| 60,050 | 6 | 5 | 18 |
| 195,738 | 17 | 7 | 26 |
| 504,976 | 43 | 9 | 16 |

Estimate of the per-request part (decoder steps × 80 ms + tail 97 ms), against today's TTFT:

| Prompt | Estimate | Share of TTFT (4.11 / 12.74 / 34.10 s) |
|---|---:|---:|
| 60k | ~420 ms | ~10 % |
| 196k | ~580 ms | ~4.5 % |
| 505k | ~740 ms | ~2.2 % |

- The 60k column pays ~5.5 points more than 196k. The 60k and 196k results against vLLM differ by 6.9 points
  (−5.8 % vs +1.1 %).
- Estimate only: the step costs come from a 2026-12-17 image without chain fusion and the x-push lever. No per-step
  log of production exists.
- Levers there are not route-path work. Section 6 lists them as an open item.

## 3. Candidates for the route path

| Candidate | What it removes | Estimate per layer (peer) | Effort, risk |
|---|---|---:|---|
| (a) GPU-built descriptors (`WW_GPU_PROMPT_DESC`, exists) | the whole host path | ≤ 1.2 ms, but the launch waits for a counts read-back or runs padded upper bounds | Large. The code predates hot-before-cold, the fused finish, the BF16 output, the x push per slice and resident-first; it is boot-only and refused with lanes. Rounds c46-cold28–30: padded launch +20 %, counts wait a wash |
| (b) Overlap the two devices' descriptor builds | — | 0 | Already done: `WW_PROMPT_THREADS=1` builds and launches the peer's groups on a worker thread |
| (c) Descriptor templates with counts patched | part of `group_lists` | ≤ 0.1 ms | `group_lists` of the first slice takes ~0.1 ms; most of its work is per row, so a template saves little |
| (d) Hot group before the cold descriptor work | the cold list writes | ~0 | The cold rows are written in the same pass; `WW_HOT_BEFORE_COLD` already orders the launches |
| **(e) Per-device decode from the read-back** (built) | the 0.57 ms build, sort and split of all routes; the plan's count pass | ~0.35–0.4 ms | Small: host code only, the same lists by construction, CPU-testable |

## 4. Built: `WW_ROUTE_SPLIT`

| Value | What the host does after the read-back |
|---|---|
| `0` (default) | today: `routes_from_gpu` builds all 73,728 routes, counting-sorts them by expert, assigns ranks; the partition copies them into the two devices' lists; the plan counts the peer's again |
| `1` | `route_counts` (one pass: routes per expert, the same checks). The sizes and the distinct experts per device come from the counts. The worker thread decodes the peer's list from the read-back (`side_routes_into`) and launches; the engine thread decodes GPU 0's in parallel. Each device keeps its list buffers across layers (`DeviceCache::route_split_buf`) |
| `verify` | `1`, then both lists are also built today's way and compared field by field (weights by bits). `/metrics` `route_split_verified` / `route_split_mismatches`; a difference is logged |

- Applies on the GPU-router branch of the threaded full-slot prompt path with whole-layer groups. That is every wide
  prompt layer in production. It is off with `WW_MOE_STATS`, `WW_EXPERT_STATS` and `WW_ROUTER_VERIFY`, which read
  the combined list.
- Runtime flag, read once per prompt MoE layer. No memory and no state across layers.
- Not a prefix-namespace flag: the descriptors are the same (CONTRIBUTING, "Prefix-tier epoch").

### 4.1 Identity argument (the same descriptors by construction)

- **Order.** Today's list per device is the partition of the expert-major, token-ascending list. `side_routes`
  places each route of a side expert at that expert's next slot, visiting tokens in ascending order and a token's
  picks in pick order. This is the same stable counting sort restricted to one side.
- **Ranks.** `order_routes` gives a route the count of its token's earlier routes in expert-major order. That is the
  number of the token's experts with a smaller id, plus earlier picks of the same expert (a repeat). `side_routes`
  computes exactly that from the token's row, pairwise.
- **Two passes.** The decode first compacts this side's picks in token order without a branch (the side test is a
  coin flip per pick), then scatters them by expert. The scatter visits them in token order, as above.
- **Read-back changed since the counts.** Impossible here (§ "Reads of the read-back"); the decode still checks it:
  more picks than counted stop before the buffer end, and every expert's range must be filled exactly, else it
  panics instead of returning a partly written list.
- **Weights.** The same f32 from the read-back.
- **Capacity.** `Placement::prepare_for` and `can_reuse_capacity_for` take the row count and the distinct experts
  from the counts. They are the bodies of `prepare` / `can_reuse_capacity`, which now call them with the same values
  taken from the list.
- **Plan.** For whole-layer groups the loop gives one entry, (0, local rows, 0, peer rows, 8). The split path pushes
  exactly that.
- **Reads of the read-back.** The pinned buffer is written only by the next router read of the same device, after
  this layer's groups are issued and the worker joined. Both threads only read it.
- **Unchanged:** `group_lists`, the slices (`WW_PROMPT_GROUPS`), the uploads, the kernels, the reduce metadata (built
  from the peer's list after the join, as today).

### 4.2 CPU cost (bench) and expected timeline

`route_host_bench` (one 12,288-row layer, 384 experts, medians of 40; run in the build wrapper's scope beside a GPU
session, so absolute times vary 2–3× between runs; compare within a run):

| Step | Today (ms) | `WW_ROUTE_SPLIT=1` (ms) |
|---|---:|---:|
| `routes_from_gpu` (both devices) | 0.249 | — |
| Partition by device | 0.149 | — |
| The plan's peer count | 0.101 | — |
| `route_counts` | — | 0.021 |
| One device's list (each thread, in parallel) | — | 0.146 |
| **The peer's list exists after** | **0.50** | **0.17** |
| `group_lists` of one device's whole list (unchanged) | 0.125 | 0.125 |

- A standalone micro-benchmark of the decode loop picked the two-pass form: a direct scatter with a branch per pick
  took 0.30 ms per side, the branch-free compaction plus scatter 0.13 ms.
- The first versions allocated the list per layer: 0.45 ms per side, mostly page faults of the fresh 1.2 MB list.
  Today's path pays the same (four vectors of 1.2–2.4 MB per layer); NAB2's 0.57 ms segment includes them.

Expected timeline (estimates; NAB2 basis):

| Event, ms after the routes reach the host | Today | `WW_ROUTE_SPLIT=1` |
|---|---:|---:|
| Route decode, sort, split, count | 0.57 | ~0.05 (counts) |
| Capacity queries, staging, spawn | 0.29 | 0.29 |
| Peer list decode on the worker | — | ~0.15 |
| Peer hot launch | 1.17 | ~0.8 |

- The peer's first expert kernel would move ~0.35–0.4 ms earlier per layer, while the push still ends first (0.65 ms
  after the top-k). Over 20 layers: 7–8 ms per ~0.84 s chunk, about −1 % cold TTFT at every size. This is an
  estimate.
- The gain is at the edge of the ~1 % noise band. The captures of the plan (NC / NX) check the mechanism even if the
  timed arms cannot separate it.

## 5. Tests

| Test | Kind | What |
|---|---|---|
| `route_split_tests::side_lists_equal_the_partitioned_routes` | CPU | 1–12,288 tokens, with and without repeated experts in a token, six side tables, three seeds: `side_routes` equals `routes_from_gpu` + partition field by field (weights by bits, incl. −0 and a NaN payload); the distinct experts from the counts equal those from the list |
| `route_split_tests::counts_reject_what_the_full_decode_rejects` | CPU | the shape check and the same error text for an expert id out of range |
| `route_split_tests::a_read_back_that_changed_since_the_counts_panics` | CPU | a read-back that no longer matches its counts panics instead of returning a partly written list |
| `owner_window::tests::route_split_parse_is_strict`, `runtime_flags::tests::route_split_switches_at_runtime` (+ the registry's value list) | CPU | parse; `/admin/flags` boundary, reset, refusal |
| `route_host_bench::route_host_path_timing` | CPU, ignored | the host step times of one 12,288-row layer, today's path and the split |
| `batch::tests::cuda_route_split_matches` | GPU, ignored | production settings; modes 0 / 1 / verify / 0 after a discarded pass: peer x landing, h and x digests at every fused boundary, greedy tokens, KV + DSpark snapshots; split and verify counters; 0 mismatches |

## 6. Not verified

- Every timing of §4.2: NAB2 predates chain fusion and the x push per slice. No capture of production's host path
  exists; NX2 had no thread-level analysis.
- The step costs of §2 on the production image.
- Whether the decoder steps at the 12,288 and 24,576 store points could be dropped for cold prompts without changing
  the output. The plan sequence decides the arithmetic ("a restore is identical to cold prefill only where the whole
  sequence of these plans is", `plan_step`), so this needs its own identity study. It would also change which
  prefixes are stored.

## 7. Results (2026-12-20)

### 7.1 Session 1: mode 1

Image `white-whale:4e73b4d`, 08:28–08:58 PST; [report](../../benchmarks/reports/prompt-route-host-path-20261220.md). Identity holds; cold TTFT flat (60k −0.7 / −0.4 %,
196k −0.3 / −0.1 %, 505k +0.4 % against C2); warm c1 flat.

Captures, per-layer medians in ms after `route_topk` on GPU 0 ([`NC-segments.txt`](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/results/agents/prompt-route-host-path-20261220/analysis/NC-segments.txt),
[`NX-segments.txt`](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/results/agents/prompt-route-host-path-20261220/analysis/NX-segments.txt), the
NVTX split from `analysis/nvtx_worker.py`):

| Event | NC (control) | NX (mode 1) |
|---|---:|---:|
| Routes on the host | 0.30 | 0.33 |
| CPU from the routes to the first capacity query | 0.54 | 0.03 |
| Worker spawned (`ep_groups` on the engine thread) | 1.08 | 0.47 |
| GPU 0's hot group launched | 1.18 | 0.72 |
| Peer hot group launched | 1.49 | 1.40 |
| Peer hot kernel starts | 1.50 | 1.41 |
| Spawn → hot group, engine thread | 0.08 | 0.22 |
| Spawn → hot group, worker thread | 0.37 | 0.87 |

- §1 holds on production: the peer's hot kernel starts as soon as it is launched (1.50 vs 1.49 ms), so the host is
  the floor.
- Mode 1 removed the 0.54 ms on the engine thread as designed, and GPU 0 launched 0.46 ms earlier. GPU 0 is not
  critical.
- The peer gained only 0.09 ms. The worker is a new thread per layer: it needs 0.37 ms from its spawn to its hot group
  for work the engine thread does in 0.08 ms. With the decode added it needed 0.87 ms, for 0.22 ms on the engine
  thread. A fresh thread runs that work 3–4× slower (likely a cold core and cold caches; not measured further).
- Next variant: `WW_ROUTE_SPLIT=2` decodes both lists on the warm engine thread, the peer's before the spawn. Estimate:
  the peer's list at ~0.66 ms, its hot group at ~1.0 ms (−0.45 ms per layer, about −1 % cold TTFT). Measured in
  session 2 ([plan §7](https://github.com/theogravity/white-whale/blob/experiment/prompt-route-host-path/benchmarks/harness/plans/prompt-route-host-path.md#7-second-session-ww_route_split2-amendment-2026-12-20-before-its-gpu-time)).
- A persistent worker thread would remove the remaining 0.29 ms of start-up per layer (spawn → hot 0.37 against
  0.08 ms). Not built.

### 7.2 Session 2: mode 2

Image `white-whale:b96a8a1`, 09:50–10:17 PST; [report §3](../../benchmarks/reports/prompt-route-host-path-20261220.md#3-session-2-ww_route_split2).
Identity holds; cold TTFT flat (60k +0.7 / +0.4 %, 196k +0.0 / −0.1 %, 505k −0.3 % against C2).

| Event, ms after `route_topk` (medians) | NC2 (control) | NX2 (mode 2) |
|---|---:|---:|
| Peer's first expert kernel | 1.49 | 1.18 |
| Peer MoE end | 12.76 | 12.58 |
| Layer end (last `finish_peer` slice) | 16.85 | 16.55 |
| Peer expert busy | 10.47 | 10.43 |

- The mechanism of §4 holds: −0.31 ms on the peer's start. The estimate of §4.2 assumed the peer's start moves the
  layer end one for one. It does not: the peer is compute-bound for 10.4 ms of an ~11 ms span, and its end moved
  0.18 ms. The layer end moved 0.17 ms (mean) to 0.29 ms (median), 0.4–0.7 % per chunk.
- So the host route path is no longer worth more than ~1 %. Reopen only together with a lever that shortens the
  peer's expert phase itself (the expert split between the GPUs, the cold uploads it waits for).
- The 60k gap: §2. Its levers are per-request (store points, the tail step), not per layer.
