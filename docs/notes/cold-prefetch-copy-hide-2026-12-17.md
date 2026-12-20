<!-- status: rejected
conclusion: Rejected 2026-12-17 (session cold-prefetch-copy-hide). The static-cold-set premise is false (~640 of the 2,108 cold-plan experts of layers 0-20 get rows per 12,288-row chunk, ~16 per layer per GPU), so WW_COLD_PREFETCH_LAYERS (built, runtime, default 0) predicts each layer's set from the previous chunk: 70 % of uploads arrive prefetched, 82 % of prefetches are read, outputs identical. But uploads moved into the attention / owner-only window collide with that window's peer copies on the shared host PCIe fabric (P2P 1->0 link 119 -> 181 ms, exposed 48 -> 96 ms per chunk): cold 60k / 196k TTFT +6.3 / +4.8 % (prefetch), +4.5 / +5.9 % (with copy hiding); copy hiding alone flat (-0.2 / +1.0 %).
link: ../../benchmarks/reports/cold-prefetch-copy-hide-20261217.md
-->
# Cold-expert prefetch and copy hiding (2026-12-17)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/cold-prefetch-copy-hide` (not merged).

> **GPU result (2026-12-17, [session report](../../benchmarks/reports/cold-prefetch-copy-hide-20261217.md)):** rejected.
> Identity holds and the prediction hits 70 % of uploads, but the moved uploads slow the attention-phase peer copies:
> TTFT +4.5 to +6.3 %. Section 8.

Design study for prompt-path lever "upload each layer's cold experts a layer ahead, then re-enable the r80 copy
hiding". For whoever works on prefill overlap. Branch `experiment/cold-prefetch-copy-hide` (from `main` `11c29c75`).
Sections 1–6 were written before the GPU bracket; results go in section 8.

Background:

- vLLM leads cold single-prompt TTFT on the 1214 pack at the 225 W CPU cap by 10–18 %
  ([BENCHMARKS.md](../../BENCHMARKS.md), session cmp-1214).
- r80 built `WW_PREFILL_COPY_HIDE` ([copy-hiding note](prefill-copy-hiding-2026-12-08.md),
  [r80 §5.1](../../benchmarks/reports/r80-prefill-round-20261208.md#51-copy-hiding-x1-x4-xs16-xn)): exposed P2P
  −32 ms per chunk, but exposed H2D +41 ms, because the moved x push now overlapped the cold-expert ring uploads.
  Rejected on that contention.

## 1. Fresh profile: one cold 196k prompt on production

| Item | Value |
|---|---|
| Image | `white-whale:latest` = `white-whale:c39f589` (v1.3.0), 1214 pack, harness production settings + pins |
| Host | CPU cap 225 W (`power1_cap` 225000000), GPU clocks stock (max SM 3090 MHz, power limit 600 W); Xid 0 before and after |
| Run | `prof.sh` (raw data below): 5k warm-up, cold `62000,602042` (195,738 tokens) under `nsys launch -t cuda,nvtx`, 8 s capture from +5 s; then cold `62000,5818` (195,668 tokens) untraced |
| TTFT | 14.99 s traced, 14.92 s untraced (session cmp-1214: 14.65 / 14.90 s); content hashes `0875c8c13364` / `9cd7e4e2545f` = cmp-1214 |
| Analysis | `nsys_prefill.py` (8 full chunks, positions 74k–160k), `h2d_phase.py` (cold uploads by device phase), `prefill_timing.py` |

Raw data: [results/prof/](https://github.com/theogravity/white-whale/tree/experiment/cold-prefetch-copy-hide/benchmarks/results/agents/cold-prefetch-copy-hide-20261217/prof/) (the capture stays in
`/tmp`: it embeds the key).

### 1.1 Per chunk (mean of 8 full chunks, ms)

| | This profile (117k, 1214) | r78 (218k, 1017) | r78 (52k) |
|---|---:|---:|---:|
| Wall | 900 | 1019 | 907 |
| GPU 0 busy / GPU 1 busy | 612 / 494 | 741 / 613 | 632 / 506 |
| Both busy | 369 | 493 | 387 |
| GPU 0 alone / GPU 1 alone | 243 / 125 | 248 / 121 | 245 / 120 |
| Neither busy | 163 | 158 | 156 |
| Of which a copy runs | 123 | 133 | 133 |

Kernel families (ms per chunk, GPU 0 / GPU 1):

| Family | This profile | r78 218k |
|---|---:|---:|
| Routed experts | 188 / 218 | 192 / 216 |
| Attention core | 118 / 119 | 119 / 119 |
| Dense GEMMs | 82 / 50 | 84 / 51 |
| Residual / hyper-connection | 76 / 2 | 70 / 2 |
| TP / peer reduce | 60 / 34 | 60 / 34 |
| Quantise / pack | 50 / 35 | 48 / 35 |
| Indexer | 28 / 36 | 132 / 142 |
| Shared expert | 11 / 0 | 11 / 0 |

Copies (link ms per chunk; exposed = no kernel on either GPU):

| Copy | MB | Link ms | Exposed ms |
|---|---:|---:|---:|
| P2P 0→1 (x push, `wo_b` half, head-parallel mirror, layer-20 hand-off) | 6,622 | 122.7 | 63.3 |
| P2P 1→0 (collect, attention-output halves, `wo_b` half, Engram return) | 6,433 | 119.4 | 47.6 |
| H2D GPU 0 (cold experts + descriptors) | 4,824 | 88.1 | 15.8 |
| H2D GPU 1 | 4,273 | 75.2 | 12.7 |
| D2D GPU 0 / GPU 1 | 4,032 / 4,028 | 5.1 / 5.0 | 4.0 / 3.9 |

Host split (`WW_PREFILL_TIMING`, untraced prompt, 17 chunks): 876 ms per chunk, attention 120 ms, MoE 705 ms
(`ep_cold` 238, `ep_groups` 225, `ep_hot` 126 in the traced chunks), layer-20 move 14 ms.

### 1.2 What changed since r78 / r82

- **Indexer v2** (with FP8 and sampled top-k): indexer kernels 28 / 36 ms at 117k against 132 / 142 ms at 218k in
  r78. Most of the position-dependent cost is gone; the chunk is now ~900 ms nearly flat in position (874–1016 ms).
- **Async prefix stores** (`WW_PREFIX_STORE_ASYNC=1`): the inter-chunk gaps are 0–0.2 ms except at checkpoints
  (33 ms at 98,304).
- **Sliced Engram return** (`WW_ENGRAM_RETURN_SLICED=1`): P2P 1→0 exposed 47.6 ms against r78's 54.4 ms for the same
  copy set.
- **Unchanged:** routed experts, attention core, dense, residual and reduce families are within 5 ms of r78; the
  neither-busy time is the same 156–163 ms; copy-only time 123 ms (r78 133).

### 1.3 Cold uploads in the chunk (`h2d_phase.py`, ms per chunk)

| | GPU 0 | GPU 1 |
|---|---:|---:|
| Cold-expert copies (13.3 MB each) | 354 | 318 |
| Per wide layer (21) | 16.8 | 15.2 |
| Link time | 83.8 | 73.9 |
| … while this GPU runs expert kernels | 31.7 | 35.3 |
| … while it runs other kernels | 23.5 | 0.0 |
| … while this GPU is idle | 28.6 | 38.6 |
| … with neither GPU busy (exposed) | 12.2 | 12.1 |
| Inbound P2P link time | 119.4 | 122.7 |
| Inbound P2P overlapping cold uploads | 0.0 | 0.0 |
| Inbound P2P exposed | 47.6 | 63.3 |

- All cold uploads run inside the MoE phase: a group's uploads start when the host launches it, after the routes.
- Today they never share the inbound link with P2P: the x push (0→1) ends before the routes arrive, and the collect
  (1→0) starts after the experts. Copy hiding (r80) moved the push behind the routes, onto the uploads.
- 28.6 / 38.6 ms per chunk a GPU sits idle while its cold uploads run: the cold group waits for them.

Prefill-timing counts (both GPUs, untraced prompt): `cold_from_host` 566–666 per chunk on chunks that skip the
decoder layers (750–990 on checkpoint chunks, which also run layers 21–39 on 128 rows), `cold_from_cache` 16–161
(resident-first reads; falling as the prompt goes on).

## 2. Is the cold set of a layer static? No

The premise: a 12,288-row chunk touches every expert, so a layer's cold set is known without its routes.

| Quantity | Value | Source |
|---|---:|---|
| Cold-plan experts, layers 0–20 (both GPUs) | 2,108 (59–155 per layer) | `plans/cold-planning-1214.json` |
| Cold experts with rows per full chunk (host + cache) | ~640 (566–666 + 16–50) | prefill-timing |
| Share of the plan that gets rows | ~30 % | — |
| Cold uploads per layer per GPU | 15–17 | §1.3 |
| Ring | 256 slots × 13.3 MB = 3.3 GiB per GPU (`WW_COLD_RING`), allocated at the first cold group | `src/moe.rs` `cold_ring` |

- Why: the plan's cold experts are the rarely routed ones (prompt cold share 0.7–4.6 % of routes over 32 % of the
  experts). At 12,288 × 6 routes a cold expert expects a few rows per chunk, so ~70 % get none.
- Uploading the whole non-resident plan set would move ~1,000 × 13.3 MB = 14 GB per GPU per chunk: ~245 ms of link,
  more than the chunk's attention phase. Not viable.
- So the set must be predicted. Without the routes the best available signal is history: the cold experts the same
  GPU ran from the ring at the same layer in the previous wide chunk. Consecutive chunks of one prompt route alike
  (same text statistics), but how much of a sparse cold set repeats is unknown: the bracket measures it
  (`/metrics` `cold_prefetch` hits / late / unused).
- An exact alternative exists only at router time (the routes are read back ~2.5 ms before the groups start), which
  is the window the uploads already use.

## 3. Design (`WW_COLD_PREFETCH_LAYERS`, built)

| Part | Where | What |
|---|---|---|
| Flag | `src/moe/cold_prefetch.rs` | `0` off (default), `1`, `2`: lead in layers. Runtime-switchable (`/admin/flags`); read at each prompt layer's attention start and per cold batch |
| Hook | `src/batch.rs` before `attend`; `moe::prefetch_cold_layers` | On both GPUs: at layer 0 a new history generation; release prefetches of layers already run; prefetch `layer + lead` (at layer 0 also `0..lead`) up to the last wide layer (20 with bounded replay). Only chunks ≥ 4,096 rows, `WW_COLD_PROMPT=1`, not with `WW_PROMPT_LANES=2` |
| Prediction | `State::record` / `plan` | Per GPU and layer, the ring experts of the last chunk in which the layer ran |
| Ring slots | `State` (host) | The host now picks every slot on this path: reserved slots of pending prefetches are skipped by late uploads; when the ring is short, other layers' pending prefetches give their slots up |
| Prefetch copy | `ds_cold_prefetch` (`native/recipe_prefill.cu`) | Second copy stream per cold stream (`pf`, registered via `ds_create_stream`), gated on an event recorded on the GPU's legacy stream at the attention start; per slot waits `slot_free`; records `pf_ev[layer % 4]` |
| Late copy | `ds_cold_copy_slots` | As `ds_cold_stage`, into host-named slots; waits `pf_ev[tag]` for a slot whose last writer was an unconsumed prefetch |
| Group | `ds_recipe_group_cold_slots` | Same group as `ds_recipe_group_cold`; waits `copied` (late copies) and the prefetch events of its hits; records `slot_free` for exactly its slots |
| Counters | `/metrics` `cold_prefetch` | `prefetched`, `hits`, `late`, `unused`, `short`, `batches` (absent until the flag was on) |

Event order (lead 1, GPU g, layer L):

```
legacy(g):   ... L-1 experts | record pf_start | L attention ... L router, shared expert | wait done | L+1 attention
pf(g):       wait pf_start, [wait slot_free(s)], copy predicted(L+1) -> reserved slots, record pf_ev[(L+1) % 4]
copy(g):     (at L+1's group) late experts -> free slots [wait slot_free, wait pf_ev of an abandoned slot], record copied
cold(g):     wait ready(legacy), wait copied, wait pf_ev[(L+1) % 4], S8B group, record slot_free(slots), done
```

Exactness: every expert runs the same S8B kernels on the same 13.3 MB of pinned bytes, in the same batches
(`cold.chunks(WW_COLD_RING)`), whichever stream copied it; outputs are per routed row. So outputs are bit-identical
by construction; no prefix-tier epoch bump, not a prompt-numerics flag. The default path keeps its calls
(`ds_cold_stage`, `ds_recipe_group_cold`); `ds_cold_stage` gains one test of an empty vector.

Slot reuse rules (CPU tests in `src/moe/cold_prefetch.rs`):

- A reserved slot is never handed out until its prefetch is consumed or dropped.
- A consumed slot stays reserved until its group is launched; its next writer waits `slot_free`.
- A dropped (unused) slot's next writer on the copy stream waits the prefetch event; on the prefetch stream it is
  ordered already.
- Pending prefetches of earlier layers or earlier chunks are dropped at the next hook; at most `lead + 1` layers are
  pending, so the four tags never collide.

## 4. VRAM budget

| Item | MiB per GPU |
|---|---:|
| Cold ring (existing, 256 slots) | 3,390 (unchanged) |
| Prefetch stream + 5 events | ~0 |
| New allocations | 0 |

The ring already holds 15× a layer's cold uploads, so two layers in flight fit without growing it. The VRAM floor
is measured in the bracket (`nvidia-smi` sampler), expected unchanged.

## 5. Expected effect (estimates, ms per 12,288-row chunk)

Let *h* be the hit share of today's uploads (prefetched and read).

| Arm | Expected | Reasoning |
|---|---|---|
| Prefetch alone | −0 to −12 | At best removes the 12 ms of exposed upload time and part of the 29–39 ms each GPU waits for uploads; costs the unused prefetches' link time during attention (P2P is also busy then) |
| Copy hide alone (r80 control) | ±0 | r80: P2P −32, H2D +41 |
| Prefetch + copy hide | −32 + (1 − h) × 41, i.e. −12 at h = 0.5, −28 at h = 0.9 | Copy hide's P2P gain minus the contention left by late uploads |

The gate (≥ 4 % TTFT at 60k and 196k, ~36 ms per chunk) needs h near 1 and no attention-phase cost; this is
unlikely unless history predicts the sparse cold sets well.

## 6. Risks and gates

- **Prediction quality** (main risk): reported as hits / late / unused per arm.
- **Attention-phase contention:** head-parallel attention moves P2P traffic in both directions; prefetches share the
  inbound link with it. Measured as attention-phase time in the nsys window.
- **Ordering bugs:** a slot overwritten while read gives wrong outputs, so the identity gate decides (cold prompts
  hash-identical to control, planning `61da3309f2d4`).
- **Copy engines:** a third copy stream may serialise behind the others on the same engine; nsys shows it.

Gates: identity on every arm; ≥ 4 % lower TTFT at 60k and 196k (two seeds each) against both controls; no decode
regression (`c1` warm phase); Xid unchanged. Plan: [cold-prefetch-copy-hide](https://github.com/theogravity/white-whale/blob/experiment/cold-prefetch-copy-hide/benchmarks/harness/plans/cold-prefetch-copy-hide.md).

## 7. Tests

- CPU: `moe::cold_prefetch::tests` (flag parse, targets cover each wide layer once, hit / late / unused, stale chunks
  and short rings release, allocation never hands a slot out twice, history per chunk);
  `runtime_flags::tests::cold_prefetch_switches_at_runtime`.
- GPU (`#[ignore]`): `batch::tests::cuda_cold_prefetch_matches`: one 3 × 12,288 + 77-token prompt at lead 0, 1, 2,
  0 on one model: tokens and KV + DSpark snapshots identical, hits > 0 on the on arms, no counts on the off arms.

## 8. Results (2026-12-17)

[Session report](../../benchmarks/reports/cold-prefetch-copy-hide-20261217.md); image `white-whale:f02174e`, one cold
boot per arm, two seeds per size.

| Arm | 60k TTFT | 196k TTFT | vs mean of controls (60k / 196k) | Hits / late / unused |
|---|---:|---:|---|---|
| C1 / C2 | 4.62 / 4.56 s | 14.83 / 14.36 s | — | — |
| X1 prefetch (lead 1) | 4.88 s | 15.30 s | +6.3 % / +4.8 % | 21,854 / 9,261 / 4,860 |
| X2 prefetch + copy hide | 4.80 s | 15.46 s | +4.5 % / +5.9 % | 22,122 / 9,599 / 4,862 |
| X3 copy hide | 4.58 s | 14.74 s | −0.2 % / +1.0 % | — |

- **Prediction (section 2's open question):** history predicts well: 70 % of the uploads arrive prefetched (h = 0.70),
  82 % of the prefetched experts are read, the ring never runs short.
- **Section 5's estimate was wrong in sign:** the uploads did leave the expert phase (overlap with expert kernels 32–35
  → 6–8 ms per GPU), but their new window is not quiet. The attention phase carries P2P 1→0 (attention-output halves,
  `wo_b`, Engram return) and 0→1 (mirror, `wo_b`) traffic; with the uploads beside it, P2P 1→0 link time rises 119 →
  181 ms and its exposed time 48 → 96 ms per chunk, and GPU 1's uploads run at about half rate. Peer copies and
  pinned-host reads share the host's PCIe fabric (no NVLink), so "the link is free at expert time" moved the
  contention instead of removing it. Step 1 shows why today's placement works: in the expert phase the uploads overlap
  no peer copy at all.
- **Copy hiding alone** is flat on the 1214 pack (as r80 on 1017): P2P 0→1 exposure 63 → 44 ms, H2D exposure up by
  about as much.
- Identity: every arm hash-identical (cold prompts, planning `61da3309f2d4`); the GPU test is in the report.
- VRAM: no new allocation; floors 66–1,118 MiB free across all arms, controls included.

Reopen only with a window that carries no peer traffic for the uploads, e.g. the cold groups' own upload order
re-sorted so the late uploads overlap only each other, or a host topology with a separate path for peer copies
(NVLink). Not proposed again as "upload earlier".
