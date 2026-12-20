<!-- status: rejected
conclusion: WW_PROMPT_MIRROR_H (a replica of the residual streams on the peer for layers 0-19 of a prompt chunk: no x push, no layer-20 hand-off, +1.6 GB per chunk of other 0->1 traffic) is bit-identical (cold prompts, planning greedy 61da3309f2d4, verify 0 mismatches, GPU test) but +0.7 to +3.4 % slower in cold TTFT (session prompt-mirror-h, 2026-12-17); rejected against the -8 % gate. Default off on the branch, not merged.
link: ../../benchmarks/reports/prompt-mirror-h-20261217.md
-->
# Prompt path: mirror the residual streams on the peer (`WW_PROMPT_MIRROR_H`, 2026-12-17)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/prompt-mirror-h` (not merged).

> **Measured 2026-12-17 ([session prompt-mirror-h](../../benchmarks/reports/prompt-mirror-h-20261217.md)): rejected.**
> Identical outputs everywhere; cold TTFT +2.0 / +1.8 / +1.8 % at 60k / 196k / 505k against the neighbouring
> controls (C3 / M3 / C4), instead of the −2 to −5 % estimated in §3. The text below is the pre-measurement design.

Design of the "prompt-mirror-h" experiment: a symmetric prompt path for layers 0–19, built by keeping a full replica
of the residual state on the peer GPU. For whoever reviews the branch or reads its session report. Branch
`experiment/prompt-mirror-h` (from `main` `11c29c75`); plan: [prompt-mirror-h](https://github.com/theogravity/white-whale/blob/experiment/prompt-mirror-h/benchmarks/harness/plans/prompt-mirror-h.md).

Inputs:

- the cold-prefill gap on the 1214 pack: 60k / 196k / 505k TTFT 4.57 / 14.71 / 39.59 s against vLLM 3.88 / 12.89 / 36.06 s
  ([BENCHMARKS.md](../../BENCHMARKS.md), session cmp-1214);
- the [r78 prefill profile](prefill-profile-2026-12-08.md) §3 (per 12,288-row chunk at 52k: wall 907 ms, owner busy
  632 ms, peer busy 506 ms, owner alone 245 ms);
- the [owner-rebalance note](prompt-owner-rebalance-2026-12-08.md) §2 (candidates a / b / b′ / c / c′, all of which move
  owner work or copy `h`; none mirrors it);
- the [copy-hiding note](prefill-copy-hiding-2026-12-08.md) §2 (copy inventory; §2.1: the x push blocks the router
  read-back on the copy engine, 38.8 ms per chunk).

## 1. Mechanism

Terms: owner = GPU 0 of the pair (layers 0–19), peer = GPU 1 (layers 20–39 and the peer half of every
tensor-parallel and expert-parallel layer). `h` = the four BF16 residual streams (503.3 MB at 12,288 rows), `mix` =
the hyper-connection controls (24 f32 per row, 1.2 MB). [Glossary](../glossary.md).

With `WW_PROMPT_MIRROR_H=1`, a prompt chunk that meets the gate (§6) keeps `h_p` and `mix_p` on the peer:

| Point | Owner (unchanged) | Peer (new) |
|---|---|---|
| Chunk start | embed, initial `mix` | the same embed (`WW_GPU_EMBED` gather from the pinned host table) and initial `mix`: no copy |
| Layer 0, attention boundary | `prepare(attn)` | `prepare(attn)` on `h_p`, `mix_p` (its output is dropped) |
| Every layer, `wo_b` | its half, the peer's half arrives, `interleave` → `y_attn` | its own half, the owner's half arrives (new 0→1 copy), mirrored `interleave` → `y_attn_p` |
| FFN boundary | `expand_prepare(ffn)` → `x`, FP16 copy for its experts | `expand_prepare(ffn)` on `h_p` → `x_p`; FP16 copy straight into the link's early-stage buffer: **the x push is gone** |
| Experts | router, read-back, host descriptors, both groups, collect, `finish_peer` → `y` | unchanged (its rows come from its own `x_p`) |
| Attention boundary, `next` fused | `expand_prepare(attn)` | `y` (BF16, 125.8 MB) pulled after `finish_peer`, then `expand_prepare(attn)` on a peer side stream |
| Engram layers 1 and 14 | `expand`, Engram apply, `prepare(attn)` | `h` and `mix` pulled after the owner's `prepare(attn)` (503.3 + 1.2 MB) |
| Layer 19 → 20 | `expand` (f32 `y`) | `y` (f32, 251.7 MB) pulled, `expand` on `h_p` |
| Layer 20 | — | `h_p`, `mix_p` become `h`, `mix`: **the 503.3 MB hand-off and its host wait are gone** |

Everything after layer 20 (bounded replay at the `FIRST_LOCAL_DECODER` slice, decoder tail, readout) is unchanged.

### 1.1 Why the y push, not the partial-sum exchange

The brief's first form (each GPU sums the owner part, the peer part and the shared expert itself) is not
bit-identical to today: `finish_peer` (`native/moe.cu`) adds the K rank slots of a token in rank order, mixing owner
and peer slots (`codes` 1 / 2), so a sum by role would change the reduction order. It would also need the shared
expert on the peer (20 × 35.4 MB resident, or streamed) and the owner's slots in another form. Pulling the finished
`y` keeps today's arithmetic exactly and needs no peer weights beyond the residual vectors (~80 MiB, §5).

### 1.2 Streams and ordering

| Work | Stream | Waits for | Others wait for it |
|---|---|---|---|
| Owner's `wo_b` half → peer (pack + copy, 4 slices) | new mirror stream on the owner (`Link::mirror`) | owner's GEMM slice *k*; the peer's previous mirrored interleave (landing reuse) | peer legacy waits the last slice; owner legacy waits the last pack (reuse of `home_parts`) |
| Mirrored interleave, FFN `expand_prepare`, FP16 copy | peer legacy | the above; the pending peer side tail (join) | the peer's expert groups (same stream) |
| `y` pull + attention-boundary `expand_prepare` | peer side stream (`native/prompt_mirror.cu`) | the peer legacy (all earlier `h_p` / `mix_p` users) and the owner legacy after `finish_peer` | peer legacy joins before its next FFN boundary; owner legacy waits the pull before the owner reuses `y` (next layer) |
| Engram `h` + `mix` pull | peer side stream | owner legacy after `prepare(attn)` | owner legacy waits it before its FFN `expand_prepare` writes `h` |

- The peer's residual calls run with the legacy hyper-connection tail (no `WW_PROMPT_PEER_WORK` side tail) and do not
  join the owner's pending tail (one pending tail per thread, `HC_PENDING`).
- Buffers used on the side stream are held until the join; owner buffers read by a pull are held until the owner's
  legacy stream waited for it. Every error path drains the side stream on the host before anything is freed.
- The scratch pool does not fence reuse against other streams, so the temporaries a residual call frees on the side
  stream (projection, its split-sum parts, `h_inv`) are kept with the tail too (`residual::release` in a side-stream
  mirror scope).

## 2. Data per layer (12,288 rows)

| Flow | Today 0→1 | Today 1→0 | Mirror 0→1 | Mirror 1→0 |
|---|---:|---:|---:|---:|
| x FP16 push before the experts | 125.8 MB | | — | |
| `wo_b` input halves (4 slices) | 100.7 MB | 100.7 MB | 100.7 MB | 100.7 MB |
| attention-output halves (4 slices) | | 62.9 MB | **62.9 MB** | 62.9 MB |
| expert-output collect (FP16, 4 slices) | | 125.8 MB | | 125.8 MB |
| `y` to the peer (BF16; f32 at layer 19) | | | **125.8 MB** | |
| q-latent, pages, picks (unchanged) | 64 MB | | 64 MB | |

Per chunk (the Engram layers take an `h` sync instead of the `y` push before them):

| Flow | Today 0→1 | Mirror 0→1 |
|---|---:|---:|
| x pushes (20) | 2,516 MB | — |
| owner attention-output halves (20) | — | 1,258 MB |
| `y` pushes (17 BF16 + 1 f32) | — | 2,390 MB |
| Engram `h` + `mix` syncs (2) | — | 1,009 MB |
| layer-20 hand-off | 503 MB | — |
| **Total of these flows** | **3,019 MB** | **4,657 MB** |

The peer's inbound link carries ~1.6 GB more per chunk (~30 ms of link at 55 GB/s); r78 measured the 0→1 link busy
~121 ms of a 907 ms chunk, so there is room if the extra copies stay off the critical path.

## 3. Expected ms per chunk (estimates from r78, not measured)

| Item | Effect |
|---|---:|
| x push no longer blocks the router read-back (r78/r80: 38.8 ms exposed) | −38.8 |
| Layer-20 hand-off gone (9.3 ms copy + ~6 ms host wait), replaced by the layer-19 f32 `y` pull (4.6 ms) + `expand` (~0.7 ms) on the critical path | about −10 |
| Engram `h` syncs: 9.3 ms copies under layer 1 / 14 attention; exposed only if attention ends first | 0 to +6 |
| `y` pulls share the owner's copy engine with the q-latent copy that starts the next attention | 0 to +6 |
| Peer side-stream `expand_prepare` (~1.7 ms per layer, memory bound) beside the peer's attention heads | 0 to +20 |
| Peer FFN-boundary chain (wait last half slice, interleave, `expand_prepare`, FP16) ~2.3 ms vs the owner's chain to the peer launch (~4.8 ms) | 0 |
| **Net** | **−17 to −49 ms (−2 to −5 %)** |

- The owner's busy time does not drop (every owner kernel still runs); the gain is owner idle time only. The r78
  "perfect overlap" bound (632 ms per chunk) is therefore out of reach for this lever.
- Peer device time grows by ~3.7 ms per layer (two `expand_prepare` + HC, interleave, FP16): ~+74 ms per chunk
  (506 → ~580 ms busy of ~907 ms), in its idle windows.
- The plan's win gate (≥ 8 % lower TTFT at 60k and 196k) needs ~−75 ms per chunk: **not expected**. The session
  measures it either way.

## 4. Identity argument

- Same kernels on identical inputs give identical bits: `expand_prepare_v2`, `prepare`, `expand`, `hc_proj_b` (split
  sum in a fixed order, no atomics), `mix_update` and `f32_to_half_kernel` have no device-dependent branches and run
  with the same launch shapes on two identical GPUs.
- Inputs are identical by construction:
  - embeddings: the same gather from the same pinned table;
  - `y_attn_p`: the mirrored interleave writes `bf16→f32(owner half)` where the owner writes the owner half's f32. The
    halves are rounded outputs (`round_output`, the BF16 wire's precondition), so both are the same value; likewise
    for the peer half the other way;
  - `y`: a byte copy of the owner's `finish_peer` output;
  - Engram layers: byte copies of `h` and `mix`.
- So `h_p == h`, `mix_p == mix` and `x_p == x` after every boundary, and at layer 20 the adopted `h_p` equals what the
  hand-off would have delivered. Prompt-path arithmetic is unchanged: no `PROMPT_PATH_EPOCH` bump, and the flag stays
  out of `PROMPT_NUMERICS_FLAGS` (it moves work, not arithmetic; [CONTRIBUTING.md](../../CONTRIBUTING.md#prefix-tier-epoch)).
- `WW_PROMPT_MIRROR_VERIFY=1` checks it: at every FFN boundary and before the layer-20 adoption it reads both copies
  back (host sync) and logs the first differing element of `x`, `h` and `mix`.

## 5. VRAM

| GPU | Added while a mirrored chunk runs layers 0–19 | Persistent |
|---|---|---|
| Peer | `h_p` 503.3 MB, `mix_p` 1.2 MB; per layer transient `y_attn_p` 251.7 MB, `x_p` 251.7 MB, side tail: `y_p` 125.8 MB + dropped attention input 251.7 MB; landing 62.9 MB. Peak ~1.2 GB, typical ~0.9 GB | layer 0–19 HC / norm vectors ~80 MiB |
| Owner | send buffer 62.9 MB | — |

- At layer 20 the peer would allocate 503.3 MB for the hand-off anyway, so the peak there is unchanged.
- Risk: session pack-1214-inv / transient-headroom measured 254–696 MiB minimum free on the peer card in prompt
  phases. The mirror adds more than that: expect allocator recoveries (expert eviction, drains) on the peer, which
  cost time. The bracket counts them (`MoE allocation OOM ... recovery=retry`, `scratch recovery`) and samples
  `nvidia-smi`.

## 6. When the mirror applies

All of: flag on, prompt chunk (`target_prefill`), BF16 streams (`WW_H_BF16`), one item, ≥ 2048 rows, bounded replay
on, fused residuals, GPU embedding gather, no image rows, no prompt lanes, no decode graph, no session home, owner =
`stage_owner(0)` and peer = `stage_owner(20)`. If any later step cannot mirror (the `wo_b` call did not take the
mirrored path, the experts did not take the mirrored staging), the chunk drops the replica and continues on
today's path (counted as `prompt_mirror_aborts`).

## 7. Risks

1. Copy-engine head-of-line blocking (the r80 lesson): the `y` pull and the owner-half copy may delay other copies on
   the same engine. Both are sliced (8 and 4 slices).
2. VRAM on the peer (§5).
3. The peer side tail slows the peer's attention heads (both use the peer's memory bandwidth).
4. The win gate is not expected to pass (§3); a pass would mean the r78 attribution of the x-push stall understated it.

## 8. Gates

From the plan: identity (cold-prompt content and reasoning hashes equal to the control's; planning greedy
`61da3309f2d4` with `WW_PREFIX_TURN_STEPS=0`; verify mode 0 mismatches), Xid unchanged, win = ≥ 8 % lower TTFT at 60k
and 196k against both controls.
