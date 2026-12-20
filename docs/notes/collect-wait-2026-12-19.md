<!-- status: rejected
conclusion: Status 2026-12-20: rejected, not merged (both levers off). WW_COLD_AFTER_X inside the noise; the owner share is parked: reopen with replicas outside the decode expert cache. Measured 2026-12-19 (session collect-wait, white-whale:60f07d5, every arm on the four round-2 flags). WW_PROMPT_OWNER_SHARE=0.53 (+ WW_BALANCE_PLAN owner-share-1214.json): cold TTFT -4.0 / -2.6 % at 60k and -3.3 / -3.1 % at 196k against both controls, owner row share 0.469 -> 0.559, GSM8K / HumanEval per item identical to N2 and the control: kept as a prefill result, but the decode bracket (session share-decode, report section 5) costs -1 to -3 % decode tok/s through +58-62 % expert-cache misses: about the prefill gain, promotion on hold. 0.56: -1.8 to -3.8 %. WW_COLD_AFTER_X=1: exact (hashes, planning 61da3309f2d4) but -0.6 to -2.0 %, inside the noise: not shown, default off.
link: ../../benchmarks/reports/collect-wait-20261219.md
-->
# Collect wait: the owner GPU waits for the peer's expert collect (2026-12-19)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/collect-wait` (not merged).

> **GPU result (2026-12-19, [session report](../../benchmarks/reports/collect-wait-20261219.md)):**
> `WW_PROMPT_OWNER_SHARE=0.53` is kept as a candidate for promotion (−2.6 to −4.0 % cold TTFT against both controls,
> quality per item identical). `WW_COLD_AFTER_X=1` is exact but inside the noise: not shown.
> **Decode (same day, [report §5](../../benchmarks/reports/collect-wait-20261219.md#5-decode-impact-of-the-owner-share-2026-12-19-2145--2246-pst)):**
> the replicas cost −1 to −3 % decode tok/s (+58–62 % expert-cache misses), about the prefill gain: promotion on hold. Sections 5–6 below are
> the pre-measurement design; the share's estimate was low.

Design study and CPU build for whoever works on cold-prefill TTFT against vLLM (cmp-1214: 60k / 196k / 505k
4.57 / 14.71 / 39.59 s against 3.88 / 12.89 / 36.06 s, [BENCHMARKS.md](../../BENCHMARKS.md)). Scope: the end of a
prompt layer's MoE phase on the owner GPU. Branch `experiment/collect-wait` from `candidate/prefill-round2`
(`20ff0775`); plan: [collect-wait](https://github.com/theogravity/white-whale/blob/experiment/collect-wait/benchmarks/harness/plans/collect-wait.md). Nothing here ran on a GPU.

## 1. Inputs

- The owner-window study ([note](owner-window-critical-path-2026-12-17.md)) and its saved tables:
  `benchmarks/results/agents/owner-window-critical-path-20261217/analysis/` (`P1-*`, `NAB2-*`, `NAB-ctl-*`).
  The nsys databases are gone; only these tables remain. Only `P1-owner-window.txt` has per-layer rows.
- Captures (all one cold ~196k prompt):

| Capture | Image and flags | Use here |
|---|---|---|
| P1 | production `c39f589` | the per-layer timeline, the idle census |
| NAB | the owner-window image, levers off | control of NAB2 |
| NAB2 | `WW_ROUTE_READ_SM=1` + `WW_HOT_BEFORE_COLD=1` | the hot-first timeline (medians only) |

- Code: `candidate/prefill-round2` (the four round-2 levers: sync diet, chain fusion, SM route read, hot before cold;
  [plan](../../benchmarks/harness/plans/prefill-round2-combo.md), bracket pending).
- Layer accounting: the capture anchors on `route_topk` on GPU 0, so it measures the 20 layers per chunk that GPU 0
  owns (0–19). Layers 20–39 (owned by GPU 1) are the mirror image and are not in the tables. Per-chunk figures below
  multiply by 20 (measured) and give ×40 only as an untested "if mirrored" bound. A 12,288-row chunk takes ~900 ms.

## 2. Per-layer timeline (median, ms; t = 0 at the end of `route_topk` on GPU 0)

| Event | P1 (production) | NAB2 (SM read + hot first) | Source |
|---|---:|---:|---|
| x push 0→1 (125.8 MB) ends | 1.62 | 2.84 | `*-issue.txt` `push_end` |
| GPU 0 first cold upload starts | 2.64 | 1.21 | `gpu0 first upload start` |
| Peer first cold upload starts | 2.95 | 1.57 | `peer first upload start` |
| Peer hot group issued (API) / starts (kernel) | 3.12 / 4.73 | 1.45 / 3.30 | `peer hot API` / `kernel` |
| Peer first expert kernel | 4.21 | 3.29 | `peer first expert kernel` |
| GPU 0 hot group starts | 5.17 | 3.94 | `gpu0 hot kernel` |
| GPU 0 MoE end (last `recipe_scatter`) | 14.62 | 13.32 | `*-moe-phase.txt` |
| Peer MoE end (reduce starts) | 16.61 | 14.40 | `peer_moe_end` |
| Peer expert busy in its span | 10.88 | 10.43 | `peer_moe_busy` |
| Last `finish_peer` slice on GPU 0 | 20.13 | 18.10 | `finish_peer4 end` |

- **The collect wait.** GPU 0's largest idle class in P1 is `recipe_scatter` → `finish_peer`: 540 ms in 118 of
  179 layers, 4.58 ms each (`P1-gaps-gpu0.txt`). That is ~60 ms per chunk on the measured layers (~120 ms if the
  GPU-1-owned layers match). Its parts:

| Part (medians; they do not add up to the 4.58 ms mean, which the late-peer layers dominate) | P1 | NAB2 |
|---|---:|---:|
| Peer MoE end − GPU 0 MoE end | 2.0 ms | 1.1 ms |
| Peer reduce of slice 0 + its copy (31.5 MB at the push's 54 GB/s), before the first `finish_peer` | ~0.7 ms (estimate) | same |
| Reduce start → last `finish_peer` (the copy-bound slice pipeline) | 3.5 ms | 3.7 ms |

- In P1 the peer's hot group starts 1.61 ms after its issue (3.12 → 4.73); in NAB2 1.84 ms (1.45 → 3.30). Section 3
  explains both.

## 3. Why the peer's hot group starts 1.6–1.8 ms after its issue

### 3.1 Production (P1): the cold-first join

The peer worker issues each wide group cold part first (`Dispatch::run_group`, `src/moe.rs:8575–8583` on this
branch). The chain on the peer:

| Step | Code | P1 time |
|---|---|---:|
| Peer legacy stream waits for the x push (`x_staged`, `WW_STAGE_STREAM=1`) | `native/moe.cu:3953` (`ds_moe_peer_stage_early`) | lands 1.62 |
| Cold uploads on the cold copy stream; nothing orders them (13.3 MB per expert) | `native/recipe_prefill.cu:402` (`ds_cold_stage`) | start 2.95 |
| Cold kernels wait `ready` (recorded on the legacy stream, after the x wait) and `copied` (all uploads of the batch) | `recipe_prefill.cu:455–457` | first kernel 4.21 |
| The legacy stream joins the cold group (`done`) before anything queued later | `recipe_prefill.cu:470` | — |
| The hot group (queued after that join) starts | `run_hot` → `ds_recipe_group` | 4.73 |

- **Evidence that the push is not the gate in P1:** per layer, the hot group starts 3.07 ms (median; p10 1.64) after
  the push ends, never within 0.6 ms of it (`P1-owner-window.txt`, 160 layers). It starts 0.28 ms (median) after the
  first cold kernel: the cold kernels of the batch, then the join.
- **Necessary?** No. Each route writes its own output slot, so the hot kernels need not follow the cold ones. This is
  what `WW_HOT_BEFORE_COLD=1` removes (owner-window note §3, mechanism 3).

### 3.2 With `WW_HOT_BEFORE_COLD=1` (NAB2): the push, slowed by the peer's own cold uploads

- With hot first, the peer's hot group queues right behind the legacy stream's wait for the x push
  (`native/moe.cu:3953`). It starts at 3.30, 0.46 ms after the push ends (2.84).
- **The push is necessary:** every expert group gathers arbitrary token rows of x, so no group can start on a prefix
  of it (`ds_moe_peer_stage_sliced` says the same of the sliced push).
- **The push's length is not.** It ended at 1.62 in P1 and NAB (control, 1.61) and at 2.84 in NAB2: +1.2 ms. In NAB2
  the routes reach the host early (SM read), so both GPUs' cold uploads start before the push ends (1.21 / 1.57).
  - Nothing orders the cold copy stream after the push (`ds_cold_stage`).
  - The peer's uploads share GPU 1's inbound PCIe with the push; GPU 0's may share its copy engine (the push is
    attributed to device 0 in the capture). No NVLink on this host.
  - The cold kernels wait for the push anyway (their `ready` follows the legacy stream's x wait), so uploading during
    the push buys nothing that the push does not lose.
- **The remaining 0.46 ms (likely, not established):** the hot group's 0.2 MB descriptor upload is queued on the
  legacy stream behind the same x wait and then meets the cold uploads on the copy engine. GPU 0 shows the same
  mechanism at 2.2 ms (owner-window note §3, item 3). Per-layer NAB2 rows would settle it; they were not saved.
- Not involved (checked in code): the staging buffer (`prepare_peer(Staging)` grows only on a larger chunk), scratch
  growth (`ensure_scratch` grows only on a larger group), the descriptor double buffer (`upload_descriptors`,
  `recipe_prefill.cu:170`, blocks the host only from the third group of a layer; the median layer has one cold batch).

## 4. Levers

### 4.1 `WW_COLD_AFTER_X` (built, runtime, exact)

| Item | Detail |
|---|---|
| What | The cold copy stream of a wide prompt group waits for the layer's x-push landing event before its uploads: `1` both GPUs, `peer` the peer only |
| Code | `ds_moe_peer_x_landed` (the `x_staged` event when the last own-stream staging copied this layer's half x), `ds_cold_copy_wait` (`cudaStreamWaitEvent` on the copy stream), `Dispatch::run_cold`; read once per prompt layer |
| Exact because | No kernel, argument, ring slot or stream order of a kernel changes; only when uploads start. The cold kernels already waited for the push |
| Pays off with | `WW_HOT_BEFORE_COLD=1`: without it the hot group waits for the cold uploads, and delaying them delays it |
| Inert | Without an own-stream push (`WW_STAGE_STREAM=0` and no copy hide): counted in `/metrics` `cold_after_x_inert` |
| Risk | `1` delays GPU 0's cold uploads by ≤ 0.4 ms (1.21 → ~1.62); GPU 0's MoE ends 1.1 ms before the peer's (NAB2), so it should absorb it. `peer` is the fallback if GPU 0 regresses |

### 4.2 `WW_PROMPT_OWNER_SHARE` (built, boot-only, quality-gated)

| Item | Detail |
|---|---|
| What | Prompt layers move `WW_BALANCE_PLAN` replicas (hot experts pinned on both GPUs) between the sides so the owner's share of the layer's routed rows comes as close to the value (0.30–0.70) as the replicas allow; most rows first, then ascending id; the move direction follows the deficit |
| Placement | Per prompt layer from the chunk's actual rows (`owner_share::place`), deterministic in the routes. Every non-replica expert keeps its parity side |
| Link bytes | None added: a moved expert is VRAM-resident on its new side. The peer's x push and its per-token collect (rows × H FP16) keep their size |
| Replicas | `plans/owner-share-1214.json` (`tools/make_balance_plan.py --prompt-owner-share 0.56`, 1214 statistics): 193 replicas, 1.29 / 1.10 GiB on GPUs 0 / 1, out of the expert-cache budget. Both XS arms use it |
| Boot-only because | The replica set is loaded and pinned at boot, and the value is in the prefix-tier key |
| Prefix key | `WW_PROMPT_OWNER_SHARE` and `WW_BALANCE_PLAN` join `PROMPT_NUMERICS_FLAGS` (gate pair). Adding names changes every key once: the next roll of this code misses the existing tier once |
| Decode | Unchanged (decode keeps the parity rule or `WW_EXPERT_BALANCE`) |
| Counters | `/metrics` `owner_share_layers`, `_rows`, `_primary_rows_parity`, `_primary_rows`, `_moved_rows`, `_moved_experts` |

**Not bit-identical.** The peer pre-reduces its rows per token in FP16 before the collect (`WW_PEER_REDUCE`,
`WW_HALF_COLLECT`; `reduce_rows_h`, `native/moe.cu:3389`). `finish_peer` adds that sum in the slot of the token's
first peer expert. Moving an expert between the sides changes which routed outputs are pre-summed together and where
the FP16 rounding happens. The arms are therefore gated on quality, as the project accepted the FP16 peer sums and the
BF16 streams ([BENCHMARKS.md, Quality](../../BENCHMARKS.md#quality)).

**Why an owner-heavy split can win now when r78 found every non-even split worse:**

| Then (c46-cold27, round 20d) | Now |
|---|---|
| `WW_OWNER_DIV` 3 / 4 moved experts **to the peer** only (owner 1/3, 1/4); the owner-heavy direction was never measured | The knob moves rows to the owner, in small steps (a few experts per layer) |
| The peer branch (stage → experts → reduce → collect) was the critical path, so more peer work lengthened the layer | Still true, which is why rows move *off* the peer |
| The owner carried the HC projection, router and residual work in the MoE window and a separate finish | Owner-only work moved to a side stream (`WW_PROMPT_PEER_WORK`, r82), the tail is fused (`WW_PROMPT_FUSE_CHAIN` F1–F3), the route read is off the copy engine: GPU 0 now idles 4.6 ms per layer at the MoE end |
| A divisor re-partitions the whole hot set (decode too, VRAM, a third of the experts) | Replicas only: decode, the hot set and the parity rule stay; ~1.2 GiB per GPU |
| A static divisor cannot follow per-layer skew | The parity split is uneven per layer: owner prompt-row share 0.379 / 0.467 / 0.613 (min / median / max over 40 layers, agent statistics); the placement follows each chunk's rows |

### 4.3 Exact variant of the share: not offered

- An exact share needs the peer's rows uncombined, so the finish adds every slot in rank order whatever the side.
- `WW_PEER_REDUCE=0` sends rows × H FP32 instead of tokens × H FP16. At 12,288 rows and K = 6 the peer holds ~36,900
  rows: 755 MB per layer instead of 125.8 MB, +11.6 ms of link at the push's 54 GB/s.
- FP16 rows without the pre-sum (not built): 377 MB, +4.7 ms per layer (+93 ms per chunk on the measured layers). It
  is also a new arithmetic class against production, so it would need the quality gate anyway.
- Both cost more than the 1–2 ms the share can win. Rejected.

### 4.4 The owner's tail and `WW_COLLECT_SLICES`

- **The tail already starts on the first slice.** Under the fused finish the peer reduces in `n` token slices
  (event per slice, `native/moe.cu:3389`), the transfer stream copies slice k once reduced (`:3555`), and the owner's
  finish of slice k waits only for that slice's landing (`:3578`; under `WW_PROMPT_FUSE_CHAIN` the deferred finish
  slices run inside the next expand with the same per-slice waits).
- **What cannot start earlier:** reduce slice 0 needs every peer expert of its tokens, and any expert can hold rows
  of any token. So the collect cannot overlap the peer's experts without token-sliced expert groups.
  - Token-sliced groups re-read each expert's weights per slice: ~2.5 GB per GPU per layer, +~1.7 ms per extra slice
    (estimate at ~1.5 TB/s).
  - That buys at most the ~3.5 ms collect. Two slices would be a wash, four a loss. Rejected (estimate).
- **Slice count:** the collect is copy-bound (125.8 MB ≈ 2.3 ms of link at 54 GB/s, ~3.5 ms observed). More slices
  shorten only the exposed first reduce slice (~0.13 ms at 4) and the last finish slice.
  - Bound ≤ 0.2 ms per layer, ≤ 4 ms per chunk.
  - The held sweep of the owner-window session was flat. The fusion's deferral is checked at 4 in the round-2 plan.
  - Keep 4; no arm.

## 5. Expected gain (estimates, untested)

| Lever | Mechanism removed | Per layer | Per chunk, measured layers (×20) | If mirrored (×40) | Identity |
|---|---|---:|---:|---:|---|
| `WW_COLD_AFTER_X=1` (on hot-first) | the push slowed by cold uploads (1.2 ms) + the descriptor wait (≤ 0.46 ms) | peer start −1.2 to −1.6 ms; layer end −0.7 to −1.1 ms (bounded by GPU 0's MoE end 1.1 ms earlier, and the peer's 0.7 ms of idle in its span) | −14 to −22 ms (1.5–2.4 %) | −28 to −44 ms | exact (hash-gated) |
| `WW_PROMPT_OWNER_SHARE` | half the MoE-end gap (P1 2.0 ms, NAB2 1.1 ms) | −0.55 to −1.0 ms | −11 to −20 ms (1.2–2.2 %) | −22 to −40 ms | quality-gated |
| Both | they overlap: an earlier peer start shrinks the gap the share attacks | ≤ the larger plus a part of the other | ≤ ~30 ms | ≤ ~60 ms | quality-gated |
| Token-sliced peer groups, exact share variant, slice count | — | — | rejected (§4.3, §4.4) | — | — |

- The share's optimum depends on the text's routing (the cold prompts are not the agent statistics) and on
  `WW_COLD_AFTER_X`: with an earlier peer start the best share moves back towards the peer. XS53 and XS56 bracket it.
- At ~1 % cold-prefill noise, the share's lower end may land inside the noise on one bracket.

## 6. Gates

| Gate | XD | XS53, XS56 |
|---|---|---|
| Cold hashes (four cmp-1214 references) | **equal**, else stop | recorded (expected to differ) |
| Planning greedy `61da3309f2d4` | **equal** (planning run on the XD boot) | not required |
| Quality: GSM8K-200, HumanEval-164 (vLLM serving repo `bench/run_quality.sh`), needles 100k / 400k / 100k at 2,000 tokens | — | per item equal to N2 (cmp-1214) and the in-session control C2, except GSM8K item 100 and HumanEval/32 (the two items that flip between engines of equal quality); needles 400k 5 / 5, 100k 4 / 5 (the known depth-0.05 miss) |
| Lever took effect | `cold_after_x_groups` > 0, `cold_after_x_inert` = 0 | `owner_share_layers` > 0, `owner_share_moved_rows` > 0; realised share reported |
| VRAM floor (timed prompts, 250 ms samples) | not below the controls | replicas cost ~1.2 GiB per GPU: no OOM retry, no failed allocation, scratch recoveries as the controls |
| Xid, fatal server-log lines | none | none |

**Verdict:** keep a lever when it is faster than **both** neighbouring controls at 60k and at 196k, each outside the
~1 % cold-prefill noise (the controls' spread, quoted), with no regression elsewhere; XS arms also need the quality
gate. A gain inside the noise is "not shown". Not decided here: decode with the replicas (`WW_EXPERT_BALANCE` off,
so decode does not use them; a warm c1 guard is a follow-up for a promotion).

## 7. Tests (CPU)

| Test | Checks |
|---|---|
| `owner_window::tests::cold_after_x_parse_is_strict` | values, encode / decode, which side a mode applies to |
| `runtime_flags::tests::cold_after_x_switches_at_runtime` | queued until the boundary, not idle-only, `""` = off, reset to boot, invalid refused |
| `owner_share::tests::*` | strict parse; fixed experts never move; row counts add up; the placement never moves away from the target nor against the deficit's direction, and no unmoved candidate could still improve; order-independent; no replica = the parity rule; a worked example |
| `tests/test_make_balance_plan.py` | the `--prompt-owner-share` mode: heaviest odd hot experts, cold skipped, slack, replica device = layer owner, range check |
