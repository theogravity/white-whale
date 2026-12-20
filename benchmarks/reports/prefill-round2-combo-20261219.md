# Session prefill-round2-combo: the four prefill round-2 levers together, promoted (2026-12-19 18:59 – 20:04 PST)

GPU session for the combined prefill candidate: the three experiment branches of 2026-12-17 merged into one image and
bracketed lever by lever. For whoever works on cold prefill (TTFT against vLLM) or reads why production carries these
four flags. Plan: [prefill-round2-combo](../harness/plans/prefill-round2-combo.md); review:
[combination review](../../docs/notes/prefill-round2-combo-review-2026-12-19.md).

Code: branch `candidate/prefill-round2` (worktree `/home/theo/src/ww-combo`), image `white-whale:d457236` (commit
`d457236a`, `LATEST` not set) for every arm; the later commit `20ff0775` changes only session scripts and docs. Raw data:
[results/agents/prefill-round2-combo-20261219/](../results/agents/prefill-round2-combo-20261219/) (`session.out`,
`bracket/table.md`, per-arm logs; the scratch prefix tier was deleted).

**Verdict: all four flags promoted together** (`WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1
WW_HOT_BEFORE_COLD=1`); arm XA is the measured configuration. The standing rule: bit-identical, faster than both
neighbouring controls beyond the ~1 % cold-prefill spread, no regression.

- **Identity holds on every arm:** all cold prompts hash-identical to the controls and session cmp-1214; planning
  `61da3309f2d4` on all five planning boots (PR with `WW_ROUTE_READ_SM=verify`: 1,720 of 1,720 reads equal).
- **XA against C2:** 60k −10 %, 196k −10 %, 505k −14.3 % (34.57 against 40.34 s).
- **Decode flat:** warm C1 404k step 17.16 ms against controls 17.27 / 17.11 (spread 0.93 %).
- **Planning:** wall 742.1 s against 768.5 s on the control (−3.4 %), same token count.
- **Open:** more pooled-scratch recoveries in planning with fusion or `WW_ROUTE_READ_SM`, no time cost
  ([section 4](#4-scratch-recoveries)); a tight prompt-phase VRAM floor on every arm, the control included
  ([section 5](#5-vram-floor)).
- **Xid 0 → 0** on every boot. CPU cap 225 W (`power_cap` 225000000), stock GPU clocks (max SM 3090 MHz, 600 W).

## 1. What ran

One cold boot per arm, empty private prefix tier, production settings + harness pins (`WW_PREFIX_TURN_STEPS=0`,
`WW_THINK_STYLE=none`) + the arm's flags; `arm.sh` read the lever values back from `GET /admin/flags` after each boot.

| Arm | Flags | Fixture |
|---|---|---|
| C1 | none | 60k and 196k, seeds a (`602041` / `602042`) and b (`5817` / `5818`) |
| XA | all four | as C1, plus 505k (`602043`) |
| XB | `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1` | as C1 |
| C2 | none | as C1, plus 505k |
| XR | `WW_ROUTE_READ_SM=1` | as C1 |
| XH | `WW_HOT_BEFORE_COLD=1` | as C1 |
| C3 | none | as C1 |
| PC, PA, PB, PR, PH | none / all four / sync + fusion / `WW_ROUTE_READ_SM` (`verify` at runtime) / `WW_HOT_BEFORE_COLD`; each with `WW_SCRATCH_RECOVERY_TRACE=1 WW_ALLOC_TRACE=1` | planning set only (plan-only boots) |
| W | warm bracket C / XA / C on one boot (runtime flips) | prime, coding prime, C1 404k |

## 2. Cold TTFT

Seconds; seeds a / b and their mean. Δ against the neighbouring controls.

| Arm | 60k a / b | 60k mean | 196k a / b | 196k mean | 505k | Δ 60k | Δ 196k |
|---|---:|---:|---:|---:|---:|---|---|
| C1 | 4.66 / 4.54 | 4.60 | 14.42 / 14.24 | 14.33 | — | control | control |
| **XA** | **4.18 / 4.08** | **4.13** | **13.03 / 12.91** | **12.97** | **34.57** | C1 −10.2 %, C2 −9.7 % | C1 −9.5 %, C2 −10.1 % |
| XB | 4.34 / 4.29 | 4.31 | 13.57 / 13.36 | 13.46 | — | C1 −6.3 %, C2 −5.7 % | C1 −6.0 %, C2 −6.7 % |
| C2 | 4.61 / 4.53 | 4.57 | 14.44 / 14.41 | 14.43 | 40.34 | control | control |
| XR | 4.60 / 4.59 | 4.60 | 14.51 / 14.72 | 14.61 | — | C2 +0.5 %, C3 −0.4 % | C2 +1.3 %, C3 −2.9 % |
| XH | 4.49 / 4.42 | 4.45 | 14.20 / 14.01 | 14.10 | — | C2 −2.6 %, C3 −3.5 % | C2 −2.2 %, C3 −6.2 % |
| C3 | 4.62 / 4.61 | 4.61 | 14.55 / 15.53 | 15.04 | — | control | control |

- 505k: XA 34.57 s against C2 40.34 s (−14.3 %), one sample each.
- C3's 196k seed b (15.53 s) is the slowest control prompt of the session; the verdicts below hold against C2 alone.
- vLLM reference, session cmp-1214 (2026-12-15, not re-run): 3.88 / 12.89 / 36.06 s. XA is +6.4 % at 60k, +0.6 % at
  196k and −4.1 % at 505k against it ([BENCHMARKS.md, Since the comparison](../../docs/notes/benchmark-history.md#since-the-comparison-cmp-1214)).

### 2a. Cold prefill rate (addendum, 2026-12-19 21:30 PST)

Prompt tokens ÷ TTFT per prompt (the token counts of the cmp-1214 prompts: 60,050 / 60,165, 195,738 / 195,668, 504,976),
then the mean of seeds a / b. Computed from the same `bracket/*.jsonl` rows as section 2.

| Arm | 60k tok/s | 196k tok/s | 505k tok/s |
|---|---:|---:|---:|
| C1 | 13,067 | 13,660 | — |
| **XA** | **14,557** | **15,087** | **14,607** |
| XB | 13,942 | 14,536 | — |
| C2 | 13,144 | 13,567 | 12,517 |
| XR | 13,075 | 13,395 | — |
| XH | 13,498 | 13,879 | — |
| C3 | 13,026 | 13,026 | — |

- XA against the C1 / C2 mean (13,106 / 13,614 / 12,517 tok/s): +11.1 % / +10.8 % / +16.7 %.
- vLLM, session cmp-1214 (not re-run): 15,501 / 15,188 / 14,013 tok/s; XA is −6.1 % / −0.7 % / +4.2 % against it.

## 3. Verdict per lever

| Lever | Alone | In the combination | Verdict |
|---|---|---|---|
| `WW_PROMPT_SYNC_DIET` + `WW_PROMPT_FUSE_CHAIN` (XB) | −6 % at 60k and 196k, faster than both controls | the bulk of XA's gain | Promoted |
| `WW_HOT_BEFORE_COLD` (XH) | −2.2 to −6.2 %, faster than both controls | part of XA − XB (≈ −4 %) | Promoted |
| `WW_ROUTE_READ_SM` (XR) | Flat: not faster than both controls | ≈ 1.4 % of XA (XA − XB − XH) | Promoted with the others |

- `WW_ROUTE_READ_SM` alone is flat because the router read-back is not the critical path while the allocator churn of
  the flag-off path dominates. With the sync diet the read-back becomes the critical path
  ([sync-diet report](prompt-sync-diet-20261217.md): router read-back wait 381 → 531 ms per chunk), and the SM read
  shortens it. The ~1.4 % is a difference of arm means, not a separate measurement.
- Lever counters (whole arm, `/metrics`): XA 89 sync-diet chunks, 1,660 fused FFN and 1,428 fused attention
  boundaries, 2,240 SM route reads, 16,388 hot-first groups; XR 1,240 SM reads; XH 9,280 hot-first groups; every
  control reports none.

## 4. Scratch recoveries

Pooled-scratch recoveries in the server log (`evicted 0 slots` retries) and planning wall time (sum of the five
planning tasks' `wall_s`):

| Planning arm | Flags | Wall (s) | Output tokens | Recoveries | Bursts (max per burst) |
|---|---|---:|---:|---:|---|
| PC | none | 768.5 | 133,274 | 45 | 12 (6) |
| PA | all four | 742.1 | 133,274 | 264 | 13 (25) |
| PB | sync + fusion | 747.3 | 133,274 | 264 | 11 (46) |
| PR | `WW_ROUTE_READ_SM` (verify) | 760.9 | 133,274 | 318 | 17 (65) |
| PH | `WW_HOT_BEFORE_COLD` | 753.6 | 133,274 | 48 | 15 (6) |

- The review's fix (`moe::release_retired_shared`,
  [review A](../../docs/notes/prefill-round2-combo-review-2026-12-19.md#a-the-fusion-branchs-scratch-recovery-jump))
  is in the image, but the jump remains: 264 with fusion against 45 on the control.
- `WW_ROUTE_READ_SM` alone also raises it (318), so the fused `retired_shared` buffer is not the only cause.
- No time cost: every flagged planning arm is faster than PC, and the timed cold arms logged 0–4 recoveries. Open item.

## 5. VRAM floor

Minimum free MiB per GPU (GPU 1 / GPU 2) over the whole arm, from `nvidia-smi` sampling (`bracket/<arm>.vram`):

| Arm | Min free | Arm | Min free |
|---|---|---|---|
| C1 | 930 / 704 | PC | 68 / 146 |
| XA | 632 / 954 | PA | 40 / 210 |
| XB | 522 / 626 | PB | 42 / 290 |
| C2 | 552 / 654 | PR | 24 / 322 |
| XR | 308 / 606 | PH | 12 / 404 |
| XH | 528 / 694 | | |
| C3 | 166 / 424 | | |

- Every arm is below the 1.4 GiB target, the controls included: the existing prompt-phase floor item
  ([session pack-1214](session-pack-1214-20261214.md)), not a regression of the levers.
- The planning boots carry the two trace flags; their minima inside the timed planning window are 784–1,970 MiB
  (`bracket/table.md`).
- No failed allocation on any arm.

## 6. Decode

Warm bracket W (one boot, runtime flips, `warm_bracket.py`): C1 404k step 17.27 (C) / **17.16** (XA) / 17.11 ms (C),
5.49 tokens per step in all three, hashes 3 / 3; control spread 0.93 %. Verdict: flat. The prime (182.5 s) and coding
prime (205.2 s) ran before the arms, flag off.

## 7. Not measured

- A full vLLM comparison: the vLLM numbers are session cmp-1214's (2026-12-15).
- Six-client prime, C6, essays and agent turns with the four flags on.
- A second 505k sample per arm.
- The cause of the higher planning recovery count ([section 4](#4-scratch-recoveries)).

## 8. Production

Rolled the same night: `white-whale:d457236` promoted to `white-whale:latest` (a retag, nothing rebuilt;
`white-whale:previous` = `c39f589`); the four flags are on in `deploy/profiles/tp2-prefill.yml`,
`deploy/compose.published.yml`, `benchmarks/harness/production.env` and the workstation's rotation template
([CHANGELOG](../../CHANGELOG.md), [workstation](../../docs/workstation.md)).
