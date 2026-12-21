<!-- status: record
date: 2026-12-08
conclusion: Earlier benchmark tables (the 2026-12-08 r82 comparison, pre-r82 images, the Dec 4 comparison) and fixed faults; superseded by BENCHMARKS.md.
link: ../../BENCHMARKS.md
-->
# White Whale benchmark history

Superseded benchmark narrative, kept for the record. The current comparison is in [`../BENCHMARKS.md`](../../BENCHMARKS.md)
(since 2026-12-21: session cmp-20261221, White Whale `white-whale:c346924` against the vLLM data of 2026-12-20 and
2026-12-16; session cmp-20261220's 2026-12-20 comparison is the first section below, session cmp-1214's 2026-12-15
comparison the third, session V's 2026-12-14 comparison on the 1017 pack the fifth, the 2026-12-08 three-run
comparison the seventh). Numbers below come from
older images, mixed sessions or different fixtures; do not compare them with the current table. The engine was called
`ds4-flash-rs` when these were written (the binary, crate and image tags still are).

Sections, newest first:

- [BENCHMARKS.md, 2026-12-20 comparison](#benchmarksmd-2026-12-20-comparison-session-cmp-20261220-1214-pack-two-runs-per-engine):
  session cmp-20261220 on the 1214 pack (`white-whale:3688164`) with the 2026-12-16 decode matrix, superseded on
  2026-12-21 by session cmp-20261221 (White Whale re-measured, vLLM data reused).
- [Engine README headline, 2026-12-20](#engine-readme-headline-2026-12-20-session-cmp-20261220): session
  cmp-20261220's second headline table.
- [BENCHMARKS.md, 2026-12-15 comparison](#benchmarksmd-2026-12-15-comparison-session-cmp-1214-1214-pack-two-runs-per-engine):
  session cmp-1214 on the 1214 pack (`white-whale:6e82f9a`), superseded on 2026-12-20 by session cmp-20261220.
- [Engine README headline, 2026-12-15](#engine-readme-headline-2026-12-15-session-cmp-1214): session cmp-1214's
  second headline table.
- [BENCHMARKS.md, 2026-12-14 comparison](#benchmarksmd-2026-12-14-comparison-session-v-1017-pack-two-runs-per-engine):
  session V on the 1017 pack, superseded on 2026-12-16 by session cmp-1214 (1214 pack).
- [Engine README headline, 2026-12-14](#engine-readme-headline-2026-12-14-session-v-1017-pack): session V's
  headline table.
- [BENCHMARKS.md, 2026-12-08 comparison](#benchmarksmd-2026-12-08-comparison-r82-three-runs-per-engine): the r82
  three-run comparison with vLLM, superseded on 2026-12-14 by session V.
- [Engine README headline, 2026-12-08 (r82) and earlier](#engine-readme-headline-2026-12-08-r82-and-earlier): the
  r82 headline table (mixed-session vLLM references), the 2026-11-29 25.6k table, the round 8–20 prompt notes and the
  report list.
- [Workstation BENCHMARKS.md, 2026-12-02 to 2026-12-08](#workstation-benchmarksmd-2026-12-02-to-2026-12-08): the r82
  production summary, the Dec 4 comparison, rounds 60–67 and round 43 (moved from `~/llm/BENCHMARKS.md`).

## BENCHMARKS.md, 2026-12-20 comparison (session cmp-20261220, 1214 pack, two runs per engine)

Moved here from [BENCHMARKS.md](../../BENCHMARKS.md) on 2026-12-21, when session cmp-20261221 ([report](../../benchmarks/reports/final-native-vs-vllm-20261221.md)) replaced White Whale's columns with `white-whale:c346924` (v1.5.0) numbers; vLLM was not re-run. Kept unchanged apart from the heading levels and names (suffix "(cmp-20261220)") and link paths; it includes the 2026-12-16 decode matrix and the "Since the comparison" sections of that version.

The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint
([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at commit
[`7227aac`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/7227aac4eb98acc35dba47dae7ca757e74a6fbb6): Diffbot's vLLM recipe plus
its own tuning, not stock vLLM), on the same two GPUs, with the same client scripts, prompts and seeds, on the
**1214 pack**.

| | |
|---|---|
| Measured | 2026-12-20 00:49 – 05:33 PST (session cmp-20261220) |
| White Whale image | `white-whale:3688164` (production since 2026-12-19: `v1.3.0` code plus the five prompt-path flags), with production's own flags |
| vLLM stack | the repository above (README-only commits since `03ce658b`), `compose/docker-compose.yml` unchanged, image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache`; a fresh LMCache disk directory per run |
| Host | CPU socket power cap 225 W, read before every run; both RTX PRO 6000 at stock clocks, 600 W limit |
| Runs | **two fresh boots per engine** (the user's standing rule), interleaved N1, V1, N2, V2 |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| Caveat | vLLM's run V2 had its Engram tables 40–43 % in the page cache (V1 71–73 %), and its prefill rows are 18–29 % slower than V1's; prefill rows also show the Δ against V1 ([page cache](#vllm-prefill-and-the-page-cache-cmp-20261220)) |
| [Drafters](../glossary.md#drafter) | on for both engines, as served (White Whale: the released [DSpark](../glossary.md#dspark) head, solo width 6; vLLM: DSpark k = 5) |
| Records | [session record](../../benchmarks/reports/final-native-vs-vllm-20261220.md) · [raw data](../../benchmarks/results/agents/session-cmp-20261220/cmp/) · [older numbers](benchmark-history.md) (session cmp-1214 of 2026-12-15 and earlier) |
| Production and release now | **Production `white-whale:c346924`** since 2026-12-21: v1.4.0 (`522d84e`) plus decode-KV reuse ([Since the comparison: decode-KV reuse](#since-the-comparison-decode-kv-reuse-cmp-20261220)). The tables below are the 2026-12-20 comparison on `3688164`; v1.4.0's own numbers: [Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220) |
| Decode matrix | C1–C6 at five context sizes, measured 2026-12-16 in session decode-matrix on `white-whale:413f851`: [Decode by concurrency and context](#decode-by-concurrency-and-context-cmp-20261220) |

**Summary of the comparison.** White Whale is faster on every decode row, on warm repeats and cached-context
restores, on user turns and on the second cold six-prompt wave. Cold single prompts were level with vLLM. vLLM was
faster on the six-client cold prime and the essays' cold prime (where White Whale had regressed ~25 % since
2026-12-15), on planning decode at seed 20261210 and at C3, on six cold edits sharing a prefix, and on the first client
of a six-prompt burst. On v1.4.0 cold single prompts are level with or faster than vLLM's comparison numbers, and the
six-client cold primes are faster ([Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220); vLLM not re-run).

- Decode: [C1](../glossary.md#c1-c6) 404k +10.3 %, C6 404k +37.8 %; 25.6k edits +56 % / +53 %; short coding decode
  +33 % to +66 %; 400k essays +53 % (second pass) and +113 % (first pass).
- Cold single prompts 60k / 196k / 505k against vLLM's run V1: +5.8 % / −0.2 % / −5.4 % [TTFT](../glossary.md#ttft)
  (14.6k / 15.2k / 14.9k against 15.4k / 15.2k / 14.1k tok/s).
- Exact repeats 47–73 % faster; restoring six cached ~401k contexts 0.84 against 1.38 s; user turns 0.199 against
  0.249 s.
- Six-client 404k [prime](../glossary.md#prime): last first token 225.8 s against vLLM's 195.1 s (V1) / 235.0 s (V2).
- Quality equal within two items of 364 (GSM8K-200 99.0 against 98.5 %, HumanEval-164 98.2 against 97.6 %); image
  input 4/4 on both.

vLLM won on these in the comparison ([details and what still holds on v1.4.0](#where-vllm-still-wins-cmp-20261220)):

- six-client cold prefill of prose: the prime (195.1 s in V1 against 225.8 s) and the essays' cold prime (170.1 s in
  V1 against 227.1 s) ([regression](#six-client-cold-prefill-regressed-cmp-20261220), fixed in v1.4.0);
- planning decode: T = 1 seed 20261210 −6.0 %, C3 aggregate −19.1 % (T = 0 and seed 1000 are level);
- six cold 25.6k edits sharing a prefix: 2.42 against 2.94 s;
- the first client of the six-prompt burst: 45.3 against 225.7 s: prompt order, not prefill speed
  ([below](#six-client-prime-first-client-against-last-first-token-cmp-20261220)).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs and
to session cmp-1214's on every hashed fixture. Neither engine faulted: [Xid](../glossary.md#xid) 0 before and after.

### Since the comparison: decode-KV reuse (cmp-20261220)

Production since 2026-12-21: `white-whale:c346924`, v1.4.0 plus `WW_PREFIX_OWN_OUTPUT_KV=1` (the next turn restores the KV
the decode wrote for the engine's previous answer, as vLLM does; [CHANGELOG](../../CHANGELOG.md#v150)).

**Method: harness bracket, vLLM not re-run.** One cold boot per arm with production's settings, controls C1 and C2
around the arm, planning set C3 T = 1 at seed bases 1000 and 20261210, CPU cap 225 W, stock GPU clocks
([session reuse-decode-kv](../../benchmarks/reports/reuse-decode-kv-20261220.md)). Not the comparison driver.

| Planning C3, T = 1, aggregate (tok/s) | Seed 1000 | Seed 20261210 |
|---|---:|---:|
| Controls C1 / C2 (v1.4.0 settings) | 251.0 / 239.0 | 263.0 / 278.0 |
| Decode-KV reuse | **283.6** | **298.4** |
| Against the controls' mean | +15.8 % | +10.3 % |

- Later requests compute 211 / 217 prompt rows instead of 1,665–2,902 (vLLM 915–966 in the comparison); the time
  other clients spend waiting for prefill falls from 4.8–5.7 % to 1.9–2.1 %.
- For scale only: the comparison's White Whale runs were 241.8 / 247.5 and vLLM's 309.7 / 295.1 (−19.1 %). The
  bracket numbers come from another method and are not a new comparison.
- Outputs of requests that extend a previous answer are no longer bit-identical to a cold prefill; quality equal
  (report, "Quality").

### Since the comparison: v1.4.0 (cmp-20261220)

Release v1.4.0 is `white-whale:522d84e`, production since 2026-12-20 ([CHANGELOG](../../CHANGELOG.md#v140)). On top of the
compared image `3688164` it brings:

- the six-client prime fix inside `WW_PROMPT_SYNC_DIET` (`2b0892a`, [session prime-regression](../../benchmarks/reports/prime-regression-20261220.md));
- `WW_DEFER_CHECKPOINT_DECODER=1` (`5f06f3b`, [session request-fixed-cost](../../benchmarks/reports/request-fixed-cost-20261220.md));
- `WW_Q_EPILOGUE_BF16=1` (`522d84e`, [session prompt-small-levers](../../benchmarks/reports/prompt-small-levers-20261220.md)).

**Method.** vLLM was not re-run: its column is the comparison's run V1, the like-for-like run
([page cache](#vllm-prefill-and-the-page-cache-cmp-20261220)). White Whale's numbers come from harness brackets on 2026-12-20, not
from the comparison driver:

- one cold boot per arm with production's settings, an empty prefix tier, CPU cap 225 W, stock GPU clocks;
- the comparison's fixtures and seeds: `tools/cold_prefill.py` seeds 602041 / 5817 (60,050 / 60,165 prompt tokens)
  and 602042 / 5818 (195,738 / 195,668), the six-client 404k prime, the 400k essays (`long_ctx.sh WORDS=127000`);
- each arm beside same-session controls; every output hash equal to the comparison's.

Prefill rate = prompt tokens ÷ TTFT, the mean over the two seeds, as in the comparison.

#### Cold single prompts (cmp-20261220)

| Run (2026-12-20) | Settings | 60k TTFT s (tok/s) | 196k TTFT s (tok/s) | 505k TTFT s (tok/s) | Source |
|---|---|---:|---:|---:|---|
| Comparison, White Whale mean | `3688164` | 4.12 (14,604) | 12.85 (15,230) | 33.82 (14,938) | [Prefill](#prefill-cmp-20261220) |
| Comparison, vLLM V1 | — | 3.89 (15,446) | 12.87 (15,202) | 35.75 (14,130) | [Prefill](#prefill-cmp-20261220) |
| Deferred decoder, arm X | the `5f06f3b` settings (branch image `9cf33cb`) | 3.84 (15,643) | 12.40 (15,781) | 33.77 (14,953) | [request-fixed-cost §4](../../benchmarks/reports/request-fixed-cost-20261220.md#4-cold-bracket-c1--x--c2-11081116) |
| Deferred decoder, re-qualification RX | `5f06f3b` | 3.83 (15,684) | 12.37 (15,824) | — | [request-fixed-cost §9](../../benchmarks/reports/request-fixed-cost-20261220.md#9-promotion-2026-12-20-1238--1310-pst) |
| `wq_b` epilogue, arm X1 | v1.4.0 (`522d84e`) | 3.76 (15,978) | 12.20 (16,040) | — | [prompt-small-levers §4](../../benchmarks/reports/prompt-small-levers-20261220.md#4-cold-ttft-steps-c1--c2) |
| F5 confirmation, arm X1 | v1.4.0 | 3.94 (15,294) | 12.26 (15,960) | — | [prompt-small-levers §8.2](../../benchmarks/reports/prompt-small-levers-20261220.md#82-cold-ttft-c--x--c--x--c-f5-only) |
| F5 confirmation, arm X2 | v1.4.0 | 3.78 (15,919) | 12.18 (16,073) | — | same |

- **Against vLLM V1, prefill rate:** v1.4.0 −1.0 to +3.4 % at 60k and +5.0 to +5.7 % at 196k (three arms); the
  `5f06f3b` settings +5.8 % at 505k (one sample; 505k not measured on v1.4.0).
- **60k spread:** seed 602041, the first timed prompt of each boot, is bimodal across boots (3.79 or 4.07–4.21 s); the
  F5 confirmation's X1 drew the slow mode.
- **Moved work.** Part of the deferred decoder's TTFT gain is moved past the first token
  ([request-fixed-cost §8.1](../../benchmarks/reports/request-fixed-cost-20261220.md#81-whole-requests-on-identical-text-part-a-cold-boots-lc1--lx--lc2)):

  | Size (generated tokens) | First token | Token 2 | Whole request |
  |---|---:|---:|---:|
  | 60k (512) | −4.7 to −5.1 % | −0.9 to −1.1 % | −0.5 to −1.1 % |
  | 196k (2,048) | −2.4 to −2.7 % | −0.1 to −0.5 % | −0.1 to −0.5 % |

  Against the same-session controls, identical text. Only a request alone in its step defers; six-client primes and
  C6 waves never do.

#### Six-client cold prefill (cmp-20261220)

| Measure | v1.4.0 line | Comparison, White Whale | Comparison, vLLM V1 | Δ against V1 | Source |
|---|---:|---:|---:|---:|---|
| Six-client 404k prime, last first token (s) | **158.6 / 158.7** (`2b0892a`); **157.0** (v1.4.0) | 225.8 | 195.1 | −18.7 / −19.5 % | [prime-regression §3](../../benchmarks/reports/prime-regression-20261220.md#3-fixes-steps-bd), [raw](../../benchmarks/results/agents/prime-regression-20261220/table-all.md); [prompt-small-levers §8.3](../../benchmarks/reports/prompt-small-levers-20261220.md#83-prime-and-decode-one-boot-each), [raw](../../benchmarks/results/agents/prompt-small-levers-20261220/bracket-confirm/XPF/prime.jsonl) |
| The same, harness prime wall (s) | 160.2 / 160.2 (`2b0892a`); 158.8 (v1.4.0) | — | — | — | same |
| 400k essays, cold prime of six ~401k (s) | **159.4** (`2b0892a`) | 227.1 | 170.1 | −6.3 % | [prime-regression §7](../../benchmarks/reports/prime-regression-20261220.md#7-addendum-2026-12-20-0800--0827-pst-qualification-against-production) |

- The prime wall is the harness's time for the whole prime request (≥ the last first token); the comparison's
  measure is the last first token.
- The essays were not re-run on `5f06f3b` or `522d84e`. `WW_Q_EPILOGUE_BF16` allocates nothing, and the deferred
  decoder does not defer when six prompts share a step.
- The v1.4.0 prime is one boot (XPF); its control boot on the same image with `WW_Q_EPILOGUE_BF16=0` took 162.1 s wall.

#### Decode (cmp-20261220)

Flat. Two-boot F5 follow-up on `522d84e`, harness `warm_bracket.sh` after a cold six-client prime
([prompt-small-levers §9](../../benchmarks/reports/prompt-small-levers-20261220.md#9-addendum-2026-12-20-1719--1753-pst-decode-vram-floor-and-the-verdict-under-the-projects-keep-rule)):

| Boots | C1 404k tok/s | C6 404k tok/s |
|---|---:|---:|
| v1.4.0 (DX1 / DX2) | 316.1 / 317.3 | 583.0 / 585.7 |
| Controls, `WW_Q_EPILOGUE_BF16=0` (DC1 / DC2) | 305.9 / 316.0 | 581.8 / 586.3 |

- The harness's C6 window differs from the comparison driver's, so compare these rows with their controls, not with
  the [Decode](#decode-cmp-20261220) table (592.1 tok/s there).
- Earlier guards agree: warm C1 404k flat with the deferred decoder (17.25 against 17.10–17.28 ms per step), C1 / C6 /
  25k flat with the prime fix.

### Decode by concurrency and context (cmp-20261220)

Aggregate and per-client decode throughput at C1–C6 and five context sizes, measured 2026-12-16 in session
decode-matrix, a separate session before the five prompt-path flags of 2026-12-19
([session record](../../benchmarks/reports/decode-matrix-20261216.md), [raw data](../../benchmarks/results/agents/session-decode-matrix-20261216/)).
The flags do not touch decode: the comparison below found White Whale's decode rows within 1.2 % of 2026-12-15's.

| | |
|---|---|
| Measured | 2026-12-16 12:11 – 14:12 PST, runs N1, V1 (replaced by V1b), N2, V2, V1b; two fresh boots per engine |
| White Whale | `white-whale:latest` = `413f851` (`v1.0.0` code plus boot progress logging), production's own flags |
| vLLM stack | the repository above at `03ce658b`, compose file unchanged, a fresh LMCache directory per run |
| Host | CPU socket cap 225 W; both RTX PRO 6000 at stock: no clock offset, no V-F curve (LACT), 600 W power limit; recorded at the start, before every run and at the end, unchanged |
| Fixture | the 25.6k code-edit task (`tools/edit_scaling.py`) with the module sized per context, every client its own module (no shared prefix), greedy, the server's default thinking, 1,500 output tokens per request (every request stops on length) |
| Contexts | prompt tokens per client, as both engines reported them: 4,095 / 25,629 / 32,807 / 131,129 / 399,929 |
| Window | prompts prefilled first (one untimed wave per context), then per client count one warm-up and two measured waves; the window runs from the first client's first token to the last client's last byte |
| Aggregate tok/s | (generated tokens − one first token per client) ÷ window; per-client tok/s = (1,500 − 1) ÷ that client's first token → last byte |
| Statistic | mean of the two measured waves per run; run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means |

**Summary.** White Whale is faster in all 30 cells: aggregate +25 to +118 %, C1 +51 to +118 %, C6 +25 to +35 %.

- vLLM is slower at C5 than at C4 in every context and run ([below](#vllm-at-c5-cmp-20261220)).
- White Whale's aggregate stops growing after C5 (C6 within −4 to +1 % of C5 from ~25k up).
- White Whale's outputs were identical across its two runs (315 of 315 rows); run-to-run spread ≤ 2.3 % for White
  Whale, ≤ 11.2 % (mean 3.9 %) for vLLM.
- No fault: Xid 0 before and after every boot.

#### Aggregate decode tok/s, White Whale / vLLM (cmp-20261220)

| Context (prompt tokens per client) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | **419** / 278 | **596** / 419 | **722** / 531 | **786** / 606 | **847** / 426 | **896** / 702 |
| ~25k (25,629) | **450** / 276 | **618** / 422 | **729** / 506 | **815** / 578 | **874** / 405 | **863** / 642 |
| ~32k (32,807) | **602** / 276 | **634** / 412 | **682** / 478 | **752** / 557 | **806** / 392 | **811** / 648 |
| ~128k (131,129) | **457** / 261 | **524** / 380 | **633** / 466 | **706** / 519 | **761** / 370 | **730** / 572 |
| ~400k (399,929) | **424** / 265 | **496** / 341 | **594** / 437 | **663** / 460 | **689** / 331 | **682** / 507 |

Bold marks the leading engine per row; rows where the engines are within 2 % are not bolded.

#### Aggregate decode tok/s per run (cmp-20261220)

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | 277.7 | +51.0 % |
| ~4k | 2 | 596.2 / 596.3 | **596.2** | 433.1 / 404.1 | 418.6 | +42.4 % |
| ~4k | 3 | 723.6 / 721.3 | **722.4** | 552.4 / 510.2 | 531.3 | +36.0 % |
| ~4k | 4 | 786.8 / 785.7 | **786.2** | 625.9 / 586.1 | 606.0 | +29.7 % |
| ~4k | 5 | 844.9 / 848.1 | **846.5** | 423.0 / 428.6 | 425.8 | +98.8 % |
| ~4k | 6 | 899.7 / 891.4 | **895.6** | 708.8 / 696.1 | 702.4 | +27.5 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | 276.0 | +62.9 % |
| ~25k | 2 | 620.0 / 615.7 | **617.9** | 427.1 / 416.1 | 421.6 | +46.6 % |
| ~25k | 3 | 728.0 / 729.3 | **728.6** | 490.8 / 521.7 | 506.2 | +43.9 % |
| ~25k | 4 | 814.2 / 815.8 | **815.0** | 576.9 / 579.1 | 578.0 | +41.0 % |
| ~25k | 5 | 868.7 / 878.9 | **873.8** | 407.0 / 403.7 | 405.3 | +115.6 % |
| ~25k | 6 | 858.8 / 867.6 | **863.2** | 639.5 / 643.8 | 641.6 | +34.5 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | 276.0 | +118.1 % |
| ~32k | 2 | 633.6 / 634.5 | **634.1** | 419.2 / 404.8 | 412.0 | +53.9 % |
| ~32k | 3 | 682.4 / 682.4 | **682.4** | 497.1 / 458.4 | 477.8 | +42.8 % |
| ~32k | 4 | 752.0 / 751.2 | **751.6** | 568.5 / 544.6 | 556.6 | +35.0 % |
| ~32k | 5 | 806.0 / 806.3 | **806.2** | 393.7 / 389.4 | 391.5 | +105.9 % |
| ~32k | 6 | 809.6 / 812.1 | **810.9** | 650.1 / 645.0 | 647.6 | +25.2 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | 260.9 | +75.0 % |
| ~128k | 2 | 523.2 / 524.0 | **523.6** | 380.8 / 379.0 | 379.9 | +37.8 % |
| ~128k | 3 | 633.0 / 632.0 | **632.5** | 440.1 / 492.3 | 466.2 | +35.7 % |
| ~128k | 4 | 705.7 / 705.4 | **705.6** | 525.4 / 512.2 | 518.8 | +36.0 % |
| ~128k | 5 | 762.0 / 760.6 | **761.3** | 368.8 / 372.1 | 370.5 | +105.5 % |
| ~128k | 6 | 729.7 / 729.6 | **729.7** | 587.2 / 557.1 | 572.2 | +27.5 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | 265.3 | +59.7 % |
| ~400k | 2 | 496.1 / 495.3 | **495.7** | 350.9 / 330.8 | 340.9 | +45.4 % |
| ~400k | 3 | 594.1 / 593.8 | **594.0** | 438.8 / 435.5 | 437.1 | +35.9 % |
| ~400k | 4 | 663.2 / 663.2 | **663.2** | 472.9 / 447.5 | 460.2 | +44.1 % |
| ~400k | 5 | 689.3 / 688.1 | **688.7** | 330.6 / 332.2 | 331.4 | +107.8 % |
| ~400k | 6 | 689.2 / 673.9 | **681.6** | 495.5 / 518.1 | 506.8 | +34.5 % |

#### Per-client decode tok/s (cmp-20261220)

Mean over the clients of a cell and its two measured waves. The slowest client of each wave is in the
[session record](../../benchmarks/reports/decode-matrix-20261216.md#slowest-client-per-wave).

| Context | C | White Whale N1 / N2 | White Whale mean | vLLM V1b / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 418.9 / 419.4 | **419.2** | 284.8 / 270.6 | 277.7 | +51.0 % |
| ~4k | 2 | 342.7 / 342.6 | **342.6** | 222.0 / 210.1 | 216.1 | +58.6 % |
| ~4k | 3 | 328.8 / 329.2 | **329.0** | 186.9 / 178.3 | 182.6 | +80.2 % |
| ~4k | 4 | 275.8 / 277.8 | **276.8** | 159.9 / 153.2 | 156.6 | +76.8 % |
| ~4k | 5 | 238.7 / 238.9 | **238.8** | 86.1 / 87.4 | 86.7 | +175.3 % |
| ~4k | 6 | 209.5 / 209.3 | **209.4** | 121.0 / 119.9 | 120.5 | +73.8 % |
| ~25k | 1 | 449.6 / 449.6 | **449.6** | 281.6 / 270.3 | 276.0 | +62.9 % |
| ~25k | 2 | 369.9 / 369.2 | **369.6** | 216.6 / 217.0 | 216.8 | +70.4 % |
| ~25k | 3 | 296.7 / 296.1 | **296.4** | 178.1 / 178.2 | 178.2 | +66.3 % |
| ~25k | 4 | 250.4 / 251.1 | **250.8** | 150.1 / 150.7 | 150.4 | +66.7 % |
| ~25k | 5 | 217.4 / 218.6 | **218.0** | 85.9 / 83.5 | 84.7 | +157.4 % |
| ~25k | 6 | 183.9 / 184.3 | **184.1** | 113.3 / 113.5 | 113.4 | +62.4 % |
| ~32k | 1 | 601.3 / 602.8 | **602.1** | 272.5 / 279.4 | 276.0 | +118.1 % |
| ~32k | 2 | 399.6 / 400.3 | **400.0** | 218.5 / 209.3 | 213.9 | +87.0 % |
| ~32k | 3 | 314.4 / 312.0 | **313.2** | 175.3 / 164.4 | 169.8 | +84.4 % |
| ~32k | 4 | 259.9 / 259.8 | **259.8** | 147.7 / 145.8 | 146.8 | +77.0 % |
| ~32k | 5 | 224.3 / 223.9 | **224.1** | 81.9 / 80.5 | 81.2 | +176.0 % |
| ~32k | 6 | 189.6 / 189.6 | **189.6** | 114.0 / 112.6 | 113.3 | +67.4 % |
| ~128k | 1 | 456.7 / 456.4 | **456.5** | 270.0 / 251.9 | 260.9 | +75.0 % |
| ~128k | 2 | 324.8 / 325.6 | **325.2** | 197.8 / 197.6 | 197.7 | +64.5 % |
| ~128k | 3 | 263.9 / 263.8 | **263.9** | 166.0 / 170.8 | 168.4 | +56.7 % |
| ~128k | 4 | 219.7 / 219.7 | **219.7** | 138.1 / 141.5 | 139.8 | +57.1 % |
| ~128k | 5 | 191.1 / 190.6 | **190.8** | 78.3 / 78.7 | 78.5 | +143.1 % |
| ~128k | 6 | 165.0 / 164.7 | **164.8** | 105.1 / 103.9 | 104.5 | +57.7 % |
| ~400k | 1 | 424.1 / 423.2 | **423.7** | 277.6 / 252.9 | 265.3 | +59.7 % |
| ~400k | 2 | 287.2 / 286.3 | **286.7** | 192.9 / 174.5 | 183.7 | +56.1 % |
| ~400k | 3 | 243.1 / 243.3 | **243.2** | 159.9 / 152.9 | 156.4 | +55.5 % |
| ~400k | 4 | 209.6 / 209.7 | **209.7** | 124.4 / 124.0 | 124.2 | +68.8 % |
| ~400k | 5 | 179.0 / 178.9 | **178.9** | 73.1 / 72.2 | 72.7 | +146.2 % |
| ~400k | 6 | 156.5 / 154.6 | **155.6** | 91.8 / 91.5 | 91.7 | +69.7 % |

#### Notes on the matrix (cmp-20261220)

<a id="vllm-at-c5-cmp-20261220"></a>**vLLM at C5.**

- Aggregate 331–426 tok/s against 460–606 at C4, per client 73–87 against 124–157; every C5 wave of every vLLM run
  is below both C4 waves of its run and context.
- The stack captures CUDA graphs for 1, 2, 4, 6, 8, 12, 16, 24, 32 and 36 tokens per step, and with DSpark k = 5
  five sequences fill 30 rows, which pads to 32, not a multiple of 6.
- Likely cause (untested): C5 steps leave the full decode graph. The C4 and C6 cells are the better guide to vLLM's
  scaling.

**Other notes:**

- **White Whale from C5 to C6:** the aggregate is flat (−4.1 to +0.6 % from ~25k up, +5.8 % at ~4k); per client C6 is
  12–16 % below C5.
- **Content:** both engines think on this fixture and write different texts (vLLM's also differ run to run).
  Reasoning tokens per request are 389–623 on White Whale and 349–606 on vLLM, so part of a cell-to-cell difference
  within one engine is content: White Whale's ~32k C1 (602 tok/s) is the request with the fewest reasoning tokens.
- **Warm first token** (median over C1–C6 rows): White Whale 0.14–0.31 s, vLLM 0.31–1.35 s, the module prefix
  restored on both.
- **Page cache:** the Engram tables were 87–100 % resident during the White Whale runs and 6–39 % during the vLLM
  runs; the shard read before each run did not stay resident beside vLLM, as in session cmp-1214
  ([below](#vllm-prefill-and-the-page-cache-cmp-20261220)). vLLM's decode reads the rows it misses from NVMe every step; how much a warm
  cache would add was not measured.
- **Content, not context, moves the single-client cells:** each cell times two edit tasks, and the edited function
  differs per context; White Whale's two 25k tasks ran at 534 and 366 tok/s. The 32k C1 cell's two tasks happen to suit
  its drafters.
- **Run V1 replaced:** one vLLM reply in V1's ~400k C6 warm-up wave failed the fixture's requested-function check, which
  then dropped the cell; the check is now recorded instead of enforced, and V1b replaced V1. V1's other 29 cells lie
  within −6.8 to +5.0 % of the V1b / V2 mean.

### Results (cmp-20261220)

Session cmp-20261220 (2026-12-20), as in the header table. Rates are aggregate tokens/s.

#### Prefill (cmp-20261220)

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % | Δ % against V1 |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, prompt tokens / TTFT, mean of sets a and b) | 14,601 / 14,608 | **14,604** | 15,446 / 11,490 | 13,468 | +8.4 % | -5.5 % |
| Cold prefill rate 196k (tok/s) | 15,223 / 15,237 | **15,230** | 15,202 / 11,309 | 13,255 | +14.9 % | +0.2 % |
| Cold prefill rate 505k (tok/s) | 14,944 / 14,932 | **14,938** | 14,130 / 10,700 | 12,415 | +20.3 % | +5.7 % |
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.12 / 4.11 | **4.12** | 3.89 / 5.23 | 4.56 | -9.8 % | +5.8 % |
| Cold TTFT 196k (s) | 12.86 / 12.84 | **12.85** | 12.87 / 17.31 | 15.09 | -14.8 % | -0.2 % |
| Cold TTFT 505k (s) | 33.80 / 33.83 | **33.82** | 35.75 / 47.21 | 41.48 | -18.5 % | -5.4 % |
| Six-client 404k cold prime: last first token (s) | 226.0 / 225.6 | 225.8 | 195.1 / 235.0 | **215.1** | +5.0 % | +15.7 % |
| Prime aggregate prefill rate (tok/s) | 10,724 / 10,743 | 10,734 | 12,421 / 10,315 | **11,368** | -5.6 % | -13.6 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 160.8 / 159.8 | **160.3** | 182.6 / 233.3 | 208.0 | -22.9 % | -12.2 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 227.6 / 226.7 | 227.1 | 170.1 / 222.6 | **196.4** | +15.7 % | +33.5 % |
| 400k needles: mean s per request | 29.1 / 29.2 | **29.2** | 29.8 / 38.0 | 33.9 | -14.0 % | -2.3 % |

- vLLM's V2 ran with its Engram tables 40–43 % in the page cache, V1 with 71–73 %; V1's cold prompts match session
  cmp-1214's vLLM within 1 % ([below](#vllm-prefill-and-the-page-cache-cmp-20261220)). The V1 column is the like-for-like
  comparison.
- White Whale's single cold prompts are 10–15 % faster than on 2026-12-15, from the five prompt-path flags promoted on
  2026-12-19 ([How the engine got here](#how-the-engine-got-here-cmp-20261220)).
- White Whale's cold rows on v1.4.0: [Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220).

#### Six-client cold prefill regressed (cmp-20261220)

White Whale's six-client cold prefill of prose prompts is ~25 % slower than in session cmp-1214, in both runs, with
identical outputs:

| Fixture (White Whale, mean of two runs) | 2026-12-15 (`6e82f9a`) | 2026-12-20 (`3688164`) | Change |
|---|---:|---:|---:|
| Six-client 404k prime, last first token (s) | 180.2 | 225.8 | +25.3 % |
| 400k essays pass 1, cold prime of six ~401k (s) | 181.6 | 227.1 | +25.1 % |
| Second cold 6 x 404k, code histories (C6 wave 0, s) | 180.7 | 160.3 | −11.3 % |
| Six cold 25.6k edits sharing a prefix, slowest first token (s) | 2.68 | 2.94 | +9.7 % |

- During the prime and the essays' cold prime, free VRAM fell to 6–58 MiB on GPU 1 (median 0.6–0.8 GiB; 2026-12-15:
  ~1.7 GiB), and the server logged ~4,400 pooled-scratch recoveries in each (2026-12-15: 2–16).
- The coding wave between them had ~1.5 GiB free and no recovery.
- The 2026-12-19 brackets that promoted the five flags timed single cold prompts only
  ([report](../../benchmarks/reports/final-native-vs-vllm-20261220.md#six-client-cold-prefill-regressed)).
- **Fixed** in `white-whale:2b0892a` (2026-12-20, part of v1.4.0): diet chunks keep the pooled transients
  ([session prime-regression](../../benchmarks/reports/prime-regression-20261220.md)); the numbers after the fix:
  [Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220).

#### Time to first token (cmp-20261220)

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Warm exact-repeat TTFT 60k (s) | 0.100 / 0.082 | **0.091** | 0.169 / 0.176 | 0.172 | -47.2 % |
| Warm exact-repeat TTFT 196k (s) | 0.077 / 0.079 | **0.078** | 0.258 / 0.256 | 0.257 | -69.7 % |
| Warm exact-repeat TTFT 505k (s) | 0.108 / 0.109 | **0.108** | 0.417 / 0.381 | 0.399 | -72.9 % |
| Six-client 404k cold prime: mean TTFT (s) | 225.9 / 225.5 | 225.7 | 122.0 / 140.2 | **131.1** | +72.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 225.8 / 225.5 | 225.7 | 45.4 / 45.2 | **45.3** | +398.3 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.62 / 2.03 | 1.83 | -62.2 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.36 | 0.38 | -65.3 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.92 / 2.96 | 2.94 | 2.37 / 2.48 | **2.42** | +21.3 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.23 / 0.28 | **0.25** | 0.60 / 0.58 | 0.59 | -57.2 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.86 / 0.81 | **0.84** | 1.36 / 1.41 | 1.38 | -39.6 % |
| Agent turns: tool turns, median TTFT (s) | 0.175 / 0.175 | 0.175 | 0.175 / 0.180 | 0.178 | -1.6 % |
| Agent turns: user turns, median TTFT (s) | 0.199 / 0.198 | **0.199** | 0.248 / 0.249 | 0.249 | -20.2 % |
| Agent turns: all requests, median TTFT (s) | 0.162 / 0.157 | **0.160** | 0.187 / 0.197 | 0.192 | -16.7 % |

- Agent turns: two closed-loop planning halves (greedy, 2 s think time, exact re-send); White Whale's `repeat`
  requests (0.070–0.074 s median) are not in the rows.

#### Six-client prime: first client against last first token (cmp-20261220)

The six-client 404k cold prime shows White Whale's first client at 225.7 s against vLLM's 45.3 s. **The first-client
gap is a scheduling choice, not prefill speed**; the last first token is the prefill measure, and there vLLM V1 is
faster this time ([above](#six-client-cold-prefill-regressed-cmp-20261220)).

| Engine | Prompt order | First / mean / last first token (s) |
|---|---|---|
| White Whale (production) | round robin (`WW_PROMPT_ORDER=rr`): every step advances all six prompts together | 225.7 / 225.7 / 225.8 |
| vLLM | roughly one prompt at a time | 45.3 / 131.1 / 215.1 (V1 195.1, V2 235.0 last) |

- White Whale has an arrival-order mode, `WW_PROMPT_ORDER=arrival:short=32768` (runtime-switchable through
  `/admin/flags`, [CONFIGURATION.md](../../CONFIGURATION.md)). Measured on this fixture (1017 pack):

  | Session | Order and eviction | First / mean / last first token (s) | First warm C6 wave after the prime | Agent turns |
  |---|---|---|---|---|
  | [W](../../benchmarks/reports/session-w-20261213.md) | arrival + `WW_PREFIX_EVICT=burst` | 30.9 / 107.0 / 183.0 (round robin 180.0 / 180.7 / 180.9) | −3.9 % | — |
  | [X](../../benchmarks/reports/session-x-20261213.md) | arrival + `chain` | 31.9 / 108.7 / 186.4 | −1.9 % | closed-loop user-turn median +0.6 / +0.7 s |

  Outputs were identical. Not promoted, because of the slower first warm wave and the slower user turns.
- Prefix-tier eviction has changed since (`chain` promoted in session X, queue pins in session AC), so the trade-off
  may differ now; a re-measurement is an open item ([ledger](../../benchmarks/experiment-ledger.md#open-items-2026-12-09)).
- Six agents starting cold at the same instant is rare in use; the common case is one cold prompt while others decode.

#### Decode (cmp-20261220)

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.7 / 316.8 | **317.2** | 291.5 / 283.9 | 287.7 | +10.3 % |
| C1 404k step (ms) | 17.25 / 17.29 | **17.27** | 17.76 / 17.90 | 17.83 | -3.1 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.19 / 5.09 | 5.14 | +6.9 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 592.6 / 591.7 | **592.1** | 428.6 / 430.8 | 429.7 | +37.8 % |
| C6 404k step from client spans (ms) | 43.4 / 43.5 | **43.4** | 67.8 / 68.2 | 68.0 | -36.2 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | 4.29 | 4.85 / 4.90 | **4.87** | -12.0 % |
| 25.6k edits C1, measured wave (tok/s) | 453.2 / 452.8 | **453.0** | 299.6 / 281.5 | 290.6 | +55.9 % |
| 25.6k edits C6, measured wave (tok/s) | 882.0 / 887.4 | **884.7** | 581.5 / 574.6 | 578.0 | +53.0 % |
| Short coding decode C1, median of 6 waves (tok/s) | 461.6 / 459.7 | **460.7** | 285.0 / 270.6 | 277.8 | +65.8 % |
| Short coding decode C4 (tok/s) | 827.3 / 827.8 | **827.6** | 575.2 / 577.6 | 576.4 | +43.6 % |
| Short coding decode C6 (tok/s) | 875.7 / 873.3 | **874.5** | 662.6 / 653.6 | 658.1 | +32.9 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 315.4 / 315.1 | **315.3** | 149.7 / 146.2 | 147.9 | +113.1 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 337.9 / 338.2 | **338.1** | 226.9 / 215.6 | 221.2 | +52.8 % |
| Boot to serving (s) | 79 / 95 | **87** | 329 / 318 | 324 | -73.1 % |

- C1 404k: White Whale's step is 3.1 % shorter and it commits 7 % more tokens per step.
- C6 404k: vLLM commits more tokens per step per sequence (4.87 against 4.29); White Whale's step is 36 % shorter.
- The 400k essays' first pass includes vLLM's first-use kernel compilation; the second pass is the fair decode
  comparison.
- White Whale's decode rows are within 1.2 % of 2026-12-15's (same outputs); the prompt-path flags do not touch decode.

#### Throughput by content class (cmp-20261220)

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](../../benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 315–338 tok/s against 592 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
- The per-class acceptance figures in the table were measured on the 1017 pack (code-tuned drafter head); on 1214 the
  released head lands 5.49 tokens per C1 404k coding step against the code head's 6.10 (session cmp-1214).
- Loosening the [confidence gate](../glossary.md#confidence-gate) does not fix prose
  ([ledger](../../benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). At ~400k ×6 essays, against
  gate 0.4/0.1:
  - gate 0.2/0.1 lost 8 %;
  - gate 0.1/0 lost 33 %.
- The released drafter head is no better on prose (+0.01–0.02 tokens).
- The drafter attends to a 128-position window of target features (study §2).
- The 2026-12-09 live probes and the 2026-12-10 think-style runs are in the [benchmark history](#throughput-by-content-class).

#### Planning set: White Whale vs vLLM (same drafter) (cmp-20261220)

The app fixture (`tools/app_build.py`, ~40k history) on both engines, C1 unless noted. vLLM gets thinking and `high`
through `chat_template_kwargs`.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Planning C1, T = 0 (tok/s) | 197.4 / 197.1 | 197.3 | 197.2 / 200.6 | 198.9 | -0.8 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 184.6 / 186.9 | 185.7 | 186.7 / 187.0 | 186.8 | -0.6 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 179.2 / 182.2 | 180.7 | 194.4 / 190.4 | **192.4** | -6.0 % |
| Planning C3, T = 1, aggregate (tok/s) | 241.8 / 247.5 | 244.7 | 309.7 / 295.1 | **302.4** | -19.1 % |
| Default (code) set C1, T = 0 (tok/s) | 652.8 / 655.6 | **654.2** | 324.2 / 307.2 | 315.7 | +107.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 233.4 / 237.3 | 235.3 | 252.7 / 236.7 | **244.7** | -3.8 % |

| Drafts per step | White Whale accepted (proposed) | vLLM accepted of 5, V1 / V2 |
|---|---|---|
| Planning, T = 0 | 2.19 (3.34) | 2.27 / 2.39 |
| Planning, T = 1, seed 1000 | 2.04 (3.20) | 2.01 / 2.11 |
| Planning, T = 1, seed 20261210 | 1.89 (3.00) | 2.15 / 2.17 |
| Planning C3, T = 1 | 1.71–1.73 (~2.6) | 2.12 / 2.14 |
| Default set, T = 0 | 17.26 (20.88) | 4.28 / 4.13 |

- The texts differ between the engines (sampler, rng, thinking enablement), so these rows compare speed, not
  same-text cost. White Whale's texts equal its 2026-12-15 texts except planning C3, which is not deterministic.
- **Default set at T = 0 (+107 %):** both engines hit the output limit on every task. On three of White Whale's five
  tasks the greedy text repeats and its lookup drafter accepts 24–42 tokens per step; the row compares two different
  texts, not the engines.
- Thinking tokens per task on planning T = 1 (seed 20261210): White Whale 17.2k, vLLM 10.5k / 7.8k.
- vLLM's per-position acceptance on planning T = 1 (seed 1000): 0.77–0.78 / 0.53–0.55 / 0.35–0.37 / 0.22–0.25 /
  0.14–0.17 for positions 1–5.

#### Run-to-run spread (cmp-20261220)

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | every decode and cold-prefill row | ≤ 0.6 % |
| White Whale | planning and default sets, agent turns, warm repeats 196k / 505k | ≤ 3.1 % |
| White Whale | boot / essays restore / 60k warm repeat (0.100 against 0.082 s) / 25.6k C6 median first token | 18.4 / 6.0 / 19.8 / 19.6 % |
| vLLM | C1, C6, 25.6k C6, short C4 / C6, essays pass 1 decode | ≤ 2.6 % |
| vLLM | 25.6k C1, short C1, essays pass 2, planning and default sets | 0.2–6.5 % |
| vLLM | prefill-dominated rows (cold prompts, prime, second wave, essays prime, 400k needles) | 18.5–29.4 % (V2's page cache) |

### vLLM prefill and the page cache (cmp-20261220)

Both engines read the two Engram tables (shards 47 and 48, 55.5 GB each) through the page cache. Before each run's
warm-up both shards were read once (`cat` to `/dev/null`), the same for all four runs.

| Run | At serving | After the read | After the prime | After the cold prompts | IO stall (full, avg300) after the prime |
|---|---:|---:|---:|---:|---:|
| White Whale N1 / N2 | 99.6 / 88.7 % | 100 / 100 % | 100 / 100 % | 100 / 100 % | 1.9 / 2.6 % |
| vLLM V1 / V2 | 0.0 / 0.0 % | 0.8 / 1.1 % | 72.7 / 42.8 % | 71.0 / 41.8 % | 5.3 / 15.5 % |

- The read did not warm vLLM: with vLLM running (~140 GiB host memory in use) the read pages did not stay. Its own
  prime filled the cache.
- **V2's cache was colder than V1's:** 43 % against 73 % after the prime, with 2 GiB of free memory and a 15–20 % IO
  stall. A build from another agent's worktree ran on the host through V2 (frozen only inside the timed windows); it is
  the likely cause, not proven ([report](../../benchmarks/reports/final-native-vs-vllm-20261220.md#vllm-and-the-engram-page-cache)).
- V1 (73 % resident) reproduces session cmp-1214's vLLM prefill (64–75 % resident) within 1 %; the prefill table's
  "against V1" column is the like-for-like comparison.
- The vLLM stack's own repository measured 38.3–39.0 s at 505k with the page cache dropped before boot at 225 W, so
  the cache matters less than V2 suggests when the host is otherwise idle; V2's 47.2 s is outside that range.

### Correctness (cmp-20261220)

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness**, N1 = N2 = session cmp-1214 on every hashed fixture: prime 6/6 = reference, C6 404k
  18/18 and C1 3/3 = `A1_TURN1`, 25k C6 2/2 = `REF25`, single prompts, warm repeats, short decode, essays, the 100k
  (`NEEDLE_REF`) and 400k needles, planning and default sets at T = 0 and T = 1.
- **vLLM:** prime, 100k and 400k needles, essay primes and the cold set-a prompts identical across runs; most decode
  fixtures, the set-b prompts and the T = 0 app sets differed between runs.

### Quality (cmp-20261220)

Once per engine, not timed: the vLLM stack's `bench/run_quality.sh` (greedy, thinking off, HumanEval sandboxed) against
each engine's OpenAI endpoint, then the harness needles.

| Check | White Whale | vLLM |
|---|---|---|
| GSM8K first 200 | 99.0 % | 98.5 % |
| HumanEval 164 | 98.2 % | 97.6 % |
| Short-context sweep, tool calls | 11/11, OK | 11/11, OK |
| Image input | 4/4 | 4/4 |
| Needles ~100k / ~249k / ~448k (recipe) | all found | all found |
| Needles 400k / 100k (harness, 400 tokens) / 100k (2,000 tokens) | 5/5, 4/5, 4/5 | 5/5, 4/5, 5/5 |

- The probes differ on two items (vLLM fails GSM8K item 100 and HumanEval/32); both engines' probe results equal
  their 2026-12-15 results item for item.
- Both miss the 100k needle at depth 0.05 (empty answer) at 400 tokens; at 2,000 tokens vLLM found it this time.

### Where vLLM still wins (cmp-20261220)

The comparison's rows, with what holds on v1.4.0. vLLM was not re-run after the comparison.

**No longer vLLM wins on v1.4.0** ([Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220)):

- **Cold single prompts.** In the comparison vLLM V1 led at 60k (TTFT +5.8 %), the engines were level at 196k
  (−0.2 %) and White Whale led at 505k (−5.4 %). v1.4.0's prefill rate against V1: 60k −1.0 to +3.4 %, 196k +5.0 to
  +5.7 %; 505k +5.8 % on the `5f06f3b` settings. Part of the 60k gain is moved to token 2.
- **Six-client cold prefill of prose.** In the comparison vLLM V1 led the prime's last first token (195.1 against
  225.8 s) and the essays' cold prime (170.1 against 227.1 s), from a White Whale memory regression
  ([above](#six-client-cold-prefill-regressed-cmp-20261220)). After the fix: prime 157.0–158.7 s, essays 159.4 s.

**Still vLLM wins:**

1. **Planning decode at ~40–55k context** (T = 1 seed 20261210 −6.0 %, C3 aggregate −19.1 %; T = 0 −0.8 % and seed
   1000 −0.6 % are level; [FINDINGS.md §6](../../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - vLLM verifies 5 drafts per step; White Whale's gate cuts its chains near 3.
   - The v1.4.0 changes are on the prompt path; planning was not re-compared with vLLM.
2. **Six cold 25.6k edits sharing a prefix** (2.42 against 2.94 s; White Whale 2.68 s on 2026-12-15). Not re-measured
   on v1.4.0.
3. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 45.3 s against 225.7 s in the
   comparison (156.2 s on v1.4.0, one boot, where all six first tokens still arrive together).
   - A prompt-order choice ([above](#six-client-prime-first-client-against-last-first-token-cmp-20261220)); arrival order was
     measured in sessions W and X and not promoted; a re-measurement on the current eviction is open.
4. **C6 404k tokens per step** (4.87 against 4.29 per sequence); White Whale's shorter step still decodes 38 % faster.

Tool-turn TTFT, which vLLM led on 2026-12-15 (0.174 against 0.191 s), is level now (0.178 against 0.175 s).

### Method (cmp-20261220)

- **White Whale:** `white-whale:3688164` (`sha256:dd0247d06552`, revision `3688164e`), booted by the harness with the
  224 `WW_*` values of the running production container as boot arguments (the five prompt-path flags among them).
  On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](../glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, except `WW_DEFAULT_MAX_TOKENS` (65536, the
  rotation tool's value; the production container of that morning had it empty). Every fixture sends its own limit.
- **vLLM:** the stack's `compose/docker-compose.yml` (sha256 `774ae611f18d34e7`, unchanged since `03ce658b`), image
  `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`):
  - [TP2](../glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV (2.77M-token pool);
  - DSpark k = 5, CPU decode experts, NVMe Engram, host-expert plan `plan-1214-agent30-c512.json`;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run (an override of `DSV41_LMCACHE_DIR` only),
    deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock, max SM 3,090 MHz; peak 511–553 W, ≤ 54 °C; median busy SM clock
    2,790 MHz White Whale, 2,835–2,842 MHz vLLM);
  - GPU 0 running Elephant-1 and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session;
  - CPU socket power cap 225 W (225000000 µW in `/sys/class/hwmon/hwmon5/power1_cap` before every run).
- **Run sequence:** [`final.sh`](../../benchmarks/results/agents/session-cmp-20261220/cmp/final.sh) (session cmp-1214's,
  fixtures unchanged), in this order:
  1. prime (six cold 404k);
  2. C6 and C1 404k;
  3. 25.6k edits;
  4. 100k needles;
  5. single prompts (cold set a, exact repeats, cold set b);
  6. short decode;
  7. the 400k essays twice;
  8. the 400k needles;
  9. agent turns;
  10. the app fixture (planning T = 0, T = 1 at seed bases 1000 and 20261210, default set T = 0 / T = 1, planning C3
      T = 1).
- **Metric definitions:**
  - prefill rate = prompt tokens ÷ TTFT;
  - step times = decode span ÷ engine steps (White Whale `/metrics`; vLLM DSpark drafts per sequence).
- vLLM renders the six prime prompts 26 tokens shorter each. That fails the prime client's exact-length check once per
  vLLM run without affecting timing.

### Faults (cmp-20261220)

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 64 / 74 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| White Whale pooled-scratch recoveries | 10,548 / 11,275 lines, all recovered, ~85 % in the two six-client cold prefills (2026-12-15: 274 / 370) |
| `/home` free | lowest 828 GiB |

### How the engine got here (cmp-20261220)

White Whale's C1 and C6 decode rates rose in three stages. Each change was A/B-gated with bit-identical outputs.

| Stage | Where it stood |
|---|---|
| Start: the r68c image, 2026-12-05/06 (the ledger's first C1 404k measurements) | about 220 tok/s (C1), 276–303 tok/s (C6) |
| Rounds r68c–r82 | the 2026-12-08 numbers ([benchmark history](#benchmarksmd-2026-12-08-comparison-r82-three-runs-per-engine)) |
| The sessions of Phases H and I ([FINDINGS.md](../../FINDINGS.md)) | session cmp-1214's numbers, 2026-12-15 ([benchmark history](#benchmarksmd-2026-12-15-comparison-session-cmp-1214-1214-pack-two-runs-per-engine)) |
| Phase L: cold prefill, three rounds (2026-12-17 to 12-19) | the numbers above |
| Phase L round 4 and the prime fix (2026-12-20), released as v1.4.0 | [Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220) |

The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return.
- the five prompt-path flags of Phase L: sync diet, owner-chain fusion, route read-back by SM stores, hot-before-cold
  and the early x push ([round 2](../../benchmarks/reports/prefill-round2-combo-20261219.md),
  [round 3](../../benchmarks/reports/router-early-fp8-push-20261219.md)).

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](../../benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.

## Engine README headline, 2026-12-20 (session cmp-20261220)

Moved here from the [README](../../README.md) on 2026-12-21 (session cmp-20261221): the second headline table and its notes. Kept unchanged apart from the link paths. The decode table above it was the 2026-12-16 matrix ([above](#decode-by-concurrency-and-context-cmp-20261220)).

**Prefill, first tokens and other fixtures** (2026-12-20, `white-whale:3688164`; [details](#results-cmp-20261220)):

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single-prompt prefill rate, 60k / 196k / 505k tokens (vLLM: run V1) | 14.6k / 15.2k / **14.9k** tok/s | **15.4k** / 15.2k / 14.1k tok/s | −5 / 0 / +6 % |
| Cold six-client 404k prime, to the last first token (vLLM: run V1) | 225.8 s | **195.1 s** | +16 % |
| Warm exact-repeat TTFT, 60k / 196k / 505k | **0.091** / **0.078** / **0.108** s | 0.172 / 0.257 / 0.399 s | −47 / −70 / −73 % |
| Agent turns, median TTFT: tool / user | 0.175 / **0.199** s | 0.178 / 0.249 s | −2 / −20 % |
| Planning C3, T = 1, aggregate | 245 tok/s | **302 tok/s** | −19 % |
| GSM8K-200 / HumanEval-164 (greedy, thinking off) | 99.0 / 98.2 % | 98.5 / 97.6 % | |

- **v1.4.0** (`white-whale:522d84e`) prefills cold 196k prompts at 16.0–16.1k tok/s and reaches the six-client prime's
  last first token at 157.0 s, against vLLM V1's 15.2k tok/s and 195.1 s ([Since the comparison: v1.4.0](#since-the-comparison-v140-cmp-20261220)).
- **vLLM still leads** planning decode (C3 −19 %, C1 seed 20261210 −6 %) and the first client of a six-prompt burst
  ([where vLLM leads](#where-vllm-still-wins-cmp-20261220)).
- Earlier tables: [benchmark history](#white-whale-benchmark-history); terms: [glossary](../glossary.md).

## BENCHMARKS.md, 2026-12-15 comparison (session cmp-1214, 1214 pack, two runs per engine)

Moved here from [BENCHMARKS.md](../../BENCHMARKS.md) on 2026-12-20, when session cmp-20261220 ([report](../../benchmarks/reports/final-native-vs-vllm-20261220.md)) replaced it with a re-run of both engines on `white-whale:3688164`. Kept unchanged apart from the heading levels and names (suffix "(cmp-1214)") and link paths; the decode matrix (session decode-matrix, 2026-12-16) stayed in BENCHMARKS.md.

The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint
([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at commit
[`03ce658b`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/03ce658b2ff77575f25a36c8bc518739d034141c):
Diffbot's vLLM recipe plus its own tuning, not stock vLLM), on the same two GPUs, with the same client scripts, prompts
and seeds, on the **1214 pack**.

| | |
|---|---|
| Measured | 2026-12-15 20:46 – 2026-12-16 01:16 PST (session cmp-1214) |
| White Whale image | `white-whale:6e82f9a` (`origin/main` `6e82f9a4` = `v0.2.1` plus unreleased, unused code), with production's own flags |
| vLLM stack | the repository above, `compose/docker-compose.yml` unchanged, image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache`; a fresh LMCache disk directory per run |
| Host | CPU socket power cap 225 W (user-reported; session V on the 1017 pack ran at 180 W) |
| Runs | **two fresh boots per engine** (the user's standing rule), interleaved N1, V1, N2, V2 |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| [Drafters](../glossary.md#drafter) | on for both engines, as served (White Whale: the released [DSpark](../glossary.md#dspark) head, solo width 6; vLLM: DSpark k = 5) |
| Records | [session record](../../benchmarks/reports/final-native-vs-vllm-20261215.md) · [raw data](../../benchmarks/results/agents/session-cmp-1214-20261215/cmp/) · [older numbers](benchmark-history.md) (session V on the 1017 pack and earlier) |
| Decode matrix | C1–C6 at five context sizes, measured 2026-12-16 in session decode-matrix on `white-whale:413f851`: [Decode by concurrency and context](../../BENCHMARKS.md#decode-by-concurrency-and-context) |

**Summary.** White Whale is faster on every decode row, on warm repeats and cached-context restores, and on the last
first token of a six-client prime. vLLM is faster on cold prefill (single prompts, the second cold six-prompt wave,
the essays' cold prime), on planning decode at ~40–55k context, on tool-turn [TTFT](../glossary.md#ttft) and on the
first client of a six-prompt burst.

- Decode: [C1](../glossary.md#c1-c6) 404k +12.5 %, C6 404k +35.8 %; 25.6k edits +58 % / +51 %; short coding decode
  +34 % to +61 %; 400k essays +55 % (second pass) and +109 % (first pass).
- Exact repeats 50–73 % faster; restoring six cached ~401k contexts 0.82 against 1.42 s.
- Six-client 404k [prime](../glossary.md#prime): last first token 180.2 against 186.3 s (−3.2 %).
- Quality equal within two items of 364 (GSM8K-200 99.0 against 98.5 %, HumanEval-164 98.2 against 97.6 %).

vLLM wins on these ([details](#where-vllm-still-wins-cmp-1214)):

- cold single prompts 60k / 196k / 505k: 15.5k / 15.2k / 14.0k against 13.1k / 13.3k / 12.8k tok/s (pre-promotion;
  since 2026-12-19 White Whale measures 14.6k / 15.4k / 14.8k tok/s, i.e. −6 % / +1 % / +6 % against the same vLLM
  numbers, [Since the comparison](#since-the-comparison-cmp-1214));
- planning decode: T = 0 −4.6 %, T = 1 −1.5 % / −10.3 %, C3 aggregate −20.2 %;
- tool-turn TTFT: 0.174 against 0.191 s;
- the first client of the six-prompt burst: 37.7 against 180.0 s (mean 112.5 against 180.1 s): prompt order, not
  prefill speed ([below](#six-client-prime-first-client-against-last-first-token-cmp-1214)).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs on
every hashed fixture and equal to the frozen references. Neither engine faulted: [Xid](../glossary.md#xid) 0 before and after.


### Results (cmp-1214)

Session cmp-1214 (2026-12-15), as in the header table. Rates are aggregate tokens/s.

#### Prefill (cmp-1214)

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, prompt tokens / TTFT, mean of sets a and b) | 13,148 / 13,131 | **13,140** | 15,477 / 15,525 | **15,501** | -15.2 % |
| Cold prefill rate 196k (tok/s) | 13,247 / 13,372 | **13,309** | 15,056 / 15,320 | **15,188** | -12.4 % |
| Cold prefill rate 505k (tok/s) | 12,683 / 12,839 | **12,761** | 13,855 / 14,172 | **14,013** | -8.9 % |
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.57 / 4.58 | **4.57** | 3.88 / 3.87 | **3.88** | +18.0 % |
| Cold TTFT 196k (s) | 14.77 / 14.64 | **14.71** | 13.00 / 12.77 | **12.89** | +14.1 % |
| Cold TTFT 505k (s) | 39.83 / 39.35 | **39.59** | 36.47 / 35.65 | **36.06** | +9.8 % |
| Six-client 404k cold prime: last first token (s) | 180.2 / 180.2 | **180.2** | 188.4 / 184.1 | **186.3** | -3.2 % |
| Prime aggregate prefill rate (tok/s) | 13,449 / 13,452 | **13,451** | 12,865 / 13,164 | **13,015** | +3.3 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 180.4 / 181.1 | **180.7** | 177.7 / 176.7 | **177.2** | +2.0 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.4 / 181.8 | **181.6** | 169.5 / 164.7 | **167.1** | +8.7 % |
| 400k needles: mean s per request | 30.7 / 30.6 | **30.6** | 28.7 / 28.1 | **28.4** | +8.0 % |

- The vLLM rows ran with its Engram tables 64–75 % in the page cache, White Whale's at ~100 %
  ([below](#vllm-prefill-and-the-page-cache-cmp-1214)).
- The White Whale cold TTFT and rate rows are pre-promotion: they predate the four prefill round-2 flags
  ([Since the comparison](#since-the-comparison-cmp-1214)).

#### Since the comparison (cmp-1214)

**2026-12-19, [session prefill-round2-combo](../../benchmarks/reports/prefill-round2-combo-20261219.md):** four prompt-path
flags promoted together (`WW_PROMPT_SYNC_DIET`, `WW_PROMPT_FUSE_CHAIN`, `WW_ROUTE_READ_SM`, `WW_HOT_BEFORE_COLD`;
image `white-whale:d457236`).

Cold single-prompt prefill rate (prompt tokens ÷ TTFT, mean of seed sets a and b; the control is the mean of the
neighbouring arms C1 and C2 of the same session):

| Prompt | Control (same session) | White Whale, four flags | vLLM (cmp-1214, not re-run) | Δ against control | Δ against vLLM |
|---|---:|---:|---:|---:|---:|
| 60k (60,050 / 60,165 tokens) | 13,106 tok/s | **14,557 tok/s** | 15,501 tok/s | +11.1 % | −6.1 % |
| 196k (195,738 / 195,668 tokens) | 13,614 tok/s | **15,087 tok/s** | 15,188 tok/s | +10.8 % | −0.7 % |
| 505k (504,976 tokens, one prompt) | 12,517 tok/s | **14,607 tok/s** | 14,013 tok/s | +16.7 % | +4.2 % |

The same measurements as time to first token:

| Prompt | Control (same session) | White Whale, four flags | vLLM (cmp-1214, not re-run) | Δ against control | Δ against vLLM |
|---|---:|---:|---:|---:|---:|
| 60k | 4.59 s | **4.13 s** | 3.88 s | −10.1 % | +6.4 % |
| 196k | 14.38 s | **12.97 s** | 12.89 s | −9.8 % | +0.6 % |
| 505k | 40.34 s | **34.57 s** | 36.06 s | −14.3 % | −4.1 % |

Per lever, cold prefill rate at 60k / 196k (same session, mean of both seeds): sync diet + fusion 13,942 / 14,536
tok/s; hot-before-cold alone 13,498 / 13,879; route read-back by SM stores alone 13,075 / 13,395 (flat against the
controls); all four 14,557 / 15,087.

- Method: the harness bracket, not a comparison session. One cold boot per arm on the same prompts and seeds as
  cmp-1214, empty prefix tier, production settings; controls before and after; 225 W CPU cap, stock GPU clocks.
- Every prompt's output hash equals cmp-1214's and the controls'; warm C1 404k decode flat (17.16 against 17.11 /
  17.27 ms).
- vLLM's numbers are from 2026-12-15; its Engram page-cache state then is described
  [below](#vllm-prefill-and-the-page-cache-cmp-1214). Not re-measured with the flags: the six-client prime, the second cold
  wave, the essays and the 25.6k edits.

**2026-12-19, [session router-early-fp8-push](../../benchmarks/reports/router-early-fp8-push-20261219.md):**
`WW_X_PUSH_EARLY=2` promoted on top of the four (the x push to the peer copied per fused-expand slice; image
`white-whale:3688164`).

Cold single-prompt prefill rate (prompt tokens ÷ TTFT, mean of the two seeds; 505k one prompt; every arm, the
controls C1 and C2 included, runs the four round-2 flags):

| Prompt | Control C1 / C2 | White Whale, `WW_X_PUSH_EARLY=2` | vLLM (cmp-1214, not re-run) | Δ against C1 / C2 | Δ against vLLM |
|---|---:|---:|---:|---:|---:|
| 60k | 14,557 / 14,605 tok/s | **14,609 tok/s** | 15,501 tok/s | +0.4 / +0.0 % | −5.8 % |
| 196k | 15,132 / 15,084 tok/s | **15,362 tok/s** | 15,188 tok/s | +1.5 / +1.8 % | +1.1 % |
| 505k | — / 14,502 tok/s | **14,810 tok/s** | 14,013 tok/s | +2.1 % (C2) | +5.7 % |

- TTFT: 60k 4.11 s (controls 4.13 / 4.12), 196k 12.74 s (12.93 / 12.97), 505k 34.10 s (C2 34.82); vLLM 3.88 /
  12.89 / 36.06 s.
- Method: the harness bracket on cold boots, as above; vLLM was not re-run. Both 196k samples are below all four
  control samples; the 505k row is one sample per arm.
- Every cold prompt hash equals cmp-1214's and the controls'; planning `61da3309f2d4`; GPU identity test passed.
  Decode was not measured (the lever acts only on prompt chunks).
- The 60k column is flat; why is not explained (no 60k capture).

#### Time to first token (cmp-1214)

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Warm exact-repeat TTFT 60k (s) | 0.064 / 0.101 | **0.082** | 0.163 / 0.163 | **0.163** | -49.6 % |
| Warm exact-repeat TTFT 196k (s) | 0.084 / 0.083 | **0.084** | 0.248 / 0.247 | **0.247** | -66.2 % |
| Warm exact-repeat TTFT 505k (s) | 0.109 / 0.111 | **0.110** | 0.408 / 0.416 | **0.412** | -73.3 % |
| Six-client 404k cold prime: mean TTFT (s) | 180.1 / 180.1 | **180.1** | 113.2 / 111.8 | **112.5** | +60.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 180.1 / 180.0 | **180.0** | 37.5 / 37.9 | **37.7** | +378.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.69 / 0.69 | **0.69** | 1.84 / 1.54 | **1.69** | -59.3 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.40 | **0.40** | -66.9 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.70 | **2.68** | 2.29 / 2.28 | **2.28** | +17.4 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.28 / 0.23 | **0.26** | 0.59 / 0.56 | **0.58** | -55.9 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.82 / 0.83 | **0.82** | 1.47 / 1.37 | **1.42** | -42.2 % |
| Agent turns: tool turns, median TTFT (s) | 0.195 / 0.186 | **0.191** | 0.174 / 0.173 | **0.174** | +10.0 % |
| Agent turns: user turns, median TTFT (s) | 0.225 / 0.224 | **0.224** | 0.232 / 0.240 | **0.236** | -4.8 % |
| Agent turns: all requests, median TTFT (s) | 0.178 / 0.167 | **0.173** | 0.199 / 0.209 | **0.204** | -15.3 % |

- Agent turns: two closed-loop planning halves (greedy, 2 s think time, exact re-send); White Whale's `repeat`
  requests (0.072 s median) are not in the rows.

#### Six-client prime: first client against last first token (cmp-1214)

The six-client 404k cold prime shows White Whale's first client at 180.0 s against vLLM's 37.7 s, but the last first
token at 180.2 against 186.3 s. **This is a scheduling choice, not prefill speed.**

| Engine | Prompt order | First / mean / last first token (s) |
|---|---|---|
| White Whale (production) | round robin (`WW_PROMPT_ORDER=rr`): every step advances all six prompts together | 180.0 / 180.1 / 180.2 |
| vLLM | roughly one prompt at a time | 37.7 / 112.5 / 186.3 |

- Both engines do about the same total work and finish at about the same time (White Whale 6 s sooner).
- White Whale has an arrival-order mode, `WW_PROMPT_ORDER=arrival:short=32768` (runtime-switchable through
  `/admin/flags`, [CONFIGURATION.md](../../CONFIGURATION.md)). Measured on this fixture (1017 pack):

  | Session | Order and eviction | First / mean / last first token (s) | First warm C6 wave after the prime | Agent turns |
  |---|---|---|---|---|
  | [W](../../benchmarks/reports/session-w-20261213.md) | arrival + `WW_PREFIX_EVICT=burst` | 30.9 / 107.0 / 183.0 (round robin 180.0 / 180.7 / 180.9) | −3.9 % | — |
  | [X](../../benchmarks/reports/session-x-20261213.md) | arrival + `chain` | 31.9 / 108.7 / 186.4 | −1.9 % | closed-loop user-turn median +0.6 / +0.7 s |

  Outputs were identical. Not promoted, because of the slower first warm wave and the slower user turns.
- Prefix-tier eviction has changed since (`chain` promoted in session X, queue pins in session AC), so the trade-off
  may differ now; a re-measurement is an open item ([ledger](../../benchmarks/experiment-ledger.md#open-items-2026-12-09)).
- Six agents starting cold at the same instant is rare in use; the common case is one cold prompt while others decode.

#### Decode (cmp-1214)

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.3 / 317.4 | **317.4** | 279.1 / 285.1 | **282.1** | +12.5 % |
| C1 404k step (ms) | 17.26 / 17.26 | **17.26** | 18.10 / 17.82 | **17.96** | -3.9 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.06 / 5.09 | **5.08** | +8.2 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 593.8 / 592.5 | **593.2** | 432.7 / 440.9 | **436.8** | +35.8 % |
| C6 404k step from client spans (ms) | 43.3 / 43.4 | **43.3** | 66.7 / 66.0 | **66.3** | -34.6 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | **4.29** | 4.82 / 4.86 | **4.84** | -11.4 % |
| 25.6k edits C1, measured wave (tok/s) | 453.4 / 451.4 | **452.4** | 302.6 / 270.7 | **286.7** | +57.8 % |
| 25.6k edits C6, measured wave (tok/s) | 889.3 / 859.8 | **874.6** | 585.6 / 574.8 | **580.2** | +50.7 % |
| Short coding decode C1, median of 6 waves (tok/s) | 462.0 / 459.1 | **460.5** | 288.4 / 282.7 | **285.5** | +61.3 % |
| Short coding decode C4 (tok/s) | 832.1 / 823.2 | **827.7** | 566.0 / 570.1 | **568.1** | +45.7 % |
| Short coding decode C6 (tok/s) | 875.3 / 867.6 | **871.5** | 651.8 / 648.3 | **650.1** | +34.1 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 311.0 / 314.6 | **312.8** | 149.8 / 149.2 | **149.5** | +109.2 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 339.9 / 338.5 | **339.2** | 219.9 / 217.0 | **218.4** | +55.3 % |
| Boot to serving (s) | 79 / 89 | **84** | 323 / 319 | **321** | -73.8 % |

- C1 404k: White Whale's step is 3.9 % shorter and it commits 8 % more tokens per step.
- C6 404k: vLLM commits more tokens per step per sequence (4.84 against 4.29); White Whale's step is 35 % shorter.
- The 400k essays' first pass includes vLLM's first-use kernel compilation; the second pass is the fair decode
  comparison.

#### Throughput by content class (cmp-1214)

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](../../benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 313–339 tok/s against 593 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
- The per-class acceptance figures in the table were measured on the 1017 pack (code-tuned drafter head); on 1214 the
  released head lands 5.49 tokens per C1 404k coding step against the code head's 6.10 (session cmp-1214).
- Loosening the [confidence gate](../glossary.md#confidence-gate) does not fix prose
  ([ledger](../../benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). At ~400k ×6 essays, against
  gate 0.4/0.1:
  - gate 0.2/0.1 lost 8 %;
  - gate 0.1/0 lost 33 %.
- The released drafter head is no better on prose (+0.01–0.02 tokens).
- The drafter attends to a 128-position window of target features (study §2).
- The 2026-12-09 live probes and the 2026-12-10 think-style runs are in the [benchmark history](benchmark-history.md#throughput-by-content-class).

#### Planning set: White Whale vs vLLM (same drafter) (cmp-1214)

The app fixture (`tools/app_build.py`, ~40k history) on both engines, C1 unless noted. vLLM gets thinking and `high`
through `chat_template_kwargs`.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Planning C1, T = 0 (tok/s) | 197.8 / 197.4 | **197.6** | 216.9 / 197.2 | **207.1** | -4.6 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.8 / 186.5 | **187.6** | 193.1 / 187.8 | **190.5** | -1.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 183.3 / 182.1 | **182.7** | 210.9 / 196.6 | **203.8** | -10.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 254.7 / 254.4 | **254.6** | 321.4 / 316.7 | **319.0** | -20.2 % |
| Default (code) set C1, T = 0 (tok/s) | 657.0 / 657.0 | **657.0** | 323.7 / 307.7 | **315.7** | +108.1 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 238.6 / 237.3 | **237.9** | 224.4 / 245.7 | **235.0** | +1.2 % |

| Drafts per step | White Whale accepted (proposed) | vLLM accepted of 5, V1 / V2 |
|---|---|---|
| Planning, T = 0 | 2.19 (3.34) | 2.55 / 2.32 |
| Planning, T = 1, seed 1000 | 2.04 (3.20) | 2.10 / 2.02 |
| Planning, T = 1, seed 20261210 | 1.89 (3.00) | 2.44 / 2.18 |
| Planning C3, T = 1 | 1.69–1.70 (2.56–2.59) | 2.15 / 2.14 |
| Default set, T = 0 | 17.26 (20.88) | 4.19 / 4.16 |

- The texts differ between the engines (sampler, rng, thinking enablement), so these rows compare speed, not
  same-text cost.
- **Default set at T = 0 (+108 %):** both engines hit the output limit on every task. On three of White Whale's five
  tasks the greedy text repeats and its lookup drafter accepts 24–42 tokens per step; the row compares two different
  texts, not the engines.
- Thinking tokens per task on planning T = 1 (seed 20261210): White Whale 17.2k, vLLM 10.3k / 9.4k.
- vLLM's per-position acceptance on planning T = 1 (seed 1000): 0.76–0.78 / 0.53–0.55 / 0.35–0.37 / 0.23–0.25 /
  0.15–0.17 for positions 1–5.

#### Run-to-run spread (cmp-1214)

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | every decode and cold-prefill row except 25.6k C6 | ≤ 1.2 % |
| White Whale | 25.6k C6 / tool-turn median / boot | 3.4 % / 4.7 % / 11.9 % |
| White Whale | 60k warm repeat (0.064 against 0.101 s) | 45 % |
| vLLM | prefill and decode, except 25.6k C1 | ≤ 2.9 % |
| vLLM | 25.6k C1 | 11.1 % |
| vLLM | planning and default sets | 1.5–9.5 % |

### vLLM prefill and the page cache (cmp-1214)

Both engines read the two Engram tables (shards 47 and 48, 55.5 GB each) through the page cache. Before each run's
warm-up both shards were read once (`cat` to `/dev/null`), the same for all four runs.

| Run | At serving | After the read | After the prime | After the cold prompts |
|---|---:|---:|---:|---:|
| White Whale N1 / N2 | 99.4 / 89.4 % | 100 / 100 % | 100 / 100 % | 100 / 99.9 % |
| vLLM V1 / V2 | 0.0 / 0.0 % | 1.5 / 3.7 % | 64.9 / 72.8 % | 63.7 / 74.9 % |

- The read did not warm vLLM: with vLLM running (~136 GiB host memory in use) the read pages did not stay. Its own
  prime filled the cache to two thirds or three quarters.
- At a 225 W CPU cap the effect is small: the vLLM stack's own repository measured 38.3–39.0 s at 505k with the page
  cache dropped before boot. Session V's slow vLLM prefill (86 s at 505k, 2.4 % cached) ran at 180 W.
- The vLLM rows here therefore show a warmer-than-cold, not a fully warm, vLLM
  ([report](../../benchmarks/reports/final-native-vs-vllm-20261215.md#vllm-and-the-engram-page-cache)).

### Correctness (cmp-1214)

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness**, N1 = N2 on every hashed fixture: prime 6/6 = reference, C6 404k 18/18 and C1 3/3 =
  `A1_TURN1`, 25k C6 2/2 = `REF25`, single prompts, warm repeats, short decode, essays, the 400k needles, planning and
  default sets at T = 0; the 100k needle (N2) = `NEEDLE_REF`.
- **vLLM:** prime, 100k and 400k needles and essay primes identical across runs; most decode fixtures, two of the cold
  prompts and the T = 0 app sets differed between runs.

### Quality (cmp-1214)

Once per engine, not timed: the vLLM stack's `bench/run_quality.sh` (greedy, thinking off, HumanEval sandboxed) against
each engine's OpenAI endpoint, then the harness needles.

| Check | White Whale | vLLM |
|---|---|---|
| GSM8K first 200 | 99.0 % | 98.5 % |
| HumanEval 164 | 98.2 % | 97.6 % |
| Short-context sweep, tool calls | 11/11, OK | 11/11, OK |
| Image input | not supported (text only) | 4/4 |
| Needles ~100k / ~249k / ~448k (recipe) | all found | all found |
| Needles 400k / 100k (harness, 400 tokens) | 5/5, 4/5 | 5/5, 4/5 |

- The probes differ on two items (vLLM fails GSM8K item 100 and HumanEval/32). Both miss the same 100k needle (depth
  0.05, empty answer) also at a 2,000-token budget.

### Where vLLM still wins (cmp-1214)

1. **Cold prefill** (single prompts +18 / +14 / +10 % at 60k / 196k / 505k; second cold 6 x 404k +2.0 %; the essays'
   cold prime +8.7 %; six cold 25.6k edits sharing a prefix 2.28 against 2.68 s).
   - Since 2026-12-19 the single prompts run at 14.6k / 15.4k / 14.8k tok/s against vLLM's 15.5k / 15.2k / 14.0k
     (−6 % / +1 % / +6 %; TTFT +5.9 % / −1.2 % / −5.4 %) with `WW_X_PUSH_EARLY=2` on top of the four round-2 flags
     ([Since the comparison](#since-the-comparison-cmp-1214)); the other cold rows were not re-measured.
   - New since session V: vLLM's prefill is 2.2–2.6x faster than then, most likely from the CPU cap (180 → 225 W; its
     NVMe Engram gather runs on host threads). Not isolated.
   - White Whale still reaches the last first token of a six-client 404k prime first (180.2 against 186.3 s).
2. **Planning decode at ~40–55k context** (T = 0 −4.6 %, T = 1 −1.5 % / −10.3 %, C3 aggregate −20.2 %;
   [FINDINGS.md §6](../../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - vLLM verifies 5 drafts per step; White Whale's gate cuts its chains near 3.
3. **Tool-turn TTFT** (0.174 against 0.191 s median). User turns are the other way round (0.224 against 0.236 s).
4. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 37.7 s against 180.0 s.
   - A prompt-order choice, not prefill speed ([above](#six-client-prime-first-client-against-last-first-token-cmp-1214)):
     White Whale's round robin finishes all six together, 6 s sooner to the last first token.
   - Arrival order was measured in sessions W and X and not promoted; a re-measurement on the current eviction is open.
5. **C6 404k tokens per step** (4.84 against 4.29 per sequence); White Whale's shorter step still decodes 36 % faster.

### Method (cmp-1214)

- **White Whale:** `white-whale:6e82f9a` (`sha256:86df6216261e`, revision `6e82f9a4`), booted by the harness with the
  182 `WW_*` values of the running production container as boot arguments. On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](../glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, plus 16 engine defaults the harness compose passes
  explicitly.
- **vLLM:** the stack's `compose/docker-compose.yml` at `03ce658b` (sha256 `774ae611f18d34e7`), image
  `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`):
  - [TP2](../glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV (2.77M-token pool);
  - DSpark k = 5, CPU decode experts, NVMe Engram, host-expert plan `plan-1214-agent30-c512.json`;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run (an override of `DSV41_LMCACHE_DIR` only),
    deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock; peak 475–555 W, 53–55 °C);
  - GPU 0 running Winnow and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session;
  - CPU socket power cap 225 W (user-reported).
- **Run sequence:** [`final.sh`](../../benchmarks/results/agents/session-cmp-1214-20261215/cmp/final.sh) (session V's
  fixtures, unchanged), in this order:
  1. prime (six cold 404k);
  2. C6 and C1 404k;
  3. 25.6k edits;
  4. 100k needles;
  5. single prompts (cold set a, exact repeats, cold set b);
  6. short decode;
  7. the 400k essays twice;
  8. the 400k needles;
  9. agent turns;
  10. the app fixture (planning T = 0, T = 1 at seed bases 1000 and 20261210, default set T = 0 / T = 1, planning C3
      T = 1).
- **Metric definitions:**
  - prefill rate = prompt tokens ÷ TTFT;
  - step times = decode span ÷ engine steps (White Whale `/metrics`; vLLM DSpark drafts per sequence).
- vLLM renders the six prime prompts 26 tokens shorter each. That fails the prime client's exact-length check once per
  vLLM run without affecting timing.

### Faults (cmp-1214)

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 109 / 121 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| `/home` free | lowest 980 GiB |

## Engine README headline, 2026-12-15 (session cmp-1214)

Moved here from the [README](../../README.md) on 2026-12-20 (session cmp-20261220): the second headline table and its notes. Kept unchanged apart from the link paths.

**Prefill, first tokens and the other fixtures** (session cmp-1214; the CPU cap was user-reported then):

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single-prompt prefill rate, 60k / 196k / 505k tokens\* | 13.1k / 13.3k / 12.8k tok/s | 15.5k / 15.2k / 14.0k tok/s | −15 / −12 / −9 % |
| Same, since the 2026-12-19 prompt-path flags ([since the comparison](#since-the-comparison-cmp-1214); vLLM not re-run) | 14.6k / 15.4k / 14.8k tok/s | 15.5k / 15.2k / 14.0k tok/s | −6 / +1 / +6 % |
| Six-client 404k cold prime, aggregate prefill rate | 13.5k tok/s | 13.0k tok/s | +3 % |
| Cold single-prompt TTFT, 60k / 196k / 505k tokens\* | 4.57 / 14.71 / 39.59 s | 3.88 / 12.89 / 36.06 s | +18 / +14 / +10 % |
| Cold six-client 404k prime, to the last first token† | 180.2 s | 186.3 s | −3 % |
| Cold six-client 404k prime, first client's first token† | 180.0 s | 37.7 s | +378 % |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.082 / 0.084 / 0.110 s | 0.163 / 0.247 / 0.412 s | −50 / −66 / −73 % |
| Six cached ~401k contexts restored (essays, second pass) | 0.82 s | 1.42 s | −42 % |
| 400k essays, six clients, second pass | 339 tok/s | 218 tok/s | +55 % |
| Planning C1, T = 0 / T = 1 (seed bases 1000, 20261210) | 198 / 188 / 183 tok/s | 207 / 191 / 204 tok/s | −4.6 / −1.5 / −10.3 % |
| Planning C3, T = 1, aggregate | 255 tok/s | 319 tok/s | −20 % |
| Agent turns, median TTFT: tool / user | 0.191 / 0.224 s | 0.174 / 0.236 s | +10 / −5 % |
| GSM8K-200 / HumanEval-164 (greedy, thinking off) | 99.0 / 98.2 % | 98.5 / 97.6 % | |

\* vLLM's cold prefill is 2.2–2.6x faster than in the 1017-pack comparison of 2026-12-14 (session V, 180 W CPU cap).
Its Engram tables were 64–75 % in the page cache here, White Whale's ~100 %
([BENCHMARKS.md](#vllm-prefill-and-the-page-cache-cmp-1214)).

- † **Six-client prime: a scheduling choice, not prefill speed.** White Whale advances all six prompts together, so all
  first tokens arrive at ~180 s; vLLM serves them roughly one at a time (38 / 112 / 186 s first / mean / last). Total
  work and finish time are about equal; White Whale's arrival order (not the default) gave the first client 31 s
  ([details](#six-client-prime-first-client-against-last-first-token-cmp-1214)).

Notes on the comparison:

- Both engines decode with their speculative [drafters](../glossary.md#drafter) on, as served:
  - White Whale with its production settings: the pack's DSpark drafter (released head, solo width 6), confidence
    gate, lookup drafting;
  - vLLM with the recipe's DSpark k=5.
- Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](#throughput-by-content-class-cmp-1214)). No row here is a drafter-off number.
- Both engines retrieved 5/5 needles at ~401k tokens in every run.
- White Whale's outputs were identical across runs and to the frozen references.

Where vLLM leads ([details](#where-vllm-still-wins-cmp-1214)):

| Case | White Whale | vLLM | Note |
|---|---:|---:|---|
| Cold single-prompt prefill at 60k | 14.6k tok/s | 15.5k tok/s | Since 2026-12-19; +1 % at 196k and +6 % at 505k ([since the comparison](#since-the-comparison-cmp-1214)); White Whale still reaches the last first token of a six-client prime first |
| Planning decode at ~40–55k context | Planning rows above | | |
| Tool-turn TTFT | Agent-turn row above | | |
| First client of a six-prompt burst | 180.0 s | 37.7 s | Prompt order, not prefill speed (†); White Whale's last first token comes 6 s sooner |

Earlier benchmark tables and reports are collected in [docs/notes/benchmark-history.md](benchmark-history.md).

## BENCHMARKS.md, 2026-12-14 comparison (session V, 1017 pack, two runs per engine)

Moved here from [BENCHMARKS.md](../../BENCHMARKS.md) on 2026-12-16, when session cmp-1214 ([report](../../benchmarks/reports/final-native-vs-vllm-20261215.md)) replaced it with the 1214 pack comparison. Kept unchanged apart from the heading levels and link paths. The vLLM side ran at a 180 W CPU socket cap (session cmp-1214: 225 W).


The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint ([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000): Diffbot's recipe plus its own tuning, not stock vLLM; session V used its [`1017-pack`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/1017-pack) state), on the same two GPUs,
with the same client scripts, prompts and seeds.

| | |
|---|---|
| Measured | 2026-12-14, 03:01–09:03 PST (session V) |
| White Whale image | `white-whale:4c1fe9e` (production), with production's own flags |
| Runs | **two fresh boots per engine, by the user's decision on 2026-12-14 (not three)**, interleaved N1, V1, N2, V2 |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| [Drafters](../glossary.md#drafter) | on for both engines, as served (White Whale production settings; vLLM [DSpark](../glossary.md#dspark) k = 5) |
| Caveat | vLLM's prefill rows ran with its Engram tables mostly out of the page cache ([below](#vllm-prefill-depends-on-the-page-cache)) |
| Records | [session record](../../benchmarks/reports/final-native-vs-vllm-20261214.md) · [raw data](../../benchmarks/results/agents/final-vllm-20261214) · [older numbers](benchmark-history.md) |

**Summary.** White Whale is faster on every prefill, [TTFT](../glossary.md#ttft) and decode row of the standard suite. vLLM is faster on
planning decode at ~40–55k context, on tool-turn TTFT and on the first client of a six-prompt burst.

- Cold single prompts 2.1–2.2x and the six-client 404k [prime](../glossary.md#prime) 2.2x, against a vLLM whose Engram tables were mostly out
  of the page cache;
- exact repeats 2.5–3.6x; restoring six cached ~401k contexts 0.85 against 1.55 s;
- decode at 404k: [C1](../glossary.md#c1-c6) +18 %, C6 +49 %; 25.6k edits +62 % / +92 %; short coding decode +60 % to +77 %;
- six cold 25.6k edits sharing a prefix: 2.64 against 3.07 s;
- 400k essays: +73 % (vLLM's second pass) and +123 % (its first pass).

vLLM still wins on these ([details](#where-vllm-still-wins)):

- planning decode: T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
- tool-turn TTFT: 0.189 against 0.238 s;
- the first client of the six-prompt burst: 70 against 184 s (mean 241 against 184 s, last 413 against 184 s);
- the C1 404k step: 17.89 against 18.31 ms.

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs on
every hashed fixture and equal to the frozen references. Neither engine faulted: [Xid](../glossary.md#xid) 0 before and after.

### Results

Rates are aggregate tokens/s.

#### Prefill

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Cold TTFT 60k (s, mean of seed sets a and b) | 4.78 / 4.72 | **4.75** | 9.56 / 10.66 | **10.11** | -53.0 % |
| Cold TTFT 196k (s) | 15.04 / 14.86 | **14.95** | 30.80 / 34.91 | **32.86** | -54.5 % |
| Cold TTFT 505k (s) | 39.30 / 39.63 | **39.47** | 80.54 / 91.71 | **86.13** | -54.2 % |
| Six-client 404k cold prime: last first token (s) | 182.3 / 185.5 | **183.9** | 391.3 / 435.0 | **413.1** | -55.5 % |
| Prime aggregate prefill rate (tok/s) | 13,294 / 13,066 | **13,180** | 6,195 / 5,572 | **5,884** | +124.0 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 182.8 / 182.0 | **182.4** | 398.0 / 442.1 | **420.0** | -56.6 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 181.3 / 181.4 | **181.3** | 380.6 / 448.2 | **414.4** | -56.2 % |
| 400k needles: mean s per request | 31.2 / 31.2 | **31.2** | 65.3 / 51.7 | **58.5** | -46.6 % |

#### Time to first token

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Warm exact-repeat TTFT 60k (s) | 0.090 / 0.063 | **0.077** | 0.190 / 0.195 | **0.192** | -60.1 % |
| Warm exact-repeat TTFT 196k (s) | 0.097 / 0.085 | **0.091** | 0.283 / 0.279 | **0.281** | -67.6 % |
| Warm exact-repeat TTFT 505k (s) | 0.127 / 0.111 | **0.119** | 0.444 / 0.414 | **0.429** | -72.2 % |
| Six-client 404k cold prime: mean TTFT (s) | 182.2 / 185.4 | **183.8** | 227.6 / 254.5 | **241.0** | -23.7 % |
| Six-client 404k cold prime: first client's TTFT (s) | 182.2 / 185.4 | **183.8** | 65.4 / 73.8 | **69.6** | +164.1 % |
| C6 404k first token after the prime, slowest client (s) | 0.72 / 0.73 | **0.72** | 2.13 / 2.03 | **2.08** | -65.2 % |
| C1 404k first token (s) | 0.14 / 0.14 | **0.14** | 0.42 / 0.44 | **0.43** | -68.5 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.67 / 2.62 | **2.64** | 3.02 / 3.12 | **3.07** | -13.8 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.31 / 0.30 | **0.30** | 0.64 / 0.64 | **0.64** | -52.8 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.85 / 0.86 | **0.85** | 1.54 / 1.55 | **1.55** | -44.9 % |
| Agent turns: tool turns, median TTFT (s) | 0.230 / 0.245 | **0.238** | 0.187 / 0.191 | **0.189** | +25.7 % |
| Agent turns: user turns, median TTFT (s) | 0.214 / 0.216 | **0.215** | 0.257 / 0.249 | **0.253** | -14.9 % |
| Agent turns: all requests, median TTFT (s) | 0.198 / 0.203 | **0.200** | 0.199 / 0.213 | **0.206** | -2.7 % |

- Agent turns: two closed-loop planning halves (greedy, 2 s think time, exact re-send); White Whale's `repeat`
  requests (0.067 s median) are not in the rows.

#### Decode

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 332.9 / 332.0 | **332.4** | 278.2 / 286.3 | **282.3** | +17.8 % |
| C1 404k step (ms) | 18.29 / 18.34 | **18.31** | 18.19 / 17.58 | **17.89** | +2.4 % |
| C1 404k tokens per step | 6.10 / 6.10 | **6.10** | 5.08 / 5.05 | **5.07** | +20.4 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 591.1 / 591.4 | **591.2** | 397.2 / 395.5 | **396.4** | +49.2 % |
| C6 404k step from client spans (ms) | 49.3 / 49.3 | **49.3** | 71.6 / 72.7 | **72.2** | -31.7 % |
| C6 404k tokens per step per sequence | 4.86 / 4.86 | **4.86** | 4.74 / 4.79 | **4.76** | +2.1 % |
| 25.6k edits C1, measured wave (tok/s) | 482.6 / 482.1 | **482.4** | 251.9 / 251.1 | **251.5** | +91.8 % |
| 25.6k edits C6, measured wave (tok/s) | 734.0 / 737.2 | **735.6** | 463.5 / 444.8 | **454.2** | +62.0 % |
| Short coding decode C1, median of 6 waves (tok/s) | 437.8 / 445.4 | **441.6** | 247.5 / 250.9 | **249.2** | +77.2 % |
| Short coding decode C4 (tok/s) | 768.0 / 774.1 | **771.1** | 451.8 / 455.8 | **453.8** | +69.9 % |
| Short coding decode C6 (tok/s) | 775.1 / 793.3 | **784.2** | 499.5 / 483.3 | **491.4** | +59.6 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 299.1 / 288.5 | **293.8** | 134.8 / 129.2 | **132.0** | +122.6 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 330.2 / 330.3 | **330.2** | 187.7 / 195.4 | **191.6** | +72.4 % |
| Boot to serving (s) | 79 / 94 | **86** | 308 / 315 | **312** | -72.2 % |

- C1 step: vLLM's is 2 % shorter; White Whale still decodes 18 % faster because it commits 6.10 tokens per step against
  5.07.
- The 400k essays' first pass includes vLLM's first-use kernel compilation; the second pass is the fair decode
  comparison.

#### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](../../benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 294–330 tok/s against 591 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
- Loosening the [confidence gate](../glossary.md#confidence-gate) does not fix prose
  ([ledger](../../benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). At ~400k ×6 essays, against
  gate 0.4/0.1:
  - gate 0.2/0.1 lost 8 %;
  - gate 0.1/0 lost 33 %.
- The released drafter head is no better on prose (+0.01–0.02 tokens).
- The drafter attends to a 128-position window of target features (study §2).
- The 2026-12-09 live probes and the 2026-12-10 think-style runs are in the [benchmark history](#throughput-by-content-class-1).

#### Planning set: White Whale vs vLLM (same drafter)

The app fixture (`tools/app_build.py`, ~40k history) on both engines, C1 unless noted. vLLM gets thinking and `high`
through `chat_template_kwargs`.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Planning C1, T = 0 (tok/s) | 192.5 / 192.3 | **192.4** | 195.2 / 206.8 | **201.0** | -4.3 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 179.6 / 179.5 | **179.5** | 191.4 / 188.8 | **190.1** | -5.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 175.2 / 175.4 | **175.3** | 187.5 / 196.2 | **191.8** | -8.6 % |
| Planning C3, T = 1, aggregate (tok/s) | 268.3 / 267.5 | **267.9** | 310.2 / 314.4 | **312.3** | -14.2 % |
| Default (code) set C1, T = 0 (tok/s) | 231.8 / 232.5 | **232.2** | 228.3 / 237.2 | **232.7** | -0.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 246.8 / 247.7 | **247.2** | 218.0 / 212.1 | **215.1** | +14.9 % |

| Drafts per step | White Whale accepted (proposed) | vLLM accepted of 5 |
|---|---|---|
| Planning, T = 0 | 2.09 (3.16) | 2.33 / 2.41 |
| Planning, T = 1 | 1.76–1.80 (2.89–2.95) | 2.04–2.25 |
| Planning C3, T = 1 | 1.66–1.70 (2.54–2.59) | 2.19 |
| Default set, T = 0 | 3.13 (4.48) | 3.00 / 3.03 |

- The texts differ between the engines (sampler, rng, thinking enablement), so these rows compare speed, not
  same-text cost.
- On the default set at T = 1 the row reflects the drawn texts more than the engines. Thinking tokens per task:

  | Engine | Thinking tokens per task |
  |---|---|
  | White Whale | 6.6k |
  | vLLM | 18.4k / 10.2k |

- The drafters are equal per proposed position; the gap is chain length at equal step time
  ([FINDINGS.md §6](../../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)). vLLM's per-position acceptance on planning
  T = 1:

  | Draft position | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | Acceptance | 0.77–0.79 | 0.54–0.57 | 0.35–0.40 | 0.23–0.28 | 0.15–0.20 |

#### Run-to-run spread

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | prime, C1, C6, 25.6k, short decode, essays pass 2, planning and user turns | ≤ 2.3 % |
| White Whale | tool-turn median | 6 % |
| White Whale | essays pass 1 decode | 3.6 % |
| White Whale | warm repeats (N1 0.090 / 0.097 / 0.127 s against N2 0.063 / 0.085 / 0.111 s) | 13–35 % |
| vLLM | decode (C1 2.9 %, C6 0.4 %, 25.6k C6 4.1 %) | within 1–4 % |
| vLLM | prefill (V2 slower than V1 on every cold row) | 11–13 % |
| vLLM | planning T = 0 | 5.8 % |
| vLLM | planning T = 1 seed 20261210 | 4.5 % |

### vLLM prefill depends on the page cache

vLLM reads its two Engram tables (shards 47 and 48, 55.5 GB each) from NVMe through the page cache; the session did not
control how much of them was cached.

| State | Engram tables in page cache | vLLM cold 60k / 196k / 505k (s) |
|---|---:|---|
| V2, just after its cold prompts | 2.4 % (IO stall 26.5 %) | 10.66 / 34.91 / 91.71 |
| V1 | not measured | 9.56 / 30.80 / 80.54 |
| V3 (incomplete, outside the tables), after its prime | 33–34 % | 5.90 / 19.32 / 52.57 (set a) |
| 2026-12-08 comparison, slow mode | not measured | 6.07 / 19.60 / 53.47 (median) |
| 2026-12-13 paused attempt, "fast mode" | not measured | 3.98 / 13.17 / 36.73 |

- V3 started at 98 % (White Whale's preceding run had filled the cache); the cache fell to a third during its prime.
- So the cold-prompt, prime, essay-prime and needle rows above compare White Whale with a cold-cache vLLM. Decode,
  warm repeats and the app fixture match earlier vLLM runs.
- What evicts the tables during a vLLM run was not isolated; a comparison at a stated warm cache is open
  ([report](../../benchmarks/reports/final-native-vs-vllm-20261214.md#vllm-prefill-and-the-page-cache)).

### Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness**, N1 = N2 on every hashed fixture: prime 6/6 = reference, C6 404k 18/18 = `A1_TURN1`,
  C1 3/3, 25k C6 2/2 = the e0–e2 reference, the 100k needle in the r68c class, single prompts, warm repeats, short
  decode, essays, the 400k needles, planning and default sets at T = 0. A third run (N3, outside the comparison)
  matched as well.
- **vLLM:** prime, 400k needles and essay primes identical across runs; every decode fixture, most single prompts and
  the T = 0 app sets differed between runs (as on 2026-12-08).
- **100k needle at 400 tokens:** White Whale spends the budget reasoning at depth 0.3 (1/2; it answers at 2,000
  tokens, r78). vLLM's answers differed between runs.

### Where vLLM still wins

1. **Planning decode at ~40–55k context** (T = 0 −4.3 %, T = 1 −5.5 % / −8.6 %, C3 aggregate −14.2 %;
   [FINDINGS.md §6](../../FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - The drafters accept the same per proposed position.
   - vLLM verifies 5 drafts per step at White Whale's step time.
   - White Whale's gate cuts chains near 3 because extra rows cost it ~0.9 ms each.
2. **Tool-turn TTFT** (0.189 against 0.238 s median).
   - White Whale restores at the previous request's step end and prefills the tail; vLLM restores to the 64-token block.
   - User turns are the other way round (0.215 against 0.253 s) since own-output reuse.
3. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 70 s against 184 s.
   - White Whale's round robin finishes all six together, 229 s sooner to the last first token in this comparison.
   - Arrival order was measured in sessions W and X (first client ~31 s, identical outputs) and not promoted
     ([session X](../../benchmarks/reports/session-x-20261213.md)).
4. **C1 404k step** (17.89 against 18.31 ms); White Whale commits 6.10 tokens per step against 5.07.
5. **Default set C1 at T = 0:** level (232.2 against 232.7 tok/s).

### Method

- **White Whale:** `white-whale:4c1fe9e` (`sha256:8ae23507…`, revision `4c1fe9e6`), booted by the harness with the 182
  `WW_*` values of the running production container as boot arguments. On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](../glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, plus 16 engine defaults the harness compose passes
  explicitly.
- **vLLM:** the recipe compose `~/llm/models/dsv41-flash-exl3.yml` (sha256 `047bd9b4fa55b758…`) and image
  `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b…`). The same configuration as the 2026-12-08 and
  2026-12-13 runs:
  - [TP2](../glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV;
  - DSpark k = 5, CPU decode experts, NVMe Engram;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run, deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock; peak 479–525 W, 48–53 °C);
  - GPU 0 running Winnow and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session.
- **Run sequence:** [`final.sh`](../../benchmarks/results/agents/final-vllm-20261214/final.sh), in this order. The fixtures
  are the 2026-12-08 ones plus the app phases.
  1. prime (six cold 404k);
  2. C6 and C1 404k;
  3. 25.6k edits;
  4. 100k needles;
  5. single prompts (cold set a, exact repeats, cold set b);
  6. short decode;
  7. the 400k essays twice;
  8. the 400k needles;
  9. agent turns;
  10. the app fixture (planning T = 0, T = 1 at seed bases 1000 and 20261210, default set T = 0 / T = 1, planning C3
      T = 1).
- **Metric definitions:**
  - prefill rate = prompt tokens ÷ TTFT;
  - step times = decode span ÷ engine steps (White Whale `/metrics`; vLLM DSpark drafts per sequence).
- vLLM renders the six prime prompts 26 tokens shorter each. That fails the prime client's exact-length check once per
  vLLM run without affecting timing.

### Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots; the host rebooted before the session) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 245 / 263 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| `/home` free | lowest 111 GiB |

## Engine README headline, 2026-12-14 (session V, 1017 pack)

Moved here from the [README](../../README.md) on 2026-12-16 (session cmp-1214). Kept unchanged apart from the heading levels and link paths.


The table compares production White Whale (`white-whale:4c1fe9e`) with vLLM as served by the author's own stack for
the same checkpoint, [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000)
(session V, 2026-12-14; its [`1017-pack`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/1017-pack) state).
That stack is Diffbot's vLLM recipe plus its own tuning (Engram tables read from NVMe, LMCache RAM and disk tiers,
CPU host experts for decode), not stock vLLM. Per-run values, the method and the caveats are in [BENCHMARKS.md](../../BENCHMARKS.md).
Both ran the 1017 pack; the engine now serves the 1214 pack, not yet measured ([1214 pack note](pack-1214-2026-12-14.md)).

- Both engines ran on the same two GPUs with the same scripts and prompts, a fresh boot per run.
- Each engine ran **two runs (the user's decision, not three)**; values are the mean of the two runs.
- Terms such as TTFT, C1 / C6 and prime are defined in the [glossary](../glossary.md).

| Measure | White Whale | vLLM | Δ |
|---|---:|---:|---:|
| Cold single-prompt TTFT, 60k / 196k / 505k tokens\* | 4.75 / 14.95 / 39.47 s | 10.11 / 32.86 / 86.13 s | −53 / −55 / −54 % |
| Cold six-client 404k prime, to the last first token\* | 183.9 s | 413.1 s | −55 % |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.077 / 0.091 / 0.119 s | 0.192 / 0.281 / 0.429 s | −60 / −68 / −72 % |
| Decode C1 / C6, 404k coding sessions | 332 / 591 tok/s | 282 / 396 tok/s | +18 / +49 % |
| 25.6k coding edits, C1 / C6 | 482 / 736 tok/s | 252 / 454 tok/s | +92 / +62 % |
| Six cached ~401k contexts restored (essays, second pass) | 0.85 s | 1.55 s | −45 % |
| 400k essays, six clients, second pass | 330 tok/s | 192 tok/s | +72 % |
| Planning C1, T = 0 / T = 1 (seed bases 1000, 20261210) | 192 / 180 / 175 tok/s | 201 / 190 / 192 tok/s | −4.3 / −5.5 / −8.6 % |
| Planning C3, T = 1, aggregate | 268 tok/s | 312 tok/s | −14 % |
| Agent turns, median TTFT: tool / user | 0.238 / 0.215 s | 0.189 / 0.253 s | +26 / −15 % |

\* vLLM's prefill ran with its [Engram tables](../glossary.md#engram) mostly out of the page cache (2.4 % cached in V2).
This session did not control that. With a third of the tables cached, vLLM's cold 505k prompt took 52.6 s
([BENCHMARKS.md](#vllm-prefill-depends-on-the-page-cache)).

Notes on the comparison:

- Both engines decode with their speculative [drafters](../glossary.md#drafter) on, as served:
  - White Whale with its production settings: DSpark drafter, code-tuned head, confidence gate, lookup drafting;
  - vLLM with the recipe's DSpark k=5.
- Tokens per step, and so tok/s, depend on what the model writes ([throughput by content class](#throughput-by-content-class)). No row here is a drafter-off number.
- Both engines retrieved 5/5 needles at ~401k tokens in every run.
- White Whale's outputs were identical across runs and to the frozen references.

Where vLLM still leads ([details](#where-vllm-still-wins)):

| Case | White Whale | vLLM | Note |
|---|---:|---:|---|
| Planning decode at ~40–55k context | Planning rows above | | |
| Tool-turn TTFT | Agent-turn row above | | |
| First client of a six-prompt burst | 184 s | 70 s | White Whale reaches the last first token 229 s sooner |
| C1 step (slightly shorter in vLLM) | 18.31 ms | 17.89 ms | White Whale commits 6.10 tokens per step, vLLM 5.07 |

## BENCHMARKS.md, 2026-12-08 comparison (r82, three runs per engine)

Moved here from [BENCHMARKS.md](../../BENCHMARKS.md) on 2026-12-14, when session V ([report](../../benchmarks/reports/final-native-vs-vllm-20261214.md)) replaced it. Kept unchanged apart from the heading levels and link paths; the "since" notes describe the state on 2026-12-13.

The current comparison of White Whale against the local vLLM recipe for the same checkpoint, on the same two GPUs,
with the same client scripts, prompts and seeds.

| | |
|---|---|
| Measured | 2026-12-08, 20:48–23:38 PST |
| White Whale image | `ds4-flash-rs:tp2-r82-20261208` (production at the time) |
| Boots | three fresh boots per engine, interleaved N1, V1, N2, V2, N3, V3 |
| Statistic | median of the three runs [min–max], unless a row says otherwise |
| Pooled rows | cold single prompts: 6 samples (2 seed sets × 3 runs); 400k-essay decode: 6 waves (2 per run); 400k needle: 15 requests (5 per run); [min–max] over the pool |
| Drafters | on for both engines, as served (White Whale production settings; vLLM DSpark k=5) |
| Production since | later images change only the rows their entries name: [CHANGELOG.md](../../CHANGELOG.md). Outputs at temperature 0 are bit-identical across them ([validation](../../benchmarks/reports/ww-env-validation-20261209.md)), except multi-turn prompts since `white-whale:a4421c3` (turn steps: a new cold schedule, [session L](../../benchmarks/reports/session-l-20261211.md)) |
| Records | [session record](../../benchmarks/reports/final-native-vs-vllm-20261209.md) · [raw data](../../benchmarks/results/agents/final-vllm-20261209/) · [older numbers](../../docs/notes/benchmark-history.md) |

Rows that changed since:
- the six-edit cold wave (12.4 → 3.4 s with `WW_PREFIX_SHARE=1`, [session G](../../benchmarks/reports/session-g-20261211.md); 3.5 → 2.6 s with `WW_PREFIX_SHARE_EXTENT=step`, [session W](../../benchmarks/reports/session-w-20261213.md));
- the C6 decode rows' first warm wave after a cold prime (+6.2 %, 511 → 543 tok/s, means of two and three boots, all six snapshots restored from RAM since `WW_PREFIX_EVICT=chain`, [session X](../../benchmarks/reports/session-x-20261213.md); not measured back to back with vLLM);
- the essays' second pass, six cached ~401k contexts restored (2.5–2.9 → 0.82 s with `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast`, [session Y](../../benchmarks/reports/session-y-20261213.md); not measured back to back with vLLM);
- the planning-set section below (measured 2026-12-10);
- its agent-turn TTFT ([session L](../../benchmarks/reports/session-l-20261211.md), 2026-12-11).

**Summary.** White Whale is faster on every wall-clock measure of this suite (cold or long-running agent workloads; the 2026-12-10 app-fixture reference at ~40–55k context is the exception, see the last vLLM-wins bullet):

- single cold prompts: 1.29–1.32x;
- the six-client 404k prime, to the last first token: 1.49x;
- exact-repeat TTFT: 3.5–4.2x;
- decode at 404k: C1 1.19x, C6 1.34x;
- 25k coding edits: 1.6–1.9x;
- short coding decode: 1.6–1.7x;
- 400k essays: 1.7x (vLLM's second pass) and 2.3x (its first pass).

vLLM still wins on these:

- mean and first-client TTFT of a six-prompt burst, because it serves prompts one at a time;
- restoring six cached 400k prompts;
- the first wave of six concurrent prompts that share a 25k prefix in this comparison (2.67 s against 12.36 s; since 2026-12-13 White Whale takes 2.63 s, below vLLM's 2.66–3.17 s, measured on another day: §2 below);
- its own best per-prompt prefill samples;
- a slightly shorter C1 step and more tokens per C6 step;
- the slowest client's first token in the first decode wave of the 400k essays (4.0–4.5 s against 5.4–6.0 s);
- the 100k needle at a 400-token budget (2/2 in two of three runs against 1/2).
- app-fixture decode at ~40–55k context, planning text above all (T = 1 +12–17 %, C3 aggregate +27 %;
  [planning set vs vLLM](#planning-set-white-whale-vs-vllm-same-drafter), measured 2026-12-10).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's gated outputs were bit-identical across
runs and matched the A1/e0–e2/r68c reference classes. Neither engine faulted: Xid count 519 before and after, six boots.

### Results

Rates are aggregate tokens/s. "Native" means White Whale.

#### Prefill

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| Cold TTFT, 60k prompt (s; 2 seeds × 3 runs) | **4.61** [4.55–4.91] | 6.07 [4.40–8.42] | 1.32x | White Whale |
| Cold prefill rate, 60k (tok/s) | **13,034** [12,259–13,187] | 9,890 [7,132–13,678] | 1.32x | White Whale |
| Cold TTFT, 196k prompt (s) | **15.15** [14.60–15.68] | 19.60 [14.08–20.01] | 1.29x | White Whale |
| Cold prefill rate, 196k (tok/s) | **12,921** [12,480–13,407] | 9,987 [9,782–13,898] | 1.29x | White Whale |
| Cold TTFT, 505k prompt (s) | **41.45** [39.29–42.54] | 53.47 [37.72–54.45] | 1.29x | White Whale |
| Cold prefill rate, 505k (tok/s) | **12,192** [11,878–12,851] | 9,447 [9,274–13,396] | 1.29x | White Whale |
| Six-client 404k cold prime: last first token (s) | **181.2** [181.0–183.6] | 269.1 [266.5–404.6] | 1.49x | White Whale |
| Prime aggregate prefill rate (tok/s, 6 × 404k) | **13,378** [13,204–13,392] | 9,007 [5,990–9,096] | 1.49x | White Whale |
| Second cold 6 × 404k prefill on the same boot (C6 warm-up wave, last first token, s) | **181.0** [180.3–189.5] | 270.6 [267.1–414.5] | 1.50x | White Whale |
| 400k essays, cold prime of six ~401k contexts (s) | **180.6** [180.2–180.7] | 252.7 [170.6–255.0] | 1.40x | White Whale |
| 400k needle request (~401k cold prompt + answer, s per request) | **31.5** [30.6–34.1] | 43.3 [29.2–44.1] | 1.37x | White Whale |

#### Time to first token

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| Warm exact-repeat TTFT, 60k (s) | **0.052** [0.052–0.052] | 0.186 [0.185–0.189] | 3.6x | White Whale |
| Warm exact-repeat TTFT, 196k (s) | **0.079** [0.077–0.081] | 0.275 [0.263–0.298] | 3.5x | White Whale |
| Warm exact-repeat TTFT, 505k (s) | **0.103** [0.102–0.104] | 0.431 [0.400–0.521] | 4.2x | White Whale |
| Prime burst (6 × 404k): mean per-client TTFT (s) | 181.0 [180.9–183.4] | **159.1** [157.2–235.3] | 0.88x | vLLM |
| Prime burst: first client's TTFT (s) | 180.3 [180.2–182.8] | **49.1** [48.7–67.5] | 0.27x | vLLM |
| First decode wave after the prime: C6 404k first token, slowest client (s) | **1.20** [1.18–1.62] | 1.85 [1.84–2.13] | 1.5x | White Whale |
| C1 404k first token (s) | **0.13** [0.13–0.14] | 0.43 [0.42–0.43] | 3.2x | White Whale |
| Short coding edit C1 first token (s) | **0.06** [0.06–0.07] | 0.21 [0.21–0.22] | 3.2x | White Whale |
| Six concurrent cold 25.6k edits sharing a prefix: slowest first token (s) | 12.36 [12.35–12.39] | **2.67** [2.66–3.17] | 0.22x | vLLM |
| 400k essays second pass: restore six cached ~401k contexts (s) | 2.6 [2.5–3.0] | **1.5** [1.4–1.5] | 0.56x | vLLM |

#### Decode

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| C1, one 404k coding session (tok/s, mean of waves 1–2) | **331.2** [330.8–331.8] | 278.5 [263.4–280.5] | 1.19x | White Whale |
| C1 404k step (ms) | 18.68 [18.64–18.70] | **18.32** [18.15–19.16] | 0.98x | vLLM |
| C1 404k tokens per step | **6.19** [6.19–6.19] | 5.11 [5.05–5.12] | 1.21x | White Whale |
| C6, six 404k coding sessions (tok/s, mean of waves 1–2) | **525.9** [520.7–532.2] | 392.1 [387.8–400.1] | 1.34x | White Whale |
| C6 404k step, from client spans (ms) | **52.8** [52.1–53.3] | 73.4 [71.8–73.6] | 1.39x | White Whale |
| C6 404k tokens per step per sequence | 4.62 [4.62–4.63] | **4.79** [4.75–4.82] | 0.96x | vLLM |
| C6 404k White Whale forward time per step (ms, step timer) | 40.39 [40.01–41.99] | n/a | | |
| 25.6k coding edits, C6 (tok/s, measured wave) | **733.4** [726.6–746.1] | 447.2 [439.2–457.8] | 1.64x | White Whale |
| 25.6k coding edits, C1 (tok/s, measured wave) | **476.0** [470.3–476.4] | 252.3 [251.3–269.2] | 1.89x | White Whale |
| Warm short coding decode, 1 client (tok/s, median of 6 waves) | **430.5** [429.5–434.4] | 252.0 [251.3–258.0] | 1.71x | White Whale |
| Warm short coding decode, 4 clients | **763.7** [757.7–767.8] | 450.4 [449.3–459.3] | 1.70x | White Whale |
| Warm short coding decode, 6 clients | **777.7** [768.2–779.1] | 495.4 [482.5–504.4] | 1.57x | White Whale |
| 400k essays, six clients, first pass (tok/s, both waves) | **306.2** [284.2–318.0] | 132.1 [101.6–166.1] | 2.32x | White Whale |
| 400k essays, six clients, second pass (tok/s, both waves) | **325.6** [320.9–328.3] | 193.7 [186.0–204.2] | 1.68x | White Whale |
| Boot to serving (s) | **94** [79–99] | 323 [319–334] | 3.4x | White Whale |

**How to read the ratios:**

- Higher-is-better rows: White Whale ÷ vLLM.
- Time rows: vLLM ÷ White Whale, so a value above 1 means White Whale is faster.
- The "first pass" essay row includes vLLM's first-use kernel compilation for the new shapes. The harness README says to
  run vLLM's long-context fixture twice and compare the later pass, so the second-pass row is the fair decode
  comparison. White Whale's two passes differ by 6 %.

#### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](../../docs/notes/speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](../../benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 306.2–325.6 tok/s against 525.9 for six-client coding (the essay
  fixture differs in prompts, context and output length, so the ratio is not the drafter alone).
- Loosening the gate does not fix prose: at ~400k ×6 essays, gate 0.2/0.1 and 0.1/0 lost 8 % and 33 % against 0.4/0.1
  ([ledger](../../benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). The released drafter head is
  no better on prose (+0.01–0.02 tokens). The drafter attends to a 128-position window of target features (study §2).

- From 2026-12-10 to 2026-12-11 production injected the terse reasoning style (`WW_THINK_STYLE=terse`, [API.md](../../API.md#reasoning-style); `none` again since 2026-12-11, user decision).
  Paired planning-set runs at T = 1 (two seed bases, P T P T) show no effect on thinking tokens or tok/s beyond
  draw-to-draw noise ([ledger](../../benchmarks/experiment-ledger.md), "Think-style verification"):
  - thinking tokens per task: plain 20.4k / 12.0k, terse 10.8k / 18.1k;
  - tok/s: 167.3 / 160.5 against 189.7 / 166.1;
  - Session E's 22.8k → 10.8k and 182 tok/s were one seeded draw; its quality rows (GSM8K 96.5 % (−1),
    HumanEval 98.2 % (+1.9), needles 5/5) are single runs ([session E](../../benchmarks/reports/session-e-20261210.md));
  - the tables here and the harness identity runs are style-off.

**Live probes, 2026-12-09 (observations, not a benchmark).** Engine-log `speculative source=learned rounds proposed
accepted` lines from production during a live omp session (LiteLLM deepseek route, thinking auto), plus 400-token
probe requests sent concurrently with that session. One sample each; the log lines were not archived:

| Probe | Accepted drafts per step |
|---|---:|
| Tight code file | 5.7 |
| Planning text, thinking on | 1.33 |
| Planning text, thinking off | 1.71 |
| Prose essay | 0.57 |
| Long thinking request in the omp session (~50k context) | ~1.07, at ~130 tok/s C1 with a ~15 ms step |

- The step time was normal at ~50k context; the low rate came from the drafts.
- Temperature is not the cause: the same code request at T=0 and T=1 accepted 169 of 189 and 170 of 181 proposed drafts.
- The next optimisation round targets app-building agent sessions (planning, thinking and code): the
  [app-building fixture](../../benchmarks/harness/README.md#app-phase-app-building-agent-fixture) as the baseline, a
  [lookup A/B](../../benchmarks/harness/plans/app-lookup-ab.md) and a
  [low-confidence tree speculation plan](../../docs/notes/tree-speculation-lowconf-2026-12-09.md).

#### Planning set: White Whale vs vLLM (same drafter)

The app fixture (`tools/app_build.py`, v2 defaults: ~40k history, 8,192 tokens and 4 tool round trips per turn) on
both engines, C1 unless noted.

- **Sources:** [report](../../benchmarks/reports/vllm-planning-reference-20261211.md), 2026-12-10, one vLLM
  boot via [`vllm_reference.sh`](../../benchmarks/harness/vllm_reference.sh); White Whale numbers from the
  [planning set](../../benchmarks/reports/app-planning-20261210.md), [session C](../../benchmarks/reports/session-c-20261210.md),
  [session G](../../benchmarks/reports/session-g-20261211.md) and the ledger's "Think-style verification".
- **vLLM:** DSpark k = 5 with the checkpoint's **released** head; it always proposes 5.
- **White Whale production:** the **code** head (Diffbot's fine-tune of the released head) behind its confidence gate
  (width 9 solo, 7 multi).

| Arm | White Whale tok/s | vLLM tok/s | Accepted drafts per step: White Whale (proposed) / vLLM (of 5) |
|---|---:|---:|---|
| Planning, T = 0 | 197.2 | 203.5 | 2.23 (3.25) / 2.51 |
| Planning, T = 1 (seed bases 1000, 20261210) | 160.7 / 167.3 | 188.2 / 187.7 | 1.70 (2.79), 1.82 (2.92) / 2.17, 2.19 |
| Default (code) set, T = 0 | 217.8 | 238.5 | 2.98 (4.14) / 3.16 |
| Default set, T = 1 (seed base 20261210) | 218.2 | 220.3 | 2.90 (4.22) / 2.82 |
| Planning C3, T = 1, aggregate (per client) | 239.4–240.1 (88–94) | 305.5 (113–116) | 1.61 (2.43) / 2.19 |
| Six cold 25.6k edits: slowest first token s | 3.4 | 3.1 | — |

- **Agent-turn TTFT** (T = 1, seed bases 20261210 / 1000, production since [session L](../../benchmarks/reports/session-l-20261211.md):
  the recorded planning chains re-sent in order):

  | Requests | White Whale | vLLM |
  |---|---|---|
  | All, mean | 0.74 / 0.49 s (session J's production: 1.18 / 1.10 s) | 0.219 / 0.205 s (its own texts) |
  | `tool` turns, median | **0.22 / 0.24 s** | – |
  | `user` turns, median | 1.44 / 0.58 s | 0.18–0.27 s |

  vLLM reuses the KV blocks its decode wrote, so its user turns recompute only the new message. White Whale restores
  only snapshots that equal a cold prefill, so in this table a user turn still recomputes the previous output.
- **Since 2026-12-12 ([session S](../../benchmarks/reports/session-s-20261213.md)): user turns 0.24 / 0.25 s median.**
  `WW_IDLE_OWN_OUTPUT=1` prefills the next turn (prompt + the engine's own output) at idle on the cold step rule, so the
  user turn restores past the previous output (restored = cold).
  - Closed-loop planning halves, greedy, 2 s user think time, client re-sends the reasoning: matched user-turn median
    1.041 / 1.202 s → **0.236 / 0.249 s** (vLLM 0.18–0.27 s).
  - Session R measured the same replay at T = 1: 0.21–0.27 s in 9 of 10 runs.
  - Clients that drop the reasoning (Codex-like) keep the old numbers: no replay, no wait.
- **Since 2026-12-12 ([session Q](../../benchmarks/reports/session-q-20261212.md)):** `WW_SPEC_VERIFY_SPLIT=64` makes the
  T = 1 step 0.32–0.40 ms shorter on identical text: planning T = 1 +2.0 to +2.5 % (seed bases 1000 / 20261210: 160.9 →
  164.5 and 159.4 → 163.0 tok/s on one boot with turn steps on). The table above predates it.
- **Since 2026-12-12 ([session U](../../benchmarks/reports/session-u-20261213.md)):** `WW_PDL=1` (programmatic dependent
  launch on the decode chains) makes the planning T = 1 step a further ~0.30 ms shorter on identical text: +1.83 to
  +1.91 % against the average of the neighbouring controls, C P C P C on one boot.
  - Seed base 1000: controls 165.0–166.1, PDL 168.5 / 169.2 tok/s.
  - Seed base 20261210: controls 163.6–163.8, PDL 166.7 / 166.8 tok/s.
  - vLLM: 188.2 / 187.7 tok/s (table above), so vLLM is now ~11–13 % faster at planning T = 1 (12–17 % before).
- vLLM's per-position acceptance on planning at T = 1 is 0.79 / 0.56 / 0.39 / 0.26 / 0.18. Cut at White Whale's
  ~2.9 proposed, that is ~1.7 accepted, what White Whale gets: the drafters are equal per proposed position.
- The gap is chain length at equal step time: vLLM verifies 6 rows in 16.9–17.4 ms, White Whale's solo step is
  16.6–17.6 ms with ~4 rows, and longer chains cost it ~0.9 ms per extra row (B2 trace boot).
- Texts, sampler, rng and thinking enablement differ (vLLM: `chat_template_kwargs` thinking + `high`); greedy texts
  differ too, so this is a speed comparison, not same-text.

#### Per-run values

| Metric | N1 | N2 | N3 | V1 | V2 | V3 |
|---|---:|---:|---:|---:|---:|---:|
| Prime, last first token (s) | 181.0 | 183.6 | 181.2 | 269.1 | 404.6 | 266.5 |
| Prime, mean TTFT (s) | 180.9 | 183.4 | 181.0 | 159.1 | 235.3 | 157.2 |
| C6 404k waves 0 / 1 / 2 (tok/s) | 496 / 512 / 540 | 487 / 490 / 552 | 462 / 511 / 554 | 20 / 374 / 402 | 13 / 375 / 425 | 20 / 376 / 408 |
| C6 first token, wave 1 (s) | 1.20 | 1.62 | 1.18 | 2.13 | 1.85 | 1.84 |
| C6 step / forward (ms) | 52.8 / 40.0 | 53.3 / 40.4 | 52.1 / 42.0 | 73.4 | 71.9 | 73.6 |
| C1 404k waves 0 / 1 / 2 (tok/s) | 330 / 330 / 331 | 324 / 331 / 332 | 319 / 331 / 332 | 268 / 274 / 283 | 258 / 276 / 250 | 273 / 275 / 286 |
| C1 step (ms) | 18.70 | 18.64 | 18.68 | 18.32 | 19.16 | 18.15 |
| 25k C6 / C1, measured wave (tok/s) | 746 / 476 | 733 / 476 | 727 / 470 | 458 / 251 | 439 / 252 | 447 / 269 |
| Short decode C1 / C4 / C6, median (tok/s) | 430 / 764 / 778 | 434 / 768 / 779 | 430 / 758 / 768 | 258 / 449 / 495 | 251 / 459 / 504 | 252 / 450 / 483 |
| Cold 60k / 196k / 505k, seed set a (s) | 4.61 / 14.85 / 40.03 | 4.56 / 14.60 / 39.29 | 4.55 / 14.86 / 41.90 | 6.11 / 20.01 / 54.45 | 8.42 / 19.54 / 43.76 | 6.03 / 19.62 / 53.49 |
| Cold 60k / 196k / 505k, seed set b (s) | 4.88 / 15.44 / 42.54 | 4.62 / 15.67 / 41.42 | 4.91 / 15.68 / 41.47 | 6.35 / 19.89 / 54.22 | 4.40 / 14.08 / 37.72 | 5.98 / 19.58 / 53.45 |
| Warm repeat 60k / 196k / 505k (s) | 0.052 / 0.077 / 0.103 | 0.052 / 0.081 / 0.104 | 0.052 / 0.079 / 0.102 | 0.186 / 0.275 / 0.400 | 0.189 / 0.298 / 0.521 | 0.185 / 0.263 / 0.431 |
| Essays pass 1: prime (s); waves (tok/s) | 180.2; 292 / 318 | 180.6; 303 / 318 | 180.7; 284 / 309 | 255.0; 106 / 159 | 170.6; 106 / 166 | 252.7; 102 / 158 |
| Essays pass 2: prime (s); waves (tok/s) | 2.5; 325 / 328 | 3.0; 324 / 327 | 2.6; 321 / 328 | 1.4; 199 / 191 | 1.5; 204 / 196 | 1.5; 186 / 189 |
| 400k needles: hits; s per request | 5/5; 30.6–34.1 | 5/5; 31.3–31.7 | 5/5; 30.8–32.1 | 5/5; 43.1–44.0 | 5/5; 29.2–29.8 | 5/5; 43.2–44.1 |
| Boot to serving (s) | 79 | 99 | 94 | 323 | 319 | 334 |

#### Run-to-run spread

Spread here is (max − min) ÷ median over the three runs.

**White Whale** varies by at most a few percent:

| Measure | Spread |
|---|---:|
| Prime | 1.4 % |
| C1 tok/s and step time | 0.3 % |
| C6 tok/s | 2.2 % |
| C6 forward time | 5 % (N3 42.0 ms against 40.0–40.4) |
| 25k C6 | 2.7 % |
| Short decode | 1–1.4 % |
| Single cold prompts (two seed sets) | 7–8 % |

**vLLM** is stable on decode but bimodal on prefill:

| Measure | Spread |
|---|---:|
| C6 | 3 % |
| C1 | 6 % |
| 25k C6 | 4 % |
| Short decode C6 | 4 % |

Prefill is bimodal: per-prompt rates were either ~9.3–10.0k tok/s or ~11.5–13.9k tok/s, with one sample between them
(V2 60k seed set a: 7,132 tok/s, 8.42 s).

- Runs V1 and V3 stayed in the slow mode throughout.
- V2 had the slowest prime (404.6 s; 67 s per prompt) but the fastest single prompts (seed set b: 4.40 / 14.08 / 37.72 s)
  and needles (29.4 s against 43.3 s).
- Resulting spreads: single prompts 30–66 % (60k: (8.42 − 4.40) ÷ 6.07) and the prime 51 %.
- These rows had no prefix-cache hits; the vLLM counters were unchanged across them.
- The cause was not isolated. Candidates are the NVMe Engram gather and page-cache state, and the CPU-expert pools.

The medians use every sample, so the fast mode does not move them.

### Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths, ~401k tokens each, 400-token answers):
  **5/5 in every run on both engines**, with identical answers.
- **White Whale bit-exactness.** Every gated fixture was identical across N1–N3 and equal to its frozen reference:
  - prime outputs: 6/6 = reference, in all three runs;
  - C6 404k: 18/18 rows = the A1 hashes;
  - C1 404k: 3/3 = A1;
  - 25k C6: 2/2 waves = the e0-e2 reference;
  - 100k needle: the r68c class, depth 0.3 empty at the 400-token limit and depth 0.95 found;
  - single cold prompts and warm repeats: identical across runs, each warm repeat identical to its cold answer;
  - short decode at C1/C4/C6, 25k C1, the 400k needles.

  The **400k essays** were not bit-stable across boots. Within a boot, pass 1 and pass 2 were identical. Across boots
  there were two output classes, both seen in earlier rounds:
  - N1 = N3;
  - N2 differs in clients 3 and 4 of wave 0 and client 3 of wave 1, and equals r82's X6 class (`f2a1, 2e08 | 1263`).

  The essay contexts are six concurrent cold 401k prompts. Their prefilled KV evidently depends on boot-to-boot timing,
  as the cold-prefix class effect does (item 6 of the retired TODO, "Trace the first numerical difference in cold-prefix
  reuse"; `git show 57a1834:TODO.md`). The essays are not a gate fixture, and retrieval was unaffected.
- **vLLM output stability.** These outputs were identical across V1–V3:
  - the prime outputs (128 tokens);
  - the 400k needle answers;
  - four of the six single cold prompts.

  These differed:
  - every decode fixture (C6, C1, 25k, short decode, essays), from run to run and from wave to wave;
  - some warm repeats, from their cold answer.

  The recipe runs an FP8 all-reduce and probabilistic draft sampling; which of these, or batch-dependent kernels,
  causes the drift was not isolated. vLLM returns reasoning in `reasoning`, which `needle_hash.py` does not read,
  so vLLM's needle rows hash content only.
- **100k needles at a 400-token budget:**
  - vLLM answered both depths (2/2) in V1 and V2; in V3 it spent the whole budget reasoning at depth 0.95
    (`ok=false`, `finish=length`, 1/2);
  - White Whale spends the whole budget reasoning at depth 0.3 (`finish=length`, 1/2). This is the unchanged r68c
    behaviour; it answers at 2,000 tokens (r78).

### Where vLLM still wins

1. **Burst TTFT.**
   - vLLM finishes the six prime prompts one at a time: the first client gets a token at 49 s against 180 s, and the
     mean is 159 s against 181 s.
   - White Whale's round-robin prefill finishes all six together and reaches the last first token 88 s sooner.
   - FCFS ordering was measured in r81/r82 (arrival v2/v3): it cut mean TTFT by ~41 % but cost the first decode wave
     5–16 %, so it was not promoted.
   - [Session W](../../benchmarks/reports/session-w-20261213.md) (2026-12-13) measured FCFS with burst-aware eviction
     (`WW_PROMPT_ORDER=arrival:short=32768`, `WW_PREFIX_EVICT=burst`): first / mean / last client 30.9 / 107.0 / 183.0 s
     against rr's 180.0 / 180.7 / 180.9 s and vLLM's 49.1 / 159.1 / 269.1 s, identical outputs. The first warm decode
     wave still lost 3.9 % (plain FCFS 9.2 %), so it is not promoted; production stays round robin.
   - [Session X](../../benchmarks/reports/session-x-20261213.md) (2026-12-13) measured FCFS with `WW_PREFIX_EVICT=chain`
     (production since then): first / mean / last client 31.9 / 108.7 / 186.4 s (two boots), identical outputs, and the
     first warm wave within 1.9 % of round robin (all six snapshots restored from RAM). Still not promoted: on a
     six-client closed-loop agent run the median user turn rose from 1.71 to 2.29 / 2.42 s, and the worst short turn
     behind a long prompt reached 1.34 × round robin's.
2. **Concurrent prompts with a shared prefix.**
   - Six simultaneous cold 25.6k edits of the same file reach their first tokens in 2.7 s on vLLM against 12.4 s on
     White Whale. vLLM's counters show 332,800 of 358,750 prompt tokens served from its prefix cache in that phase:
     it computes the shared prefix once.
   - White Whale prefilled each of the six copies; its prefix tier only helped the later waves.
   - Since 2026-12-11 (`WW_PREFIX_SHARE=1`, [session G](../../benchmarks/reports/session-g-20261211.md)) it computes the
     shared prefix once too: 3.47 / 3.42 s against 12.33 / 12.40 s, 31,020 instead of 153,900 rows, outputs
     unchanged. vLLM's 2.7 s is still ahead.
   - Since 2026-12-13 (`WW_PREFIX_SHARE_EXTENT=step`, [session W](../../benchmarks/reports/session-w-20261213.md)) the
     followers restore at the prompts' common `last_prefix` (25,600) instead of the last full chunk (24,576): 2.63 /
     2.63 s against 3.46 / 3.54 s on the same boot, outputs equal to cold prefill. That is below vLLM's 2.66–3.17 s in
     this comparison; the two were not measured back to back.
3. **Restoring cached long contexts.** The essays' second pass brought back six ~401k contexts in 1.5 s on vLLM
   (GPU prefix cache) against 2.6 s on White Whale (RAM prefix tier).
   - [Session X](../../benchmarks/reports/session-x-20261213.md) measured 2.5–2.6 s with three of the six snapshots in RAM
     and 3.7 s with one; each disk restore takes 0.39–0.57 s on the scheduler thread, a RAM restore ~1 ms.
   - Since 2026-12-13 (`WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`, XXH3 snapshot checksums,
     [session Y](../../benchmarks/reports/session-y-20261213.md)) the disk reads run in parallel from queue time (0.13–0.18 s
     each) and preparation takes ~15 ms: **0.82 s**, below vLLM's 1.5 s in this comparison; the two were not measured
     back to back.
4. **Peak per-prompt prefill rate.**
   - vLLM's fast-mode samples (13.4–13.9k tok/s; 505k in 37.7 s) beat White Whale's best single prompts (12.9–13.4k
     tok/s; 505k in 39.3 s).
   - The fast mode is intermittent; the median vLLM rate is 9.4–10.0k tok/s.
5. **Per-step numbers.**
   - At C1, vLLM's step is 2 % shorter (18.32 against 18.68 ms). White Whale still decodes 19 % faster because it
     commits 6.19 tokens per step against 5.11.
   - At C6, vLLM commits slightly more tokens per step (4.79 against 4.62), but its step is 39 % longer.
6. **First tokens of the 400k essay decode waves.** In pass 1, wave 0 (the first decode wave after the cold prime), the
   slowest client got its first token after 4.0–4.5 s on vLLM against 5.4–6.0 s on White Whale; wave 1 was closer
   (3.95–4.15 against 4.32–4.34 s).
7. **100k needle at 400 tokens:** vLLM 2/2, 2/2, 1/2 against White Whale's 1/2 in every run; see Correctness.
8. **App-fixture decode at ~40–55k (planning and default sets, 2026-12-10;
   [planning set vs vLLM](#planning-set-white-whale-vs-vllm-same-drafter)).**
   - vLLM decodes planning text 3 % faster at T = 0, 12–17 % faster at T = 1 and 27 % faster in aggregate at C3.
   - It decodes the default set 9.5 % faster at T = 0 (flat at T = 1).
   - Drafter quality per proposed position is the same. vLLM verifies all 5 drafts per step at White Whale's step
     time, while White Whale's gate cuts chains at ~3 because extra rows cost it ~0.9 ms each.
   - The six-edit cold wave is now 3.1 s on vLLM against 3.4 s (this run; 2.7 s in the final comparison).

### Method

**White Whale:**

- Image `ds4-flash-rs:tp2-r82-20261208` (`sha256:715d3ba388518043ca0c9e583dd16b45fd441cc234ab93676606bb8748cd05aa`,
  revision `19c0529`), the production image (`latest`) at the time.
- The later production images are listed in [CHANGELOG.md](../../CHANGELOG.md). They are bit-identical to it at temperature 0
  with `WW_THINK_STYLE=none` (production runs `none` since 2026-12-11)
  ([app baseline](../../benchmarks/reports/app-baseline-20261209.md), [validation](../../benchmarks/reports/ww-env-validation-20261209.md),
  [direct-API validation](../../benchmarks/reports/direct-api-validation-20261209.md), [rename switch](../../benchmarks/reports/rename-switch-20261209.md)).
- Booted by the harness (`benchmarks/harness/lib.sh` `server_up`) with `benchmarks/harness/production.env` at harness
  checkout `627e0f7`.
  - The r82 image predates the `WW_*` rename and reads the names with the legacy `DS4_` prefix, so that file (and
    the run) used them. The current image reads the `WW_*` equivalents, which are the names used below.
  - The file holds the same settings as the live production container (then `dsv41-flash-rust`, now `white-whale`).
  - The benchmark container adds the engine defaults `WW_ADAPTIVE_DRAFT_BUDGET=0`, `WW_MOE_CUDA_GRAPH=0` and
    `WW_PEER_REDUCE=1`.
- Two observability flags were added, as in every r77–r82 bracket, as run: `DS4_STEP_TIMING=1` (host clock only; now `WW_STEP_TIMING`) and `DS4_MOE_STATS=0` (now `WW_MOE_STATS`). <!-- ww-env: legacy -->
- A fresh, empty prefix tier per boot.
- GPU core dumps and the hang watchdog were armed.
- Harness checkout `627e0f7`.

**vLLM:**

- The `dsv41-flash-exl3` production compose file (`~/llm/models/dsv41-flash-exl3.yml`, sha256 `047bd9b4fa55b758…`,
  generated by the workstation's rotation tool, [workstation](../../docs/workstation.md)).
- Image `dsv41-flash-1017-exl3-3bpw-sm120-lmcache`
  (`sha256:3689a42b8a151bf85d72d03b733ec6f353dba5936ff2558b577687c4f5908aa0`), built on vLLM nightly `5555a2d8` with the
  recipe's patch series, the vllm-exl3 plugin, sm_120 kernels and LMCache 0.5.7.
- Recipe pack `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` at HF commit `6110453` (recipe revision b98e,
  2026-11-14); weights at `451f7dc`.
- Serving configuration:
  - TP2, 512k context, `--max-num-seqs 6`, chunk 8192;
  - fp8 KV, 11 GiB per GPU;
  - DSpark k=5;
  - CPU decode experts, NVMe Engram;
  - LMCache with a 48 GiB RAM tier and a 128 GiB disk tier.
- Each boot got a fresh, empty LMCache disk directory (`DSV41_LMCACHE_DIR=/root/.cache/lmcache-final-<run>`), deleted
  after the run (19 GiB each).
- The on-disk TileLang/Triton JIT caches persisted, as they do in production.

**Same for both:**

- GPUs 1 and 2 (RTX PRO 6000 Blackwell, 600 W limit, no clock lock). GPU 0 (RTX 5080) was not used by either engine; it
  ran the Winnow decision model (~9.9 GiB) and desktop processes. LiteLLM, SearXNG and other unrelated containers were up
  (`<run>.ambient`).
- Port 8001 with the same API key.
- One short warm-up chat request after boot. White Whale additionally runs its own boot-time warm-up (`WW_WARMUP=1`,
  `WW_WARMUP_DECODE=1`; included in its boot time); vLLM compiles remaining kernels on first use.
- The production service was stopped for the whole session and restored after it.

**Ambient state**, recorded before each boot (`<run>.ambient`) and every 5 s during the run (`<run>.smi.csv`):

- power limit 600 W on both GPUs;
- idle temperature 27–36 °C;
- peak 49–55 °C during the runs;
- peak power 438–558 W, never at the limit;
- median SM clock under load 2,737–2,760 MHz for White Whale and 2,812–2,827 MHz for vLLM (busy samples above 200 W).

**Interleaving:** N1 20:48, V1 21:10, N2 21:44, V2 22:06, N3 22:42, V3 23:04 (PST, 2026-12-08). Each run was a full
boot through teardown: ~21 min for White Whale, ~35 min for vLLM.

**Run sequence.** Every run executed `benchmarks/results/agents/final-vllm-20261209/final.sh <run> <engine>`.

| # | Phase | Command and notes |
|---|---|---|
| 1 | Warm-up | `POST /v1/chat/completions`, 64 tokens. |
| 2 | Prime | `tools/six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`: six cold 404k coding prompts. vLLM adds `--baseline`, client timing only. |
| 3 | C6 404k | `tools/long_decode.py --histories benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`. Wave 0 is a second cold 6 × 404k prefill; waves 1–2 are measured. vLLM adds `--external`. |
| 4 | C1 404k | The same command with `--clients 1`. |
| 5 | 25k edits | `benchmarks/harness/decode.sh` with `SERVER=external CLIENTS="6 1" WAVES=2 VARY=7`: `tools/edit_scaling.py`, 25,625-token prompts, wave 0 warm-up. |
| 6 | 100k needles | `needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95`. |
| 7 | Single prompts | `tools/cold_prefill.py --timing-only`, one request each: warm-up `5000,602047`; seed set a `19000,602041 62000,602042 160000,602043` cold; set a again as exact repeats (White Whale adds `--expect-cache-hit`); set b `19000,5817 62000,5818 160000,5819` cold. vLLM adds `--no-metrics`. |
| 8 | Short decode | `decode.sh` with `SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7`, the Dec 4 short decode: first wave warm-up, six measured. |
| 9 | 400k essays | `benchmarks/harness/long_ctx.sh` with `SERVER=external WORDS=127000 WAVES=2`, run twice (`-400k`, `-400k2`; same seed, so the second pass restores the contexts from cache). |
| 10 | 400k needles | `needle_hash.py --seed 4102 --words 127000`. |

**Metric definitions:**

- Prefill rate is prompt tokens ÷ TTFT.
- C1 step time is the decode span ÷ engine steps per wave. White Whale's steps come from `/metrics` `batch_steps`. For
  vLLM they are DSpark drafts per sequence (`vllm:spec_decode_num_drafts_total` ÷ clients ÷ waves).
- C6 step time uses the same span method; White Whale's denominator is `multi_decode_steps`.
- White Whale's `forward_ms` comes from its step timer.
- vLLM tokenizes the six prime prompts to 403,974 tokens against White Whale's 404,000: its chat template renders 26
  fewer tokens. This made the prime client's exact-length check fail once per vLLM run without affecting the timing.
  The single-prompt token counts were identical on both engines.

### Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 519 before and after (six boots) |
| GPU cores | none |
| Fatal log lines | none |
| Hangs | none |
| Request errors | none |
| vLLM preemptions (C6, C1) | 0 |
| White Whale MoE allocation OOM | 34 / 27 / 29 lines, all `recovery=retry`, none `exhausted`, during cold prefill (known since r70) |
| Requests through LiteLLM during the session | none logged |

### How the engine got here

White Whale went from about 220 tok/s (C1, measured on the r68c image on 2026-12-05/06; the ledger's first C1 404k
measurements) and 276–303 tok/s (C6) to the numbers above in rounds r68c–r82. Each change was A/B-gated with bit-identical outputs. The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return.

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](../../benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](../../docs/notes/idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.

## Engine README headline, 2026-12-08 (r82) and earlier

### Headline benchmarks as of 2026-12-08

**Production on 2026-12-08: `ds4-flash-rs:tp2-r82-20261208` with the r82 env (r82 prompt path: indexer v2, owner-only HC work on the side stream, async prefix stores, sliced Engram return; r75 kernel levers, confidence-gate policy `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`, 32 MiB tracked cuBLAS workspaces, r77 scorer epilogue, 8-tile heads and weight-stationary dot tiles, attention core v3 for launches of 16+ rows).** Greedy outputs are bit-identical to r68c again, including the 100k needle that r76's 8 MiB workspace had changed (r79). Long-context agentic decode against the local vLLM recipe (same scripts, same GPUs, two measured waves per fixture; `benchmarks/reports/r73-host-upload-argmax-20261207.md`, `benchmarks/reports/r77-warm-kernels-20261207.md`, `benchmarks/reports/r78-quality-prefill-20261208.md`, `benchmarks/reports/r79-exactness-v3-20261208.md`, `benchmarks/reports/r82-prefill-kernels-20261208.md`):

| Fixture | Native engine | vLLM reference |
|---|---:|---:|
| C1, one 404k coding session | **331 tok/s** (18.7 ms per step, 6.19 tokens per step) | 272 tok/s (18.4 ms, 5.0 tokens per step) |
| C6, six 404k coding sessions | **~505–545 tok/s** (forward 40.2–40.4 ms per step at r77; r79's v3 threshold −0.4 to −0.5 ms) | 376 tok/s same-session; 430 in an earlier six-wave run |
| C6, 25.6k coding edits | **~734 tok/s** (r79: +1.2 % against interleaved controls) | ~490–510 tok/s |
| Cold six-client ~401k prime, last first token | **182.6 s** (all six together; r81: 204 s) | 238 s (second run after boot) / 452 s (first run after boot), prompts served one after another |
| Fresh single cold prompt, 60k / 196k / 505k tokens | **4.6–4.7 / 14.9–15.1 / 39.5–41.6 s** | 8.6 / 19.9 / 50.6 s |

The native prime and single-prompt rows are from r82 (2026-12-08; fresh boot, empty prefix tier, the r82 env; the single prompts use the Dec 4 seeds and a second seed set); the vLLM rows are r78's fresh-boot prime and vLLM's Dec 4 single-prompt numbers for the same prompts. vLLM prefills the six prompts one at a time. Its mean first token is earlier (161 s against 182 s); native's prime rate (~13.3k tok/s) is now level with vLLM's steady prompt rate (r78: 11.8k, 12 % behind). The earlier "vLLM 190 s" prime figure is not a cold number: it came from a vLLM whose LMCache already held prompt blocks, and fresh-tier vLLM primes on 2026-12-05 took 447–472 s.

C6 aggregate tok/s carries about ±8 % wave-to-wave noise; per-step forward time and the C1 step time are the stable measures. The 2026-12-05/06 rounds that produced these numbers (decode arena v2, lazy capacity, batched reclaim, session-aware drafter width, early route staging, fetch hiding, hyper-connection side stream, prompt-buffer release, cached free-memory accounting, a copy stream for the attention uploads, hop fusion, and the round-75 bit-exact kernel set (load-hoisted residual prepare, weight-stationary router, register-only top-k, shared-memory attention core, batched radix indexer select, exact expert grids, fused q/kv prep, split argmax), a confidence-gate policy for the drafter, eager cuBLAS contexts with a small tracked workspace, the round-77 indexer-score epilogue, 8-tile vocabulary heads and weight-stationary dot tiles: P2P stores with flag pollers instead of copy + cross-device events) are recorded in `benchmarks/experiment-ledger.md` and `TODO.md` item 1, with the critical-path methodology in `docs/notes/idle-attribution-2026-12-06.md`.

Earlier headline, warm 25.6k-token coding-edit decode (2026-11-29, locked clocks, prefixes pre-stored):

| Clients | Native engine | vLLM reference |
|---:|---:|---:|
| 1 | **410 tok/s** | 282 tok/s |
| 4 | **603 tok/s** | 518 tok/s |
| 6 | **573 tok/s** | 557 tok/s |

Same-session rerun at the GPU base state (600 W, no clock lock, 2026-11-29 evening, round 19 vs the vLLM recipe booted back to back; `benchmarks/reports/vllm-comparison-base-state-20261129.md`): 260 / 475 / 481 vs 253 / 497 / 547 tok/s. The table above was measured with locked clocks and with the benchmark prefixes already stored in the persistent prefix tier, whose older entries steer the model toward code-heavier edits that the drafter accepts more often (round 18d restoring them at base state: 573 / 544; computing them: 484 / 475).

Since round 19 every prompt runs on a static expert placement (hot set pinned in VRAM, cold experts pinned in host RAM and streamed through a VRAM ring; `docs/notes/static-expert-placement.md`): after a six-client wave, 1k / 2k / 4k / 8k / 16k new tokens reach the first token in 0.33 / 0.41 / 0.73 / 1.29 / 2.32 s and 32k / 64k / 128k / 196k prompts in 4.5 / 8.4 / 16.4 / 25.0 s (round 18c: ~0.6 / 0.8 / 1.3 / 2.5 / 4.2 s and 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27 s); fresh-process 16k / 60k / 196k 2.1–2.3 / 7.5–7.8 / 24.6–24.8 s (18c: 4.4–4.7 / 7.9–9.4 / 24.7–25.3). Round 20 (same evening: GPU prompt router on the full-slot path, Engram overlap, asynchronous prefix store, half-precision peer staging, 4 prompt slices per layer, transfer-stream collect) brought fresh 60k / 196k prompts to 7.8–7.9 / 21.8–21.9 s at the GPU base state (round 19 at that state: 9.3 / 25.8; vLLM 4.7 / 14.9; `benchmarks/reports/vllm-comparison-base-state-20261129.md`). Decode under the static layout is not slower: with both arms started from an empty prefix tier it measured C4 503 / C6 545 tok/s with the drafter and 337 / 392 without, against 480 / 475 and 328 / 360 for the round-18 configuration; the C4/C6 table above was measured with the persistent prefix tier, whose stored prefixes make the model write code-heavier edits that draft better (see `docs/notes/static-expert-placement.md`, Findings). Earlier, short prompts after decode (the usual agent turn on a cached prefix) ran their experts on the decode-format slots since round 15: 1k / 2k / 4k / 8k / 16k new tokens after a six-client wave reach the first token in ~0.55 / ~0.57 / ~1.0 / ~2.1 / ~3.55 s (round 17 with the shipped 4 GiB transient pool; the TP2 path measured 1.5–2.2 / 1.7–2.2 / 2.2–2.8 / 3.2–3.3 / 6.2 s in the same session); prompts above 24k tokens keep the TP2 rank-shard path.

The native rates are medians of six waves at 375 W per GPU. C4/C6 are the round-14 image (`ds4-flash-rs:tp2-round14-20261129`, GPU-resident decode routing; the round-13 host-path controls in the same session measured 534 / 554): wide inline MoE descriptors, an 88 GiB expert cache with a 4 GiB VRAM reserve and the stream-ordered expert-slot allocator; C1 predates them and was not remeasured. Decode returns to these rates right after long cold prompts ([shard eviction](../../benchmarks/reports/expert-shard-eviction-20261127.md)). Cold first output on a fresh process (round 8: head-parallel prompt attention, sampled top-512 selection): ~2.5 s at 16k, ~8.5 s at 60k and 28–31 s at 196k tokens (vLLM on this host: 2.9 / 8.1 / 20.6 s). On a server that has been decoding, part of the 322 GB checkpoint has left the 246 GB page cache and prompts read it back from NVMe; round 9 cuts prompt expert shards from the GPUs' own full slots instead of host RAM, and round 10 marks those experts' host pages cold so decode evicts them instead of the Engram tables, round 12 stops a per-layer buffer-pool reclaim that synchronized the GPU, and round 13 orders the two-GPU expert exchange with events instead of host drains: 16k ~4.4 s (was 17–19), 60k 10–11 s, 196k ~26 s; fresh-process 196k 24–25 s (vLLM 20.6 s) ([round 8](../../benchmarks/reports/round8-20261129.md), [experiment ledger](../../benchmarks/experiment-ledger.md)). vLLM reference rates were published at 600 W per GPU. Six independent ~404k-token sessions measured 304.5 aggregate tok/s in a separate run. See the reports for methods and raw data.

- [r69–r72: early staging, fetch hiding, hop fusion, collect hop, direct staging (2026-12-06)](../../benchmarks/reports/r71-collect-rows-20261206.md)
- [Round 4 design and critical-path idle ledger (2026-12-06)](vllm-gap-round4-2026-12-06.md)
- [Round 67 peer-fence fix and matched vLLM bracket (2026-12-04)](../../benchmarks/reports/peer-lifetime-round67-followup-20261204.md)
- [Full native vs vLLM suite and async slot-lifetime follow-up (2026-12-04)](../../benchmarks/reports/full-native-vs-vllm-20261204.md)
- [Native engine vs the local vLLM recipe, same scripts (2026-11-29)](../../benchmarks/reports/vllm-comparison-20261129.md)
- [Rounds 14–17: GPU-resident decode routing, full-slot prompt tails, two races](../../benchmarks/reports/rounds14-17-20261129.md)
- [Round three C4/C6: host stalls and expert residency](../../benchmarks/reports/c46-round3-20261127.md)
- [Prefix-fix C4/C6 comparison and run data](../../benchmarks/reports/prefix-fix-benchmark-20261127.md)
- [Batch-aware decode optimization and matched controls](../../benchmarks/reports/batch-adaptive-confidence.md)
- [vLLM decode path investigation and rejected shared-budget trial](../../benchmarks/reports/vllm-c46-decode-path-20261127.md)
- [Long-context, cold-prefill and session-capacity results](../../benchmarks/reports/default-profile-headline-20261127.md)
- [All benchmark reports and raw data](../../benchmarks/)


## Workstation BENCHMARKS.md, 2026-12-02 to 2026-12-08

Moved from the top of `~/llm/BENCHMARKS.md` on 2026-12-09 (paths made relative to this repository).

### State on 2026-12-08


**Current production (2026-12-08, r82):** `ds4-flash-rs:tp2-r82-20261208` (`ds4-flash-rs:latest`), selected by `model-cli switch dsv41-flash-rust`, env per the model-cli template. r82 changes (prompt path only; greedy outputs unchanged, decode unchanged):
- Prompt indexer v2 (`DS4_PROMPT_INDEX_V2=1`): taller index tiles with an FP8 multi-row scorer and the radix top-512. The indexer drops from ~150 to ~50 ms per chunk per GPU at ~210k positions; alone it takes the cold six-client prime from ~205 to 186–188 s.
- Owner rebalance (`DS4_PROMPT_PEER_WORK`, `DS4_PREFIX_STORE_ASYNC`, `DS4_ENGRAM_RETURN_SLICED`): about −1.5 to −2 s each.
- All four together: prime **182.6 s** against 204.7–205.6 s for the controls, and the 505k single prompt 39.5–41.6 s against 46.1–48.1 s.
r79 changes (still in place): 32 MiB cuBLAS workspace (bit-identical to r68c, 100k needle gated), attention core v3 for launches of 16+ rows. r81: prefill allocation recovery and request error logging.

The Xid 31 prompt-path fault of 2026-12-04/05 was traced to an LSE stride bug in the FlashInfer sparse-MLA prefill launch and fixed 2026-12-05 ([validation](../../benchmarks/reports/lse-stride-fix-validation-20261205.md)). Every later image passes the 400k retrieval gate, poison-mode lifetime boots and the full A/B brackets with bit-identical greedy outputs.

Decode numbers are from the r77 bracket (cold controls; two measured waves per fixture, same scripts as the vLLM recipe). Prime and prompt numbers are from r82 (native, fresh boot, empty prefix tier) and r78 (vLLM, fresh boot):

| Fixture | Native engine (r77–r82) | vLLM reference | Native at the start of 2026-12-05 |
|---|---:|---:|---:|
| C1, one 404k coding session | **331 tok/s**, 18.7 ms per step | 272 tok/s, 18.4 ms per step | 220 tok/s |
| C6, six 404k coding sessions | **~510 tok/s**, forward 40.2 ms | 376 same-session / 430 earlier | 276–303 tok/s |
| C6, 25.6k coding edits | **~734 tok/s** | ~490–510 | 525 |
| Cold six-client ~401k prime, last first token | **182.6 s** (all six together; r81: 204 s) | 238 s (second run after boot) / 452 s (first run after boot), prompts one at a time | 214 s |
| Fresh single cold prompt, 60k / 196k / 505k | **4.6–4.7 / 14.9–15.1 / 39.5–41.6 s** (r81: 4.8–5.2 / 15.7–16.8 / 46.1–48.1) | 8.6 / 19.9 / 50.6 s (Dec 4, same prompts) | 4.7 / 15.7 / 47.0 s (Dec 4) |

**The earlier "vLLM 190 s" prime was not a cold number:** it came from a vLLM whose LMCache already held prompt blocks. On a freshly booted vLLM with new seeds, the last first token took 452.5 s (first run after boot) and 238.1 s (second run). vLLM's mean first token is earlier (161 s against native's 182 s): it finishes prompts one at a time, while native finishes all six together. Native's prime rate is now ~13.3k tok/s, level with vLLM's steady rate (r78: 11.8k, 12 % behind). Reports: `benchmarks/reports/r78-quality-prefill-20261208.md`, `r79-exactness-v3-20261208.md`, `r82-prefill-kernels-20261208.md`.

What moved it (each A/B-gated, see the engine's `benchmarks/experiment-ledger.md` and item 1, "Close the remaining vLLM gap", of the retired TODO: `git show 57a1834:TODO.md`): decode arena v2 (+11 % C6), lazy cache capacity (+7 %), batched slot reclaim (+4–5 %), session-aware drafter width (C1 +3 %), early route/x staging and fetch hiding (C6 forward 66 → 60 ms), hop fusion (P2P stores + flag pollers replacing copy + cross-device events for staging, TP wires and the collect; C1 26.5 → 23.0 ms), hyper-connection side stream, prompt-buffer release (expert fills ×0.59), cached free-memory accounting + lighter slot acquire (C6 host on the path 3.5 → 1.95 ms), attention uploads on a copy stream (C1 −0.4 ms), multi-row indexer scorer, and the round-75 bit-exact kernel set (C1 22.3 → 19.5 ms, C6 forward 51.2 → 41.3 ms). Rejected with records: kernel-only speedups off the critical path, two-group session interleave, head-split attention as built, direct remote stores from expert kernels, tree speculation. Method: `docs/notes/idle-attribution-2026-12-06.md` (only critical-path idle converts to step time). Reports: `benchmarks/reports/r69-*`, `r70-*`, `r71-*` to `r82-*`.

### Dec 4 comparison (superseded)

**Serving status after the Dec 4 comparison:** the benchmark harness stopped the candidate; no inference container is running. The previous Rust `latest` image reproduced Xid 31 on its 400k retrieval gate. A new stream-fenced slot-free candidate passed the two-GPU delayed-reader probe and 5/5 cold 400k needle retrievals; its six-client 400k run also completed with no Xid or request errors. Its long-context decode remained slower than vLLM, so it has not been promoted to `latest` or the production template. Async transient scratch remains disabled. [Full Rust vs vLLM comparison and follow-up](../../benchmarks/reports/full-native-vs-vllm-20261204.md) · [Prior lifetime fix](../../benchmarks/reports/xid-scratch-cache-20261204.md).

**Dec 4 full metric suite:** vLLM reference and native candidate were run sequentially on the same two GPUs, so small differences are directional rather than a clock-bracketed result. Cold rates use unique prompts; warm prefill is exact-repeat prefix-cache hits. Decode is aggregate short coding workload tok/s.

| Measure | Native Rust candidate | vLLM | Result |
|---|---:|---:|---|
| Cold prefill TTFT / rate, 60k | 4.70 s / 12,804 tok/s | 8.61 s / 6,976 tok/s | Rust faster |
| Cold prefill TTFT / rate, 196k | 15.65 s / 12,506 tok/s | 19.86 s / 9,856 tok/s | Rust faster |
| Cold prefill TTFT / rate, 505k | 47.03 s / 10,745 tok/s | 50.61 s / 9,977 tok/s | Rust faster |
| Warm exact-repeat TTFT, 60k / 196k / 505k | 0.042 / 0.071 / 0.168 s | 0.84 / 0.28 / 0.47 s | Rust faster; cache-hit path |
| First C1 decode wave, rate / first-token delay | 262.1 tok/s / 2.31 s | 189.8 tok/s / 0.28 s | Rust decode rate higher; first output slower; not fresh-process cold |
| Warm short decode, 1 / 4 / 6 clients | 295.7 / 504.0 / 493.5 tok/s | 240.9 / 448.6 / 487.1 tok/s | Rust faster by 23% / 12% / 1% |
| Six-client 400k prime | 210.1 s | 189.6 s | Rust slower |
| Six-client 400k decode, two waves | 153.6 / 117.6 tok/s | 193.1 / 188.3 tok/s | Rust slower; noisy sample |

### Round 67. Reserving space for MoE kernel scratch (2026-12-04 UTC)

On the same 828.24 MiB kernel-scratch allocation, GPU 2 had **1,031.25 MiB** free immediately afterward on Round 67, up from **439.25 MiB** on Round 66. The Round 67 preflight took 3.252 ms and included one drain of queued GPU work. A separate fresh boot with tracing disabled completed all **379 quality requests**, with minimum free memory of **421.25 / 491.25 MiB**. It matched the historical scores of 197/200 on GSM8K and 159/164 on HumanEval, and recovered the passphrase at all five tested depths at 400k tokens. [Round 67 report and measurements](../../benchmarks/reports/kernel-scratch-round67.md)

With identical seeded prefixes, the two Round 60 controls and the intervening Round 67 run delivered **207.1 / 215.0 / 214.7 tok/s** on long decode and **518.32 / 530.41 / 522.08 tok/s** on shared coding, in run order. All 60 outputs matched each control. Round 67 primed six cold 101k prompts in **47.57 s** after essays. It also served six simultaneous 403,994-token inputs in **201.72 s** and passed both held-out Go tests in the live Pi task.

### Round 66. Physical headroom for plain scratch (2026-12-04 UTC)

Round 66 completed the six captured Pi requests and the 68-request cold workload at 1 GiB of expert-cache headroom. Round 60 hit the memory guard with 69.25 MiB free on GPU 2 before its first timed cold decode. On matched warm prefixes, long-context throughput was **214.2 / 213.3 / 213.5 tok/s** and coding throughput over the shared output window was **526.09 / 523.57 / 522.57 tok/s**, in Round 60 / Round 66 / Round 60 order. All 60 candidate outputs matched each control. All six 403,994-token capacity requests completed, and the live Pi edit passed both held-out Go tests. The release stopped on the second 100k retrieval after quality scoring when GPU 2 reached **255.25 MiB**. Round 60 remains the production default. [Round 66 report and measurements](../../benchmarks/reports/plain-scratch-round66.md)

### Rounds 64–65. Short prefill tails and Pi scratch demand (2026-12-04 UTC)

With five cold peers, Round 64 grouped the last 64 input tokens from each prompt in a single turn. The warm edit’s longest visible pause was **1.321 s**, versus **1.318–1.319 s** on the deployed Round 60 scheduler. Last cold completion improved to **14.129 s** from **14.488–14.509 s**. Against the scheduler-disabled controls it cost 3.0102% and 2.9352%. The opening control missed the 3% gate by 1.40 ms. All 35 streams matched. Round 60 remains the default. [Scheduler comparison](../../benchmarks/reports/short-tails-round64.md)

Round 65 traced consecutive Pi tool calls on the production image. Three successful attention allocations on GPU 2 totaled **895 MiB** and left **153.25 MiB free** on the fifth request. With 16 GiB of expert headroom for diagnosis, the sixth request processed all 11,586 input tokens and completed. Its simultaneously live new plain buffers of at least 64 MiB reached **6,289.75 MiB on GPU 1 and 905 MiB on GPU 2**. The original run's 222 MiB reading occurred on GPU 1 during request six. Its sampling interval also covered request five. [Pi allocation trace](../../benchmarks/reports/pi-memory-round65.md)

### Round 60 production selection (2026-12-03)

The operator selected `ds4-flash-rs:tp2-round60-20261203` with `DS4_MIXED_PREFILL_TURNS=1` to shorten interruptions in the visible answer, accepting **5.09–5.67% longer time to last cold completion** with five simultaneous cold peers. The profile uses plain scratch, 1 GiB of expert headroom per GPU, an 80 GiB expert budget, allocation before eviction and six resident sessions.

The evidence is the 36-boot Round 59 one-peer noninferiority pass and the 18-boot Round 60 native SSE study. Round 60 reduced the median longest visible pause from about 3.88 to 1.31 seconds with three peers and from 6.45 to 1.32 seconds with five. The three-peer comparisons passed. All five-peer triplicates exceeded the measured 3% cold-completion allowance. The nine release-bracket boots and ten-boot candidate suite are outside the evidence for this decision. The quality and capacity results below are historical Round 43 measurements. Current production settings are recorded here. The decisions in older entries describe their own experiments.

Production and `ds4-flash-rs:latest` now use the selected image. Fresh checks through the authenticated native endpoint and LiteLLM both returned `4`, with one new engine admission per route, zero restarts and zero new GPU Xids. The separate live Pi control passed both held-out Go tests. The enabled run hit the 256 MiB guard at 222 MiB free on GPU 1 before any cold peer arrived or mixed turn ran. The Pi latency comparison remains incomplete. [Production profile and deployment receipt](../../benchmarks/reports/round60-production-profile.md) · [Live Pi results](../../benchmarks/reports/visible-pi-round60.md)

### DeepSeek V4.1 Flash Rust, round 43 (2026-12-02)

The Round 43 production checkpoint used **1 GiB of expert headroom per GPU**, ordinary scratch allocation, allocation before eviction, and stream-ordered expert slots. Its release image was `ds4-flash-rs:tp2-round43-20261202`. Both RTX PRO 6000 inference cards ran at 600 W.

| Six-client workload after two essays | Round 42, 2 GiB | Round 43 plain comparison, 1 GiB |
|---|---:|---:|
| Cold prime, six 101k prompts | 46.54 s | 46.59 s |
| Warm 101k decode, median of 3 waves | 206.6 tok/s | 224.0 tok/s |
| Cold prime, six 401k prompts | 199.10 s | 199.94 s |
| Warm 401k decode, median of 6 waves | 185.6 tok/s | 201.25 tok/s |

These are same-session runs at fixed seeds. The plain comparison used `5998097`. The final `95667ea` image added staging OOM recovery and passed a separate ten-boot release suite. It served six 101k prompts after essays, reached 505k on a single prompt, and recorded zero GPU faults. GSM8K scored 197/200 and HumanEval 159/164. Fresh coding runs reached 323.1 / 548.7 / 554.9 aggregate tok/s with 1 / 4 / 6 clients. All 44 measured edit answers and reasoning digests matched the round 42 control. [Release results](https://github.com/theogravity/white-whale/blob/checkpoint-2026-12-02-round43/benchmarks/results/decode/round43-release.json)

Always-async scratch passed its release suite. At 101k it favored a fresh server and slowed the burst after essays. Both experimental cold/plain–warm/async builds completed the six 401k waves, then faulted on the first short edit. The second hybrid saved 11.45 s over those warm waves and added 13.98 s to cold priming. Round 43 shipped with the qualified plain setting. [Experiment ledger](https://github.com/theogravity/white-whale/blob/checkpoint-2026-12-02-round43/benchmarks/experiment-ledger.md) · [Paired hybrid measurements](https://github.com/theogravity/white-whale/blob/checkpoint-2026-12-02-round43/benchmarks/results/decode/round43-hybrid.json)

#### Experimental cold-prefix results, rounds 48–49

On the two 600 W inference GPUs with 4 GiB expert headroom, three concurrent Pi requests shared a cold 49,152-token checkpoint. With immediate native admission before and after the trial, their median whole wave took 16.145 and 16.246 s. With native prefix waiting it took 8.293 s. Median first output fell from 14.752 / 14.874 s to 7.280 s. All 36 completed responses per boot and all 114 persisted target and draft files matched across the three boots. Median warm first output was 199 / 214 / 196 ms in before / enabled / after order.

The experimental image also repaired CUDA stream ordering and cleanup. The earlier virtual-read fault did not recur in the monitored trials. The full Pi benchmark hit the 256 MiB free-memory guard with waiting disabled at 1 GiB headroom and with waiting enabled at 4 GiB. Both 4 GiB disabled shared cohorts finished, in 162.92 and 190.12 s. The enabled shared-reference cohort has no measured time to complete all tasks. Round 43 remains the production checkpoint. The engine checkout records the per-request results in `benchmarks/reports/native-prefix-wait-round49.md` and the original fault evidence in `benchmarks/reports/peer-lifetime-round48.md`.

#### Experimental scratch recovery, round 50

In an exact-input replay of 21 ordinary Pi requests, raising the plain scratch recovery margin from 64 to 512 MiB increased the lowest free memory after a synchronized retry on host GPU 1 from 87.25 / 71.25 MiB in the bracketing controls to 533.25 MiB. On the 512 MiB arm, a new 896 MiB allocation succeeded on its first attempt and left 111.25 MiB free. On a separate 24-request shared-reference fixture, the 512 MiB arm reached 521.25 MiB after synchronized retry, but a successful 1,504 MiB first allocation left 17.25 MiB free. All 135 replay responses matched between arms on their respective fixtures. The 4 GiB expert-cache headroom was fixed throughout. Round 43 remains the production checkpoint. The engine checkout records the allocation trace and the independent shared-reference replay in `benchmarks/reports/scratch-margin-round50.md`.

#### Experimental preflight for large scratch allocations, round 51

With 4 GiB expert headroom and a 512 MiB scratch reserve, checking physical free memory before large plain scratch allocations raised the minimum after a traced large first allocation on host GPU 1 to 517.25 MiB for ordinary edits and 513.25 MiB for shared-reference edits. The first disabled controls reached 79.25 and 109.25 MiB. The final ordinary control stopped when the sampler read 244 MiB free. All 45 enabled replay responses matched their first controls. Six-client warm coding decode measured 520.0 / 528.6 tok/s off / on, with matching output. Six ~101k clients completed after two essays in both runs. The stopped control had no third throughput measurement. Both live Pi cohorts finished (55 model requests, zero GPU faults). Each passed two of three held-out coding tasks. Round 43 remains the production checkpoint. The engine checkout records the trials in `benchmarks/reports/scratch-preflight-round51.md`.

#### Cold shared-prefix and expert headroom, round 52 (2026-12-03)

With 2 GiB of expert-cache headroom per GPU, bounded prefix waiting reduced median time to first output for three simultaneous requests sharing a cold prefix from 23.62 / 23.66 s in the two controls to **8.22 s**. All 24 enabled replay responses matched the source. The last request finished at 177.2 s in every arm under the recorded arrival schedule. A fresh live shared-reference Pi session completed 27/27 streams and passed all three held-out coding tasks in 163.50 s.

The live ordinary Pi session bypassed prefix waiting on all 14 admissions. Its watchdog stopped the run at **128 MiB free on host GPU 1** with 11 streams complete. Both live sessions encountered recoverable first-allocation failures on buffers smaller than the 256 MiB scratch preflight cutoff. The previous 21-request ordinary replay passed at the same settings. The engine checkout records the per-request evidence in `benchmarks/reports/checkpoint-qualification-round52.md`.

Six fresh trace-off boots used the same two essays, six concurrent ~101k prompts, three decode waves and seven warm coding waves. The table gives the median aggregate decode rate and the median shared-window rate for the six measured coding waves.

| Configuration in run order | Six-client long decode (tok/s) | Six-client warm edits (tok/s) |
|---|---:|---:|
| Round 43 control (1 GiB) | 223.3 | 536.5 |
| Candidate (2 GiB) | 217.0 | 527.1 |
| Candidate (4 GiB) | 203.5 | 515.7 |
| Round 43 control (1 GiB) | 224.5 | 530.3 |
| Candidate (3 GiB) | 211.9 | 523.7 |
| Round 43 control (1 GiB) | 223.7 | 529.5 |

All six runs produced matching outputs and primed the six long contexts in 46.36–46.52 s. Round 43 remains the default. The 2 GiB candidate hit the live memory guard, and 3 / 4 GiB reduced long-context decode by 5.3–5.6% / 8.9–9.4% against their bracketing controls. The full release suite was deferred. The engine checkout records the measurements in `benchmarks/results/agents/round52-checkpoint-qualification.json`.

#### Saved prefix checkpoints across tool turns, round 53 (2026-12-03)

An offline audit of the round 52 Pi sessions found longer exact prefix checkpoints already on disk before 8 of 11 completed ordinary requests and 24 of 27 completed shared-reference requests. The target and drafter snapshots covered an additional 21,056 of the 34,378 input rows actually prefilled on ordinary requests (61.2%), and 180,480 of 279,874 on shared-reference requests (64.5%). The engine had looked only at checkpoint positions derived from the new prompt length. These are potential row savings on the recorded requests. Round 54 below measured latency and output parity in live replays. Round 43 remains the default. The engine checkout records each request in `benchmarks/results/agents/round53-prefix-discovery.json`.

#### Live tool-return checkpoint lookup, round 54 (2026-12-03)

| Median time to first output on returning Pi turns | Discovery off | Discovery on | Discovery off again |
|---|---:|---:|---:|
| Ordinary edits (11 returns) | 1.277 s | **0.716 s** | 1.229 s |
| Shared-reference edits (24 returns) | 1.722 s | **0.707 s** | 1.726 s |

All six fresh boots used the same experimental image and 4 GiB expert headroom. The ordinary controls matched on all 14 responses. Five responses had different tool calls with discovery. On the shared-reference workload, the controls agreed on 25 of 27 responses. Discovery changed 23 of those 25, including ten with different tools or arguments. All 36 unrelated cold probes missed and reproduced their outputs. Round 43 remains the default. The separate engine checkout contains the investigation in `benchmarks/reports/prefix-discovery-round54.md` and measurements in `benchmarks/results/agents/round54-prefix-discovery.json`.

#### Round 55. Why cold-prefix discovery changed a tool call

On a frozen two-turn exchange, a cold continuation generated 104 tokens and issued a direct file read. An in-memory split restored zero tokens and reproduced all 110 tokens and score vectors of the restored split, including its alternate shell action. Matching the original cold matrix dimensions in just two layer 2 compressor projections recovered all 104 cold output tokens. All 104 full target score vectors still differed, and the test used the recorded future prompt length. These instrumented runs diagnose the Round 54 latency experiment. Round 43 remains the default. The separate engine checkout records the measurements in `benchmarks/reports/prefill-parity-round55.md`.

#### Round 56. Lowering the scratch preflight cutoff

At 2 GiB of expert headroom, checking plain scratch allocations from 64 MiB eliminated the observed first-allocation OOMs in both frozen comparisons. The two live cohorts recorded zero initial OOMs, and all six held-out edits passed. The fresh six-client trace-off comparison measured **224.8 / 219.4 / 226.4 tok/s** for long-context decode and **535.38 / 531.55 / 530.31 tok/s** for warm editing (shared rate) in Round 43 / candidate / Round 43 order. All 68 output receipts matched. The candidate's long decode was 2.40% and 3.09% below the controls. The 2 GiB profile missed the 3% gate, so Round 43 stays the default. The engine checkout records the results in `benchmarks/reports/scratch-threshold-round56.md`.

#### Round 56 follow-up. Expert headroom at 1.5 GiB

At a fixed 64 MiB scratch cutoff, all six fresh 2 GiB / 1.5 GiB / 2 GiB trials completed with zero allocation failures or retries. The 1.5 GiB run matched both controls on all 14 ordinary responses. On shared-reference it matched at least one fresh control on 26 of 27 complete responses. The remaining request reproduced the 79-token original live capture, while both fresh controls used 84 tokens. Only reasoning and completion length differed. The tool action was identical. Throughput testing was conditional on full-response parity, so there is no 1.5 GiB speed result. The engine checkout records the per-request comparisons in `benchmarks/reports/scratch-headroom-round56b.md`.

#### Round 57. Streaming stalls on the released scheduler

Across 12 fresh Round 43 boots, the median longest pause on a warm edit was **0.099 / 1.315 / 3.870 / 6.439 seconds** with zero / one / three / five simultaneous cold prompts. Each cold input was 24,640 tokens. The stream-wide p95 stayed near 25 ms at every level, and all nine loaded waves reached the requested concurrency. The engine checkout records admission timing, individual cold request latency and output fingerprints in `benchmarks/reports/stream-gaps-round57.md`.

#### Round 58. Interleaving decode with competing cold prefills

Six same-image comparisons reduced the median maximum pause for an already-streaming edit from **3.87 to 1.31 seconds** with three simultaneous cold prompts and from **6.44 to 1.31 seconds** with five. At five prompts, median worst cold TTFT was 13.308 / 13.654 / 13.318 seconds and median whole-wave time was 18.418 / 18.406 / 18.420 seconds in disabled / enabled / disabled order. All 153 selected stream observations matched. Eleven of twelve triplicates passed. A retrospective of the saved streams placed every loaded run’s longest pause during reasoning. With five cold prompts, median time to first visible answer text was 17.080 / 17.066 / 17.084 seconds. In the remaining one-peer comparison, the warm stream delivered 37 / 35 / 35 deltas in the common 2.968-second window and missed the 3% floor against the first control. In six fresh boots on that fixture, three of four enabled/disabled rate comparisons were equal and one was 35/37. Full-stream decode ranged from 192.76 to 193.30 tok/s. The calibration was inconclusive. Round 58 missed its original rate floor, so the decision at that time retained Round 43. The engine checkout records both experiments and the separately excluded GPU-ownership incident in `benchmarks/reports/mixed-prefill-round58.md`.

#### Round 59. One-peer scheduler cost

The frozen one-cold-peer fixture completed 12 alternating triplicates on 36 fresh boots (18 disabled, 18 enabled). The enabled / disabled warm-stream rate ratio had geometric mean **0.997719** and one-sided 95% lower bound **0.976262** against the 0.970000 floor. The earlier and later pooled ratios were 1.000000 / 0.995349. Every prespecified gate passed. All 108 stream fingerprints matched. Both intervention counters stayed at zero. Round 58’s original 37 / 35 / 35 miss and inconclusive six-boot calibration remain historical results. Round 59 cleared the one-peer prerequisite for the separate release qualification. At that point the qualified default was Round 43.

Enabled cold-prime decode changed by +0.36% and +0.14% in the earlier and later pairs. Enabled cold TTFT averaged 2.777–2.779 s across the two series, and the longest warm-stream gap averaged 1.311–1.312 s. The engine checkout records the method and timings in `benchmarks/reports/one-peer-round59.md`.

#### Round 60. Visible-answer stalls under cold prefill

Across 18 fresh native SSE boots, the median longest visible pause was **3.874 / 1.314 / 3.884 s** with three peers and **6.446 / 1.317 / 6.447 s** with five, in off / on / off order. These values held through both last cold first output and last cold completion. Every window had full coverage and all 108 streams matched. All three three-peer triplicates passed. At five peers, the worst cold TTFT was 13.336 / 13.752 / 13.326 s, and last cold completion took 13.707 / 14.435 / 13.701 s from the warm stream’s trigger. Last cold completion exceeded the 3% allowance against both controls in all three five-peer triplicates, with increases of 5.09–5.67%. Fixtures 3 and 6 also exceeded the allowance for worst cold TTFT and for the time from the trigger to the last cold first output. The native diagnostic rejected the five-peer timing cost under its prespecified rule. The operator’s later production selection above accepts that measured cost. Round 59’s one-peer pass stands.

In six graded Pi coding sessions, all 44 intermediate turns emitted tool calls with no visible answer text. The six final replies emitted 138–292 visible updates each. Replaying all 50 captured responses through Pi 1.4.0 reproduced all 1,136 visible and 39,966 reasoning updates. In all six final replies, the provider delivered visible update 32 before the replay server sent update 33. This CPU replay validated the arrival trigger at the provider boundary. The engine checkout contains the native timings, per-task Pi fixture counts and methods in `benchmarks/reports/visible-answer-round60.md`.

#### Round 61. Scratch-buffer ordering

The engine's native lifetime helper passed six host-side traces covering both allocation owners, partial submissions and cached reuse. The checker detected all four missing waits injected into copies of those traces. This was a CPU ordering test. GPU performance and the historical fault remain open. The engine checkout records the scope and reproducible command in `benchmarks/reports/scratch-lifetime-round61.md`.

#### Round 62. Cold-prefix numerical parity

Across 800 common layer 2 compressed pairs, padding the two Round 55 projections moved the first differing value pair from 25 to 112. The padded producer still differed from cold in 417 packed value records. Both restored runs also differed from cold in 44 of 127 saved layer 1 window rows. These are comparisons of archived checkpoints. The engine checkout records the full counts in `benchmarks/reports/cold-prefix-rows-round62.md`.

