# White Whale vs vLLM — DeepSeek V4.1 Flash on two RTX PRO 6000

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
| Caveat | vLLM's run V2 had its Engram tables 40–43 % in the page cache (V1 71–73 %), and its prefill rows are 18–29 % slower than V1's; prefill rows also show the Δ against V1 ([page cache](#vllm-prefill-and-the-page-cache)) |
| [Drafters](docs/glossary.md#drafter) | on for both engines, as served (White Whale: the released [DSpark](docs/glossary.md#dspark) head, solo width 6; vLLM: DSpark k = 5) |
| Records | [session record](benchmarks/reports/final-native-vs-vllm-20261220.md) · [raw data](benchmarks/results/agents/session-cmp-20261220/cmp/) · [older numbers](docs/notes/benchmark-history.md) (session cmp-1214 of 2026-12-15 and earlier) |
| Production and release now | **Production `white-whale:c346924`** since 2026-12-21: v1.4.0 (`522d84e`) plus decode-KV reuse ([Since the comparison: decode-KV reuse](#since-the-comparison-decode-kv-reuse)). The tables below are the 2026-12-20 comparison on `3688164`; v1.4.0's own numbers: [Since the comparison: v1.4.0](#since-the-comparison-v140) |
| Decode matrix | C1–C6 at five context sizes, measured 2026-12-16 in session decode-matrix on `white-whale:413f851`: [Decode by concurrency and context](#decode-by-concurrency-and-context) |

**Summary of the comparison.** White Whale is faster on every decode row, on warm repeats and cached-context
restores, on user turns and on the second cold six-prompt wave. Cold single prompts were level with vLLM. vLLM was
faster on the six-client cold prime and the essays' cold prime (where White Whale had regressed ~25 % since
2026-12-15), on planning decode at seed 20261210 and at C3, on six cold edits sharing a prefix, and on the first client
of a six-prompt burst. On v1.4.0 cold single prompts are level with or faster than vLLM's comparison numbers, and the
six-client cold primes are faster ([Since the comparison: v1.4.0](#since-the-comparison-v140); vLLM not re-run).

- Decode: [C1](docs/glossary.md#c1-c6) 404k +10.3 %, C6 404k +37.8 %; 25.6k edits +56 % / +53 %; short coding decode
  +33 % to +66 %; 400k essays +53 % (second pass) and +113 % (first pass).
- Cold single prompts 60k / 196k / 505k against vLLM's run V1: +5.8 % / −0.2 % / −5.4 % [TTFT](docs/glossary.md#ttft)
  (14.6k / 15.2k / 14.9k against 15.4k / 15.2k / 14.1k tok/s).
- Exact repeats 47–73 % faster; restoring six cached ~401k contexts 0.84 against 1.38 s; user turns 0.199 against
  0.249 s.
- Six-client 404k [prime](docs/glossary.md#prime): last first token 225.8 s against vLLM's 195.1 s (V1) / 235.0 s (V2).
- Quality equal within two items of 364 (GSM8K-200 99.0 against 98.5 %, HumanEval-164 98.2 against 97.6 %); image
  input 4/4 on both.

vLLM won on these in the comparison ([details and what still holds on v1.4.0](#where-vllm-still-wins)):

- six-client cold prefill of prose: the prime (195.1 s in V1 against 225.8 s) and the essays' cold prime (170.1 s in
  V1 against 227.1 s) ([regression](#six-client-cold-prefill-regressed), fixed in v1.4.0);
- planning decode: T = 1 seed 20261210 −6.0 %, C3 aggregate −19.1 % (T = 0 and seed 1000 are level);
- six cold 25.6k edits sharing a prefix: 2.42 against 2.94 s;
- the first client of the six-prompt burst: 45.3 against 225.7 s: prompt order, not prefill speed
  ([below](#six-client-prime-first-client-against-last-first-token)).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's outputs were identical across runs and
to session cmp-1214's on every hashed fixture. Neither engine faulted: [Xid](docs/glossary.md#xid) 0 before and after.

## Since the comparison: decode-KV reuse

Production since 2026-12-21: `white-whale:c346924`, v1.4.0 plus `WW_PREFIX_OWN_OUTPUT_KV=1` (the next turn restores the KV
the decode wrote for the engine's previous answer, as vLLM does; [CHANGELOG](CHANGELOG.md#unreleased)).

**Method: harness bracket, vLLM not re-run.** One cold boot per arm with production's settings, controls C1 and C2
around the arm, planning set C3 T = 1 at seed bases 1000 and 20261210, CPU cap 225 W, stock GPU clocks
([session reuse-decode-kv](benchmarks/reports/reuse-decode-kv-20261220.md)). Not the comparison driver.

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

## Since the comparison: v1.4.0

Release v1.4.0 is `white-whale:522d84e`, production since 2026-12-20 ([CHANGELOG](CHANGELOG.md#v140)). On top of the
compared image `3688164` it brings:

- the six-client prime fix inside `WW_PROMPT_SYNC_DIET` (`2b0892a`, [session prime-regression](benchmarks/reports/prime-regression-20261220.md));
- `WW_DEFER_CHECKPOINT_DECODER=1` (`5f06f3b`, [session request-fixed-cost](benchmarks/reports/request-fixed-cost-20261220.md));
- `WW_Q_EPILOGUE_BF16=1` (`522d84e`, [session prompt-small-levers](benchmarks/reports/prompt-small-levers-20261220.md)).

**Method.** vLLM was not re-run: its column is the comparison's run V1, the like-for-like run
([page cache](#vllm-prefill-and-the-page-cache)). White Whale's numbers come from harness brackets on 2026-12-20, not
from the comparison driver:

- one cold boot per arm with production's settings, an empty prefix tier, CPU cap 225 W, stock GPU clocks;
- the comparison's fixtures and seeds: `tools/cold_prefill.py` seeds 602041 / 5817 (60,050 / 60,165 prompt tokens)
  and 602042 / 5818 (195,738 / 195,668), the six-client 404k prime, the 400k essays (`long_ctx.sh WORDS=127000`);
- each arm beside same-session controls; every output hash equal to the comparison's.

Prefill rate = prompt tokens ÷ TTFT, the mean over the two seeds, as in the comparison.

### Cold single prompts

| Run (2026-12-20) | Settings | 60k TTFT s (tok/s) | 196k TTFT s (tok/s) | 505k TTFT s (tok/s) | Source |
|---|---|---:|---:|---:|---|
| Comparison, White Whale mean | `3688164` | 4.12 (14,604) | 12.85 (15,230) | 33.82 (14,938) | [Prefill](#prefill) |
| Comparison, vLLM V1 | — | 3.89 (15,446) | 12.87 (15,202) | 35.75 (14,130) | [Prefill](#prefill) |
| Deferred decoder, arm X | the `5f06f3b` settings (branch image `9cf33cb`) | 3.84 (15,643) | 12.40 (15,781) | 33.77 (14,953) | [request-fixed-cost §4](benchmarks/reports/request-fixed-cost-20261220.md#4-cold-bracket-c1--x--c2-11081116) |
| Deferred decoder, re-qualification RX | `5f06f3b` | 3.83 (15,684) | 12.37 (15,824) | — | [request-fixed-cost §9](benchmarks/reports/request-fixed-cost-20261220.md#9-promotion-2026-12-20-1238--1310-pst) |
| `wq_b` epilogue, arm X1 | v1.4.0 (`522d84e`) | 3.76 (15,978) | 12.20 (16,040) | — | [prompt-small-levers §4](benchmarks/reports/prompt-small-levers-20261220.md#4-cold-ttft-steps-c1--c2) |
| F5 confirmation, arm X1 | v1.4.0 | 3.94 (15,294) | 12.26 (15,960) | — | [prompt-small-levers §8.2](benchmarks/reports/prompt-small-levers-20261220.md#82-cold-ttft-c--x--c--x--c-f5-only) |
| F5 confirmation, arm X2 | v1.4.0 | 3.78 (15,919) | 12.18 (16,073) | — | same |

- **Against vLLM V1, prefill rate:** v1.4.0 −1.0 to +3.4 % at 60k and +5.0 to +5.7 % at 196k (three arms); the
  `5f06f3b` settings +5.8 % at 505k (one sample; 505k not measured on v1.4.0).
- **60k spread:** seed 602041, the first timed prompt of each boot, is bimodal across boots (3.79 or 4.07–4.21 s); the
  F5 confirmation's X1 drew the slow mode.
- **Moved work.** Part of the deferred decoder's TTFT gain is moved past the first token
  ([request-fixed-cost §8.1](benchmarks/reports/request-fixed-cost-20261220.md#81-whole-requests-on-identical-text-part-a-cold-boots-lc1--lx--lc2)):

  | Size (generated tokens) | First token | Token 2 | Whole request |
  |---|---:|---:|---:|
  | 60k (512) | −4.7 to −5.1 % | −0.9 to −1.1 % | −0.5 to −1.1 % |
  | 196k (2,048) | −2.4 to −2.7 % | −0.1 to −0.5 % | −0.1 to −0.5 % |

  Against the same-session controls, identical text. Only a request alone in its step defers; six-client primes and
  C6 waves never do.

### Six-client cold prefill

| Measure | v1.4.0 line | Comparison, White Whale | Comparison, vLLM V1 | Δ against V1 | Source |
|---|---:|---:|---:|---:|---|
| Six-client 404k prime, last first token (s) | **158.6 / 158.7** (`2b0892a`); **157.0** (v1.4.0) | 225.8 | 195.1 | −18.7 / −19.5 % | [prime-regression §3](benchmarks/reports/prime-regression-20261220.md#3-fixes-steps-bd), [raw](benchmarks/results/agents/prime-regression-20261220/table-all.md); [prompt-small-levers §8.3](benchmarks/reports/prompt-small-levers-20261220.md#83-prime-and-decode-one-boot-each), [raw](benchmarks/results/agents/prompt-small-levers-20261220/bracket-confirm/XPF/prime.jsonl) |
| The same, harness prime wall (s) | 160.2 / 160.2 (`2b0892a`); 158.8 (v1.4.0) | — | — | — | same |
| 400k essays, cold prime of six ~401k (s) | **159.4** (`2b0892a`) | 227.1 | 170.1 | −6.3 % | [prime-regression §7](benchmarks/reports/prime-regression-20261220.md#7-addendum-2026-12-20-0800--0827-pst-qualification-against-production) |

- The prime wall is the harness's time for the whole prime request (≥ the last first token); the comparison's
  measure is the last first token.
- The essays were not re-run on `5f06f3b` or `522d84e`. `WW_Q_EPILOGUE_BF16` allocates nothing, and the deferred
  decoder does not defer when six prompts share a step.
- The v1.4.0 prime is one boot (XPF); its control boot on the same image with `WW_Q_EPILOGUE_BF16=0` took 162.1 s wall.

### Decode

Flat. Two-boot F5 follow-up on `522d84e`, harness `warm_bracket.sh` after a cold six-client prime
([prompt-small-levers §9](benchmarks/reports/prompt-small-levers-20261220.md#9-addendum-2026-12-20-1719--1753-pst-decode-vram-floor-and-the-verdict-under-the-projects-keep-rule)):

| Boots | C1 404k tok/s | C6 404k tok/s |
|---|---:|---:|
| v1.4.0 (DX1 / DX2) | 316.1 / 317.3 | 583.0 / 585.7 |
| Controls, `WW_Q_EPILOGUE_BF16=0` (DC1 / DC2) | 305.9 / 316.0 | 581.8 / 586.3 |

- The harness's C6 window differs from the comparison driver's, so compare these rows with their controls, not with
  the [Decode](#decode) table (592.1 tok/s there).
- Earlier guards agree: warm C1 404k flat with the deferred decoder (17.25 against 17.10–17.28 ms per step), C1 / C6 /
  25k flat with the prime fix.

## Decode by concurrency and context

Aggregate and per-client decode throughput at C1–C6 and five context sizes, measured 2026-12-16 in session
decode-matrix, a separate session before the five prompt-path flags of 2026-12-19
([session record](benchmarks/reports/decode-matrix-20261216.md), [raw data](benchmarks/results/agents/session-decode-matrix-20261216/)).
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

- vLLM is slower at C5 than at C4 in every context and run ([below](#vllm-at-c5)).
- White Whale's aggregate stops growing after C5 (C6 within −4 to +1 % of C5 from ~25k up).
- White Whale's outputs were identical across its two runs (315 of 315 rows); run-to-run spread ≤ 2.3 % for White
  Whale, ≤ 11.2 % (mean 3.9 %) for vLLM.
- No fault: Xid 0 before and after every boot.

### Aggregate decode tok/s, White Whale / vLLM

| Context (prompt tokens per client) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | **419** / 278 | **596** / 419 | **722** / 531 | **786** / 606 | **847** / 426 | **896** / 702 |
| ~25k (25,629) | **450** / 276 | **618** / 422 | **729** / 506 | **815** / 578 | **874** / 405 | **863** / 642 |
| ~32k (32,807) | **602** / 276 | **634** / 412 | **682** / 478 | **752** / 557 | **806** / 392 | **811** / 648 |
| ~128k (131,129) | **457** / 261 | **524** / 380 | **633** / 466 | **706** / 519 | **761** / 370 | **730** / 572 |
| ~400k (399,929) | **424** / 265 | **496** / 341 | **594** / 437 | **663** / 460 | **689** / 331 | **682** / 507 |

Bold marks the leading engine per row; rows where the engines are within 2 % are not bolded.

### Aggregate decode tok/s per run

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

### Per-client decode tok/s

Mean over the clients of a cell and its two measured waves. The slowest client of each wave is in the
[session record](benchmarks/reports/decode-matrix-20261216.md#slowest-client-per-wave).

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

### Notes on the matrix

<a id="vllm-at-c5"></a>**vLLM at C5.**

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
  ([below](#vllm-prefill-and-the-page-cache)). vLLM's decode reads the rows it misses from NVMe every step; how much a warm
  cache would add was not measured.
- **Content, not context, moves the single-client cells:** each cell times two edit tasks, and the edited function
  differs per context; White Whale's two 25k tasks ran at 534 and 366 tok/s. The 32k C1 cell's two tasks happen to suit
  its drafters.
- **Run V1 replaced:** one vLLM reply in V1's ~400k C6 warm-up wave failed the fixture's requested-function check, which
  then dropped the cell; the check is now recorded instead of enforced, and V1b replaced V1. V1's other 29 cells lie
  within −6.8 to +5.0 % of the V1b / V2 mean.

## Results

Session cmp-20261220 (2026-12-20), as in the header table. Rates are aggregate tokens/s.

### Prefill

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
  cmp-1214's vLLM within 1 % ([below](#vllm-prefill-and-the-page-cache)). The V1 column is the like-for-like
  comparison.
- White Whale's single cold prompts are 10–15 % faster than on 2026-12-15, from the five prompt-path flags promoted on
  2026-12-19 ([How the engine got here](#how-the-engine-got-here)).
- White Whale's cold rows on v1.4.0: [Since the comparison: v1.4.0](#since-the-comparison-v140).

### Six-client cold prefill regressed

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
  ([report](benchmarks/reports/final-native-vs-vllm-20261220.md#six-client-cold-prefill-regressed)).
- **Fixed** in `white-whale:2b0892a` (2026-12-20, part of v1.4.0): diet chunks keep the pooled transients
  ([session prime-regression](benchmarks/reports/prime-regression-20261220.md)); the numbers after the fix:
  [Since the comparison: v1.4.0](#since-the-comparison-v140).

### Time to first token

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

### Six-client prime: first client against last first token

The six-client 404k cold prime shows White Whale's first client at 225.7 s against vLLM's 45.3 s. **The first-client
gap is a scheduling choice, not prefill speed**; the last first token is the prefill measure, and there vLLM V1 is
faster this time ([above](#six-client-cold-prefill-regressed)).

| Engine | Prompt order | First / mean / last first token (s) |
|---|---|---|
| White Whale (production) | round robin (`WW_PROMPT_ORDER=rr`): every step advances all six prompts together | 225.7 / 225.7 / 225.8 |
| vLLM | roughly one prompt at a time | 45.3 / 131.1 / 215.1 (V1 195.1, V2 235.0 last) |

- White Whale has an arrival-order mode, `WW_PROMPT_ORDER=arrival:short=32768` (runtime-switchable through
  `/admin/flags`, [CONFIGURATION.md](CONFIGURATION.md)). Measured on this fixture (1017 pack):

  | Session | Order and eviction | First / mean / last first token (s) | First warm C6 wave after the prime | Agent turns |
  |---|---|---|---|---|
  | [W](benchmarks/reports/session-w-20261213.md) | arrival + `WW_PREFIX_EVICT=burst` | 30.9 / 107.0 / 183.0 (round robin 180.0 / 180.7 / 180.9) | −3.9 % | — |
  | [X](benchmarks/reports/session-x-20261213.md) | arrival + `chain` | 31.9 / 108.7 / 186.4 | −1.9 % | closed-loop user-turn median +0.6 / +0.7 s |

  Outputs were identical. Not promoted, because of the slower first warm wave and the slower user turns.
- Prefix-tier eviction has changed since (`chain` promoted in session X, queue pins in session AC), so the trade-off
  may differ now; a re-measurement is an open item ([ledger](benchmarks/experiment-ledger.md#open-items-2026-12-09)).
- Six agents starting cold at the same instant is rare in use; the common case is one cold prompt while others decode.

### Decode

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

### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 315–338 tok/s against 592 for six-client coding (the essay fixture
  differs in prompts, context and output length, so the ratio is not the drafter alone).
- The per-class acceptance figures in the table were measured on the 1017 pack (code-tuned drafter head); on 1214 the
  released head lands 5.49 tokens per C1 404k coding step against the code head's 6.10 (session cmp-1214).
- Loosening the [confidence gate](docs/glossary.md#confidence-gate) does not fix prose
  ([ledger](benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). At ~400k ×6 essays, against
  gate 0.4/0.1:
  - gate 0.2/0.1 lost 8 %;
  - gate 0.1/0 lost 33 %.
- The released drafter head is no better on prose (+0.01–0.02 tokens).
- The drafter attends to a 128-position window of target features (study §2).
- The 2026-12-09 live probes and the 2026-12-10 think-style runs are in the [benchmark history](docs/notes/benchmark-history.md#throughput-by-content-class).

### Planning set: White Whale vs vLLM (same drafter)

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

### Run-to-run spread

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | every decode and cold-prefill row | ≤ 0.6 % |
| White Whale | planning and default sets, agent turns, warm repeats 196k / 505k | ≤ 3.1 % |
| White Whale | boot / essays restore / 60k warm repeat (0.100 against 0.082 s) / 25.6k C6 median first token | 18.4 / 6.0 / 19.8 / 19.6 % |
| vLLM | C1, C6, 25.6k C6, short C4 / C6, essays pass 1 decode | ≤ 2.6 % |
| vLLM | 25.6k C1, short C1, essays pass 2, planning and default sets | 0.2–6.5 % |
| vLLM | prefill-dominated rows (cold prompts, prime, second wave, essays prime, 400k needles) | 18.5–29.4 % (V2's page cache) |

## vLLM prefill and the page cache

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
  the likely cause, not proven ([report](benchmarks/reports/final-native-vs-vllm-20261220.md#vllm-and-the-engram-page-cache)).
- V1 (73 % resident) reproduces session cmp-1214's vLLM prefill (64–75 % resident) within 1 %; the prefill table's
  "against V1" column is the like-for-like comparison.
- The vLLM stack's own repository measured 38.3–39.0 s at 505k with the page cache dropped before boot at 225 W, so
  the cache matters less than V2 suggests when the host is otherwise idle; V2's 47.2 s is outside that range.

## Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness**, N1 = N2 = session cmp-1214 on every hashed fixture: prime 6/6 = reference, C6 404k
  18/18 and C1 3/3 = `A1_TURN1`, 25k C6 2/2 = `REF25`, single prompts, warm repeats, short decode, essays, the 100k
  (`NEEDLE_REF`) and 400k needles, planning and default sets at T = 0 and T = 1.
- **vLLM:** prime, 100k and 400k needles, essay primes and the cold set-a prompts identical across runs; most decode
  fixtures, the set-b prompts and the T = 0 app sets differed between runs.

## Quality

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

## Where vLLM still wins

The comparison's rows, with what holds on v1.4.0. vLLM was not re-run after the comparison.

**No longer vLLM wins on v1.4.0** ([Since the comparison: v1.4.0](#since-the-comparison-v140)):

- **Cold single prompts.** In the comparison vLLM V1 led at 60k (TTFT +5.8 %), the engines were level at 196k
  (−0.2 %) and White Whale led at 505k (−5.4 %). v1.4.0's prefill rate against V1: 60k −1.0 to +3.4 %, 196k +5.0 to
  +5.7 %; 505k +5.8 % on the `5f06f3b` settings. Part of the 60k gain is moved to token 2.
- **Six-client cold prefill of prose.** In the comparison vLLM V1 led the prime's last first token (195.1 against
  225.8 s) and the essays' cold prime (170.1 against 227.1 s), from a White Whale memory regression
  ([above](#six-client-cold-prefill-regressed)). After the fix: prime 157.0–158.7 s, essays 159.4 s.

**Still vLLM wins:**

1. **Planning decode at ~40–55k context** (T = 1 seed 20261210 −6.0 %, C3 aggregate −19.1 %; T = 0 −0.8 % and seed
   1000 −0.6 % are level; [FINDINGS.md §6](FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - vLLM verifies 5 drafts per step; White Whale's gate cuts its chains near 3.
   - The v1.4.0 changes are on the prompt path; planning was not re-compared with vLLM.
2. **Six cold 25.6k edits sharing a prefix** (2.42 against 2.94 s; White Whale 2.68 s on 2026-12-15). Not re-measured
   on v1.4.0.
3. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 45.3 s against 225.7 s in the
   comparison (156.2 s on v1.4.0, one boot, where all six first tokens still arrive together).
   - A prompt-order choice ([above](#six-client-prime-first-client-against-last-first-token)); arrival order was
     measured in sessions W and X and not promoted; a re-measurement on the current eviction is open.
4. **C6 404k tokens per step** (4.87 against 4.29 per sequence); White Whale's shorter step still decodes 38 % faster.

Tool-turn TTFT, which vLLM led on 2026-12-15 (0.174 against 0.191 s), is level now (0.178 against 0.175 s).

## Method

- **White Whale:** `white-whale:3688164` (`sha256:dd0247d06552`, revision `3688164e`), booted by the harness with the
  224 `WW_*` values of the running production container as boot arguments (the five prompt-path flags among them).
  On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](docs/glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged, except `WW_DEFAULT_MAX_TOKENS` (65536, the
  rotation tool's value; the production container of that morning had it empty). Every fixture sends its own limit.
- **vLLM:** the stack's `compose/docker-compose.yml` (sha256 `774ae611f18d34e7`, unchanged since `03ce658b`), image
  `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`):
  - [TP2](docs/glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV (2.77M-token pool);
  - DSpark k = 5, CPU decode experts, NVMe Engram, host-expert plan `plan-1214-agent30-c512.json`;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run (an override of `DSV41_LMCACHE_DIR` only),
    deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock, max SM 3,090 MHz; peak 511–553 W, ≤ 54 °C; median busy SM clock
    2,790 MHz White Whale, 2,835–2,842 MHz vLLM);
  - GPU 0 running Elephant-1 and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session;
  - CPU socket power cap 225 W (225000000 µW in `/sys/class/hwmon/hwmon5/power1_cap` before every run).
- **Run sequence:** [`final.sh`](benchmarks/results/agents/session-cmp-20261220/cmp/final.sh) (session cmp-1214's,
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

## Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after (four boots) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 64 / 74 lines, all recovered (`exhausted=0`), during cold prefill (known since r70) |
| White Whale pooled-scratch recoveries | 10,548 / 11,275 lines, all recovered, ~85 % in the two six-client cold prefills (2026-12-15: 274 / 370) |
| `/home` free | lowest 828 GiB |

## How the engine got here

White Whale's C1 and C6 decode rates rose in three stages. Each change was A/B-gated with bit-identical outputs.

| Stage | Where it stood |
|---|---|
| Start: the r68c image, 2026-12-05/06 (the ledger's first C1 404k measurements) | about 220 tok/s (C1), 276–303 tok/s (C6) |
| Rounds r68c–r82 | the 2026-12-08 numbers ([benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-08-comparison-r82-three-runs-per-engine)) |
| The sessions of Phases H and I ([FINDINGS.md](FINDINGS.md)) | session cmp-1214's numbers, 2026-12-15 ([benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-15-comparison-session-cmp-1214-1214-pack-two-runs-per-engine)) |
| Phase L: cold prefill, three rounds (2026-12-17 to 12-19) | the numbers above |
| Phase L round 4 and the prime fix (2026-12-20), released as v1.4.0 | [Since the comparison: v1.4.0](#since-the-comparison-v140) |

The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return.
- the five prompt-path flags of Phase L: sync diet, owner-chain fusion, route read-back by SM stores, hot-before-cold
  and the early x push ([round 2](benchmarks/reports/prefill-round2-combo-20261219.md),
  [round 3](benchmarks/reports/router-early-fp8-push-20261219.md)).

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](docs/notes/idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.
