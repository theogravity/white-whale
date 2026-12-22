# White Whale vs vLLM — DeepSeek V4.1 Flash on two RTX PRO 6000

The current comparison of White Whale against vLLM as served by the author's stack for the same checkpoint
([deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) at commit
[`7227aac`](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000/tree/7227aac4eb98acc35dba47dae7ca757e74a6fbb6): Diffbot's vLLM recipe plus
its own tuning, not stock vLLM), on the same two GPUs, with the same client scripts, prompts and seeds, on the
**1214 pack**. A [second section](#white-whale-vs-hyperflare) compares both with NVIDIA's Hyperflare on its own
2.65-bit core of the same model; choosing between the two: [HYPERFLARE.md](HYPERFLARE.md).

| | |
|---|---|
| White Whale measured | 2026-12-21 02:17 – 04:56 PST (session cmp-20261221): the comparison suite (runs N1, N2) and the decode matrix (M1, M2) |
| White Whale image | `white-whale:c346924` = release v1.5.0 (v1.4.0 plus decode-KV reuse, `WW_PREFIX_OWN_OUTPUT_KV=1`), production's image, with production's own flags |
| vLLM measured | **not re-run on 2026-12-21.** Suite rows: 2026-12-20, session cmp-20261220, runs V1 / V2 ([report](benchmarks/reports/final-native-vs-vllm-20261220.md)); decode matrix: 2026-12-16, session decode-matrix, runs V1b / V2 ([report](benchmarks/reports/decode-matrix-20261216.md)) |
| vLLM stack | the repository above (`7227aac` on 2026-12-20, `03ce658b` on 2026-12-16; README-only commits between them), `compose/docker-compose.yml` unchanged, image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache`; a fresh LMCache disk directory per run |
| Host | CPU socket power cap 225 W, read before every run; both RTX PRO 6000 at stock clocks, 600 W limit; since 2026-12-21 also no bulk writer before a boot (`nr_dirty`, IO pressure) |
| Runs | **two fresh boots per engine** (the user's standing rule) |
| Statistic | run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means (time rows: negative = White Whale faster; rate rows: positive = White Whale faster) |
| Caveat | vLLM's run V2 had its Engram tables 40–43 % in the page cache (V1 71–73 %), and its prefill rows are 18–29 % slower than V1's; prefill rows are compared with V1 ([page cache](#vllm-prefill-and-the-page-cache)) |
| [Drafters](docs/glossary.md#drafter) | on for both engines, as served (White Whale: the released [DSpark](docs/glossary.md#dspark) head, solo width 6; vLLM: DSpark k = 5) |
| Records | [session record](benchmarks/reports/final-native-vs-vllm-20261221.md) · [raw data](benchmarks/results/agents/session-cmp-20261221/) · [older numbers](docs/notes/benchmark-history.md) (the 2026-12-20 comparison and earlier) |

**Summary.** White Whale is faster on every greedy decode row, every cold-prefill row against vLLM's like-for-like run, warm
repeats, cached-context restores and agent-turn first tokens. vLLM still leads planning decode at seed 20261210 and on
the default set at T = 1, the planning C3 aggregate by 3 %, and the first client of a six-prompt burst. Which rows
are greedy and why it matters: [Sampling](#sampling-greedy-and-t--1).

- Decode, greedy (T = 0) on both: [C1](docs/glossary.md#c1-c6) 404k +10.4 %, C6 404k +37.1 %; 25.6k edits +57 % / +52 %; short coding decode
  +33 % to +67 %; 400k essays +53 % (second pass); the [decode matrix](#decode-by-concurrency-and-context) +25 to
  +118 % in all 30 cells.
- Cold single prompts 60k / 196k / 505k against vLLM's run V1: 15.9k / 16.1k / 15.5k against 15.4k / 15.2k / 14.1k
  tok/s ([TTFT](docs/glossary.md#ttft) −3.1 / −5.8 / −8.6 %).
- Six-client 404k [prime](docs/glossary.md#prime): last first token 155.7 against 195.1 s (V1); the essays' cold prime
  156.1 against 170.1 s.
- Planning C3 aggregate (T = 1) 292.5 against 302.4 tok/s (−3.3 %; −19.1 % on 2026-12-20): decode-KV reuse.
- Exact repeats 66–69 % faster; restoring six cached ~401k contexts 0.84 against 1.38 s; agent turns: tool 0.144
  against 0.178 s, user 0.193 against 0.249 s (medians).
- Quality (greedy) equal within two items of 364 (GSM8K-200 99.0 against 98.5 %, HumanEval-164 98.2 against 97.6 %); image
  input 4/4 on both.

Against **Hyperflare** (2.65-bit against 3-bit weights; not like-for-like; Hyperflare always samples at T = 1):
Hyperflare leads the community benchmark (all at T = 1) by 52–66 %, prefill by 30–42 %, 404k decode by 40 / 23 % and
agent-turn first tokens; White Whale leads prompts that change inside the last message, and greedy decode at
~25k–32k from C2 and at short context C4–C6 ([White Whale vs Hyperflare](#white-whale-vs-hyperflare); choosing:
[HYPERFLARE.md](HYPERFLARE.md)).

vLLM leads on these ([details](#where-vllm-still-wins)):

- planning decode: C1 T = 1 seed 20261210 −7.3 %, default set T = 1 −7.1 %, C3 aggregate −3.3 % (T = 0 and seed 1000
  are level);
- the first client of the six-prompt burst: 45.3 against 155.6 s: prompt order, not prefill speed
  ([below](#six-client-prime-first-client-against-last-first-token));
- C6 404k tokens per step per sequence (4.87 against 4.29); White Whale's shorter step still decodes 37 % faster.

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's single-shot outputs were identical
across its runs and to 2026-12-20's on every hashed fixture. Neither engine faulted: [Xid](docs/glossary.md#xid) 0
before and after. Earlier changes and their own brackets are in the session reports linked from the
[CHANGELOG](CHANGELOG.md) and [How the engine got here](#how-the-engine-got-here).

## Sampling: greedy and T = 1

Every row states its sampling. The fixtures set it in their requests:

| Fixture | White Whale, vLLM | Hyperflare |
|---|---|---|
| Decode matrix, 25.6k edits, short coding decode (`tools/edit_scaling.py`) | greedy (T = 0) | T = 1 (fixed by its core) |
| C1 / C6 404k decode and the six-client prime (`tools/long_decode.py`, `tools/six_streams.py`), 400k essays (`tools/long_ctx_decode.py`), needles (`tools/needle_hash.py`) | greedy (T = 0) | T = 1 |
| Agent turns, planning and default sets at "T = 0" (`tools/app_build.py`) | greedy (T = 0) | T = 1 |
| Planning and default sets at T = 1 (`app_build.py --temperature 1`) | T = 1 | T = 1 |
| Quality probe (GSM8K, HumanEval) | greedy (T = 0) | T = 1 |
| llm-inference-bench decode (no temperature sent) | T = 1 (server defaults: White Whale [API.md](API.md); vLLM's own, the pack has no `generation_config.json`) | T = 1 |
| llm-inference-bench GSM8K | greedy (T = 0 requested) | T = 1 |
| Cold prefill, TTFT, exact repeats (`tools/cold_prefill.py`, T = 0 requested) | prompt rows: sampling picks only the first token after the prefill, so it does not change them | same |

Why it matters:

- **Greedy favours White Whale's lookup drafter:** 11.6 accepted draft tokens per step on the default set at T = 0,
  1.8–2.0 on planning at T = 1 ([planning set](#planning-set-white-whale-vs-vllm-same-drafter)). The default set is
  +63 % against vLLM greedy and −7 % at T = 1.
- **Agent harnesses sample:** Claude Code, omp, Codex and opencode send temperature 1
  ([spec-sampling note](docs/notes/spec-sampling-2026-12-10.md)). The greedy decode rows are White Whale's best case,
  not what those clients see.
- Multi-turn prompt rows (agent turns, the essays' second pass) re-send the engine's own earlier answers, which were
  greedy here.

## Decode by concurrency and context

Aggregate and per-client decode throughput at C1–C6 and five context sizes. White Whale measured 2026-12-21 in session
cmp-20261221 (runs M1, M2); vLLM 2026-12-16 in session decode-matrix (runs V1b, V2), not re-run
([session record](benchmarks/reports/final-native-vs-vllm-20261221.md#decode-matrix), [vLLM's session](benchmarks/reports/decode-matrix-20261216.md)).

| | |
|---|---|
| Measured | White Whale 2026-12-21 03:17 – 04:54 PST (M1, M2); vLLM 2026-12-16 12:28 – 14:12 PST (V1 replaced by V1b, V2); two fresh boots per engine |
| White Whale | `white-whale:c346924`, production's own flags |
| vLLM stack | the repository above at `03ce658b`, compose file unchanged, a fresh LMCache directory per run |
| Host | CPU socket cap 225 W; both RTX PRO 6000 at stock: no clock offset, no V-F curve (LACT), 600 W power limit; recorded at the start, before every run and at the end, unchanged (both sessions) |
| Fixture | the 25.6k code-edit task (`tools/edit_scaling.py`) with the module sized per context, every client its own module (no shared prefix), greedy (T = 0) on both engines, the server's default thinking, 1,500 output tokens per request (every request stops on length) |
| Contexts | prompt tokens per client, as both engines reported them: 4,095 / 25,629 / 32,807 / 131,129 / 399,929 |
| Window | prompts prefilled first (one untimed wave per context), then per client count one warm-up and two measured waves; the window runs from the first client's first token to the last client's last byte |
| Aggregate tok/s | (generated tokens − one first token per client) ÷ window; per-client tok/s = (1,500 − 1) ÷ that client's first token → last byte |
| Statistic | mean of the two measured waves per run; run 1 / run 2 and their mean; Δ % = (White Whale − vLLM) ÷ vLLM on the means |

**Summary.** White Whale is faster in all 30 cells (both greedy): aggregate +25 to +118 %, C1 +52 to +118 %, C6 +25 to +36 %.

- White Whale's cells are within −0.8 to +1.2 % of 2026-12-16 (`413f851`), with identical outputs (345 of 345 rows per
  run): no decode change since.
- vLLM is slower at C5 than at C4 in every context and run ([below](#vllm-at-c5)).
- White Whale's aggregate stops growing after C5 (C6 within −4 to +1 % of C5 from ~25k up).
- Run-to-run spread ≤ 1.1 % for White Whale (mean 0.25 %), ≤ 11.2 % (mean 3.9 %) for vLLM.
- No fault: Xid 0 before and after every boot.

### Aggregate decode tok/s, White Whale / vLLM

| Context (prompt tokens per client) | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| ~4k (4,095) | **423** / 278 | **598** / 419 | **717** / 531 | **796** / 606 | **856** / 426 | **902** / 702 |
| ~25k (25,629) | **450** / 276 | **615** / 422 | **732** / 506 | **814** / 578 | **875** / 405 | **869** / 642 |
| ~32k (32,807) | **603** / 276 | **634** / 412 | **683** / 478 | **749** / 557 | **800** / 392 | **811** / 648 |
| ~128k (131,129) | **456** / 261 | **524** / 380 | **632** / 466 | **706** / 519 | **760** / 370 | **728** / 572 |
| ~400k (399,929) | **423** / 265 | **495** / 341 | **594** / 437 | **663** / 460 | **687** / 331 | **687** / 507 |

Bold marks the leading engine per row; rows where the engines are within 2 % are not bolded.

### Aggregate decode tok/s per run

| Context | C | White Whale M1/M2 | WW mean | vLLM V1b/V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 422.5 / 422.7 | **422.6** | 284.8 / 270.6 | 277.7 | +52.2 % |
| ~4k | 2 | 597.5 / 598.1 | **597.8** | 433.1 / 404.1 | 418.6 | +42.8 % |
| ~4k | 3 | 719.2 / 715.7 | **717.5** | 552.4 / 510.2 | 531.3 | +35.0 % |
| ~4k | 4 | 793.9 / 797.3 | **795.6** | 625.9 / 586.1 | 606.0 | +31.3 % |
| ~4k | 5 | 856.3 / 855.4 | **855.8** | 423.0 / 428.6 | 425.8 | +101.0 % |
| ~4k | 6 | 905.7 / 899.2 | **902.5** | 708.8 / 696.1 | 702.4 | +28.5 % |
| ~25k | 1 | 449.5 / 450.4 | **450.0** | 281.6 / 270.3 | 276.0 | +63.0 % |
| ~25k | 2 | 614.3 / 615.9 | **615.1** | 427.1 / 416.1 | 421.6 | +45.9 % |
| ~25k | 3 | 731.4 / 733.6 | **732.5** | 490.8 / 521.7 | 506.2 | +44.7 % |
| ~25k | 4 | 812.6 / 815.9 | **814.2** | 576.9 / 579.1 | 578.0 | +40.9 % |
| ~25k | 5 | 879.8 / 870.6 | **875.2** | 407.0 / 403.7 | 405.3 | +115.9 % |
| ~25k | 6 | 873.0 / 865.6 | **869.3** | 639.5 / 643.8 | 641.6 | +35.5 % |
| ~32k | 1 | 603.2 / 602.8 | **603.0** | 272.5 / 279.4 | 276.0 | +118.5 % |
| ~32k | 2 | 633.9 / 634.9 | **634.4** | 419.2 / 404.8 | 412.0 | +54.0 % |
| ~32k | 3 | 682.0 / 683.7 | **682.9** | 497.1 / 458.4 | 477.8 | +42.9 % |
| ~32k | 4 | 748.5 / 748.8 | **748.6** | 568.5 / 544.6 | 556.6 | +34.5 % |
| ~32k | 5 | 797.3 / 802.8 | **800.1** | 393.7 / 389.4 | 391.5 | +104.3 % |
| ~32k | 6 | 810.9 / 811.5 | **811.2** | 650.1 / 645.0 | 647.6 | +25.3 % |
| ~128k | 1 | 456.1 / 456.5 | **456.3** | 270.0 / 251.9 | 260.9 | +74.9 % |
| ~128k | 2 | 524.2 / 523.5 | **523.9** | 380.8 / 379.0 | 379.9 | +37.9 % |
| ~128k | 3 | 632.6 / 632.0 | **632.3** | 440.1 / 492.3 | 466.2 | +35.6 % |
| ~128k | 4 | 705.8 / 705.4 | **705.6** | 525.4 / 512.2 | 518.8 | +36.0 % |
| ~128k | 5 | 759.8 / 760.1 | **759.9** | 368.8 / 372.1 | 370.5 | +105.1 % |
| ~128k | 6 | 728.1 / 727.4 | **727.8** | 587.2 / 557.1 | 572.2 | +27.2 % |
| ~400k | 1 | 423.6 / 423.1 | **423.4** | 277.6 / 252.9 | 265.3 | +59.6 % |
| ~400k | 2 | 495.6 / 495.4 | **495.5** | 350.9 / 330.8 | 340.9 | +45.4 % |
| ~400k | 3 | 593.7 / 594.0 | **593.8** | 438.8 / 435.5 | 437.1 | +35.8 % |
| ~400k | 4 | 662.9 / 663.8 | **663.4** | 472.9 / 447.5 | 460.2 | +44.2 % |
| ~400k | 5 | 686.8 / 688.1 | **687.5** | 330.6 / 332.2 | 331.4 | +107.5 % |
| ~400k | 6 | 686.5 / 687.5 | **687.0** | 495.5 / 518.1 | 506.8 | +35.6 % |

### Per-client decode tok/s

Mean over the clients of a cell and its two measured waves. The slowest client of each wave is in the
[raw tables](benchmarks/results/agents/session-cmp-20261221/tables-matrix.md).

| Context | C | White Whale M1/M2 | WW mean | vLLM V1b/V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|---:|
| ~4k | 1 | 422.5 / 422.7 | **422.6** | 284.8 / 270.6 | 277.7 | +52.2 % |
| ~4k | 2 | 342.2 / 343.3 | **342.7** | 222.0 / 210.1 | 216.1 | +58.6 % |
| ~4k | 3 | 327.6 / 329.2 | **328.4** | 186.9 / 178.3 | 182.6 | +79.8 % |
| ~4k | 4 | 274.8 / 278.1 | **276.4** | 159.9 / 153.2 | 156.6 | +76.6 % |
| ~4k | 5 | 240.6 / 240.4 | **240.5** | 86.1 / 87.4 | 86.7 | +177.2 % |
| ~4k | 6 | 207.8 / 209.2 | **208.5** | 121.0 / 119.9 | 120.5 | +73.1 % |
| ~25k | 1 | 449.5 / 450.4 | **450.0** | 281.6 / 270.3 | 276.0 | +63.0 % |
| ~25k | 2 | 368.1 / 369.4 | **368.7** | 216.6 / 217.0 | 216.8 | +70.1 % |
| ~25k | 3 | 295.3 / 297.0 | **296.1** | 178.1 / 178.2 | 178.2 | +66.2 % |
| ~25k | 4 | 249.9 / 251.9 | **250.9** | 150.1 / 150.7 | 150.4 | +66.8 % |
| ~25k | 5 | 218.8 / 218.2 | **218.5** | 85.9 / 83.5 | 84.7 | +157.9 % |
| ~25k | 6 | 184.6 / 183.6 | **184.1** | 113.3 / 113.5 | 113.4 | +62.4 % |
| ~32k | 1 | 603.2 / 602.8 | **603.0** | 272.5 / 279.4 | 276.0 | +118.5 % |
| ~32k | 2 | 399.9 / 400.7 | **400.3** | 218.5 / 209.3 | 213.9 | +87.1 % |
| ~32k | 3 | 313.9 / 313.8 | **313.9** | 175.3 / 164.4 | 169.8 | +84.8 % |
| ~32k | 4 | 260.8 / 259.5 | **260.1** | 147.7 / 145.8 | 146.8 | +77.2 % |
| ~32k | 5 | 223.8 / 223.8 | **223.8** | 81.9 / 80.5 | 81.2 | +175.6 % |
| ~32k | 6 | 189.5 / 190.6 | **190.0** | 114.0 / 112.6 | 113.3 | +67.7 % |
| ~128k | 1 | 456.1 / 456.5 | **456.3** | 270.0 / 251.9 | 260.9 | +74.9 % |
| ~128k | 2 | 325.4 / 324.6 | **325.0** | 197.8 / 197.6 | 197.7 | +64.4 % |
| ~128k | 3 | 264.1 / 264.2 | **264.2** | 166.0 / 170.8 | 168.4 | +56.9 % |
| ~128k | 4 | 219.6 / 219.0 | **219.3** | 138.1 / 141.5 | 139.8 | +56.9 % |
| ~128k | 5 | 190.3 / 190.3 | **190.3** | 78.3 / 78.7 | 78.5 | +142.5 % |
| ~128k | 6 | 164.3 / 164.3 | **164.3** | 105.1 / 103.9 | 104.5 | +57.2 % |
| ~400k | 1 | 423.6 / 423.1 | **423.4** | 277.6 / 252.9 | 265.3 | +59.6 % |
| ~400k | 2 | 286.9 / 286.7 | **286.8** | 192.9 / 174.5 | 183.7 | +56.1 % |
| ~400k | 3 | 243.9 / 243.5 | **243.7** | 159.9 / 152.9 | 156.4 | +55.8 % |
| ~400k | 4 | 209.4 / 209.4 | **209.4** | 124.4 / 124.0 | 124.2 | +68.6 % |
| ~400k | 5 | 178.3 / 178.9 | **178.6** | 73.1 / 72.2 | 72.7 | +145.7 % |
| ~400k | 6 | 155.8 / 154.7 | **155.3** | 91.8 / 91.5 | 91.7 | +69.4 % |

### Notes on the matrix

<a id="vllm-at-c5"></a>**vLLM at C5.**

- Aggregate 331–426 tok/s against 460–606 at C4, per client 73–87 against 124–157; every C5 wave of every vLLM run
  is below both C4 waves of its run and context.
- The stack captures CUDA graphs for 1, 2, 4, 6, 8, 12, 16, 24, 32 and 36 tokens per step, and with DSpark k = 5
  five sequences fill 30 rows, which pads to 32, not a multiple of 6.
- Likely cause (untested): C5 steps leave the full decode graph. The C4 and C6 cells are the better guide to vLLM's
  scaling.

**Other notes:**

- **White Whale from C5 to C6:** the aggregate is flat (−4.2 to +1.4 % from ~25k up, +5.4 % at ~4k); per client C6 is
  12–16 % below C5.
- **Content:** both engines think on this fixture and write different texts (vLLM's also differ run to run).
  Reasoning tokens per request are 389–623 on White Whale and 349–606 on vLLM (2026-12-16; White Whale's texts are
  unchanged), so part of a cell-to-cell difference within one engine is content: White Whale's ~32k C1 (603 tok/s) is
  the request with the fewest reasoning tokens.
- **Warm first token** (median over C1–C6 rows): White Whale 0.12–0.31 s, vLLM 0.31–1.35 s, the module prefix
  restored on both.
- **Primes:** each context's untimed prime (six prompts, the larger modules restoring the smaller one) now finishes
  first on White Whale at ~4k, ~128k and ~400k (117.3 against 125.9 s at ~400k), level at ~32k, 5 % later at ~25k
  ([session record](benchmarks/reports/final-native-vs-vllm-20261221.md#first-tokens-and-primes)).
- **Page cache:** the Engram tables were 100 % resident during the White Whale runs and 6–39 % during the vLLM runs;
  the shard read before each run did not stay resident beside vLLM ([below](#vllm-prefill-and-the-page-cache)).
  vLLM's decode reads the rows it misses from NVMe every step; how much a warm cache would add was not measured.
- **Run V1 replaced (2026-12-16):** one vLLM reply in V1's ~400k C6 warm-up wave failed the fixture's
  requested-function check, which then dropped the cell; the check is now recorded instead of enforced, and V1b
  replaced V1. V1's other 29 cells lie within −6.8 to +5.0 % of the V1b / V2 mean.

## Results

White Whale from session cmp-20261221 (2026-12-21), vLLM from session cmp-20261220 (2026-12-20), as in the header
table. Rates are aggregate tokens/s. Sampling per fixture: [Sampling](#sampling-greedy-and-t--1).

### Prefill

Bold marks the leader against vLLM's run V1, the like-for-like run ([page cache](#vllm-prefill-and-the-page-cache));
the means include V2. Prompt rows: the clients request T = 0, and sampling picks only the first token after the
prefill, so it does not change these rows.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % (means) | Δ % against V1 |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, prompt tokens / TTFT, mean of seed sets a and b) | 15,915 / 15,961 | **15,938** | 15,446 / 11,490 | 13,468 | +18.3 % | +3.2 % |
| Cold prefill rate 196k (tok/s) | 16,137 / 16,126 | **16,131** | 15,202 / 11,309 | 13,255 | +21.7 % | +6.1 % |
| Cold prefill rate 505k (tok/s) | 15,418 / 15,490 | **15,454** | 14,130 / 10,700 | 12,415 | +24.5 % | +9.4 % |
| Cold TTFT 60k (s, mean of seed sets a and b) | 3.78 / 3.77 | **3.77** | 3.89 / 5.23 | 4.56 | -17.3 % | -3.1 % |
| Cold TTFT 196k (s) | 12.13 / 12.14 | **12.13** | 12.87 / 17.31 | 15.09 | -19.6 % | -5.8 % |
| Cold TTFT 505k (s) | 32.76 / 32.61 | **32.69** | 35.75 / 47.21 | 41.48 | -21.2 % | -8.6 % |
| Six-client 404k prime: last first token (s) | 155.6 / 155.9 | **155.7** | 195.1 / 235.0 | 215.1 | -27.6 % | -20.2 % |
| Prime aggregate prefill rate (tok/s) | 15,579 / 15,550 | **15,564** | 12,421 / 10,315 | 11,368 | +36.9 % | +25.3 % |
| Second cold 6 x 404k (C6 wave 0, s) | 156.3 / 156.2 | **156.3** | 182.6 / 233.3 | 208.0 | -24.9 % | -14.4 % |
| 400k essays pass 1: cold prime (s) | 156.2 / 156.0 | **156.1** | 170.1 / 222.6 | 196.4 | -20.5 % | -8.2 % |
| 400k needles: mean s per request | 26.1 / 26.1 | **26.1** | 29.8 / 38.0 | 33.9 | -22.9 % | -12.4 % |

- White Whale's cold single prompts are 3–9 % faster than on 2026-12-20 (v1.4.0's deferred decoder and `wq_b`
  epilogue), the six-client prime and the essays' prime 31 % (v1.4.0's fix of a six-client memory regression,
  [session prime-regression](benchmarks/reports/prime-regression-20261220.md)).
- The 2026-12-20 comparison and its regression analysis are in the
  [benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-20-comparison-session-cmp-20261220-1214-pack-two-runs-per-engine).

### Time to first token

Prompt rows, requested T = 0 (greedy). Sampling picks only the first token; the agent-turn and essay pass-2 prompts
re-send the engine's own greedy answers.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Warm exact-repeat TTFT 60k (s) | 0.061 / 0.055 | **0.058** | 0.169 / 0.176 | 0.172 | -66.2 % |
| Warm exact-repeat TTFT 196k (s) | 0.077 / 0.089 | **0.083** | 0.258 / 0.256 | 0.257 | -67.7 % |
| Warm exact-repeat TTFT 505k (s) | 0.115 / 0.131 | **0.123** | 0.417 / 0.381 | 0.399 | -69.1 % |
| Six-client 404k cold prime: mean TTFT (s) | 155.5 / 155.8 | 155.6 | 122.0 / 140.2 | **131.1** | +18.7 % |
| Six-client 404k cold prime: first client's TTFT (s) | 155.4 / 155.8 | 155.6 | 45.4 / 45.2 | **45.3** | +243.6 % |
| C6 404k first token after the prime, slowest client (s) | 0.71 / 0.71 | **0.71** | 1.62 / 2.03 | 1.83 | -61.0 % |
| C1 404k first token (s) | 0.13 / 0.13 | **0.13** | 0.40 / 0.36 | 0.38 | -65.5 % |
| Six concurrent cold 25.6k edits sharing a prefix (C6 wave 0), slowest first token (s) | 2.51 / 2.38 | 2.45 | 2.37 / 2.48 | 2.42 | +1.0 % |
| 25.6k edits C6, measured wave, median first token (s) | 0.23 / 0.30 | **0.26** | 0.60 / 0.58 | 0.59 | -55.4 % |
| 400k essays pass 2: restore six cached ~401k (s) | 0.84 / 0.83 | **0.84** | 1.36 / 1.41 | 1.38 | -39.4 % |
| Agent turns: tool turns, median TTFT (s) | 0.139 / 0.149 | **0.144** | 0.175 / 0.180 | 0.178 | -18.8 % |
| Agent turns: user turns, median TTFT (s) | 0.194 / 0.193 | **0.193** | 0.248 / 0.249 | 0.249 | -22.3 % |
| Agent turns: all requests, median TTFT (s) | 0.111 / 0.111 | **0.111** | 0.187 / 0.197 | 0.192 | -42.2 % |

- Agent turns: two closed-loop planning halves (greedy, 2 s think time, exact re-send); White Whale's `repeat`
  requests (0.073–0.074 s median) are not in the rows. User turns lead on the median; their mean is 0.267 against
  0.241 s.
- Tool turns gained 18 % since 2026-12-20 (0.175 → 0.144 s) with decode-KV reuse.

### Six-client prime: first client against last first token

The six-client 404k cold prime shows White Whale's first client at 155.6 s against vLLM's 45.3 s. **The first-client
gap is a scheduling choice, not prefill speed**; the last first token is the prefill measure, and there White Whale is
faster (155.7 against vLLM V1's 195.1 s).

| Engine | Prompt order | First / mean / last first token (s) |
|---|---|---|
| White Whale (production) | round robin (`WW_PROMPT_ORDER=rr`): every step advances all six prompts together | 155.6 / 155.6 / 155.7 |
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

Every row greedy (T = 0) on both engines.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 317.5 / 317.5 | **317.5** | 291.5 / 283.9 | 287.7 | +10.4 % |
| C1 404k step (ms) | 17.26 / 17.25 | **17.26** | 17.76 / 17.90 | 17.83 | -3.2 % |
| C1 404k tokens per step | 5.49 / 5.49 | **5.49** | 5.19 / 5.09 | 5.14 | +6.9 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 589.2 / 589.5 | **589.3** | 428.6 / 430.8 | 429.7 | +37.1 % |
| C6 404k step from client spans (ms) | 43.6 / 43.6 | **43.6** | 67.8 / 68.2 | 68.0 | -35.9 % |
| C6 404k tokens per step per sequence | 4.29 / 4.29 | 4.29 | 4.85 / 4.90 | **4.87** | -12.0 % |
| 25.6k edits C1, measured wave (tok/s) | 454.5 / 454.8 | **454.7** | 299.6 / 281.5 | 290.6 | +56.5 % |
| 25.6k edits C6, measured wave (tok/s) | 883.1 / 872.7 | **877.9** | 581.5 / 574.6 | 578.0 | +51.9 % |
| Short coding decode C1, median of 6 waves (tok/s) | 461.6 / 463.7 | **462.7** | 285.0 / 270.6 | 277.8 | +66.6 % |
| Short coding decode C4 (tok/s) | 831.1 / 830.4 | **830.8** | 575.2 / 577.6 | 576.4 | +44.1 % |
| Short coding decode C6 (tok/s) | 877.5 / 878.5 | **878.0** | 662.6 / 653.6 | 658.1 | +33.4 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 322.5 / 314.8 | **318.6** | 149.7 / 146.2 | 147.9 | +115.4 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 338.5 / 338.4 | **338.5** | 226.9 / 215.6 | 221.2 | +53.0 % |
| Boot to serving (s) | 79 / 79 | **79** | 329 / 318 | 324 | -75.6 % |

- C1 404k: White Whale's step is 3.2 % shorter and it commits 7 % more tokens per step.
- C6 404k: vLLM commits more tokens per step per sequence (4.87 against 4.29); White Whale's step is 36 % shorter.
- The 400k essays' first pass includes vLLM's first-use kernel compilation; the second pass is the fair decode
  comparison.
- White Whale's decode rows are within 1 % of 2026-12-20's, with identical outputs.

### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**, greedy: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 319–339 tok/s against 589 for six-client coding (the essay fixture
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

The app fixture (`tools/app_build.py`, ~40k history) on both engines, C1 unless noted; "T = 0" rows are greedy, T = 1
rows sampled on both. vLLM gets thinking and `high`
through `chat_template_kwargs`.

| Fixture | White Whale N1 / N2 | White Whale mean | vLLM V1 / V2 | vLLM mean | Δ % |
|---|---:|---:|---:|---:|---:|
| Planning C1, T = 0 (tok/s) | 196.6 / 196.7 | 196.7 | 197.2 / 200.6 | 198.9 | -1.1 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 188.3 / 185.6 | 187.0 | 186.7 / 187.0 | 186.8 | +0.1 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 177.9 / 178.6 | 178.2 | 194.4 / 190.4 | **192.4** | -7.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 296.2 / 288.8 | 292.5 | 309.7 / 295.1 | **302.4** | -3.3 % |
| Default (code) set C1, T = 0 (tok/s) | 514.4 / 515.9 | **515.1** | 324.2 / 307.2 | 315.7 | +63.2 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 227.3 / 227.3 | 227.3 | 252.7 / 236.7 | **244.7** | -7.1 % |

| Drafts per step | White Whale accepted (proposed) | vLLM accepted of 5, V1 / V2 |
|---|---|---|
| Planning, T = 0 | 2.20 (3.32) | 2.27 / 2.39 |
| Planning, T = 1, seed 1000 | 1.98–2.04 (3.19) | 2.01 / 2.11 |
| Planning, T = 1, seed 20261210 | 1.78–1.79 (2.89) | 2.15 / 2.17 |
| Planning C3, T = 1 | 1.65–1.69 per learned round | 2.12 / 2.14 |
| Default set, T = 0 | 11.60 (14.48) | 4.28 / 4.13 |

- **Planning C3 and decode-KV reuse:** every later request of a C3 task extends the engine's previous answer. With
  `WW_PREFIX_OWN_OUTPUT_KV=1` it restores the KV the decode wrote for that answer: 95 / 90 such restores per run, about
  810k prompt rows not recomputed. The aggregate rose from 244.7 tok/s on 2026-12-20 (+19.5 %) to −3.3 % of vLLM's
  mean, inside vLLM's own run-to-run spread (4.8 %). Per client vLLM still leads (119.4 against 111.0 tok/s).
- The texts differ between the engines (sampler, rng, thinking enablement), so these rows compare speed, not
  same-text cost. With decode-KV reuse White Whale's multi-turn texts differ from 2026-12-20's; at T = 1 they also
  differ between its two runs on 1–2 of 4 planning tasks (timing decides between the idle replay's snapshot and the
  decode-written KV; [identity](benchmarks/reports/final-native-vs-vllm-20261221.md#output-identity)).
- **Default set at T = 0 (+63 %):** White Whale's lookup drafter accepts 11.6 tokens per step on its greedy texts; the
  row compares two different texts, not the engines.
- Thinking tokens per task on planning T = 1 (seed 20261210): White Whale 14.3k, vLLM 10.5k / 7.8k.
- vLLM's per-position acceptance on planning T = 1 (seed 1000): 0.77–0.78 / 0.53–0.55 / 0.35–0.37 / 0.22–0.25 /
  0.14–0.17 for positions 1–5.

### Run-to-run spread

Two runs per engine; spread = |run 1 − run 2| ÷ mean.

| Engine | Rows | Spread |
|---|---|---|
| White Whale | every decode and cold-prefill row | ≤ 1.2 % (25.6k C6 1.2 %, the rest ≤ 0.5 %) |
| White Whale | planning C1, default sets, agent turns (medians) | ≤ 6.9 % (tool turns 6.9 %, the rest ≤ 1.4 %) |
| White Whale | planning C3 / essays pass 1 decode | 2.5 / 2.4 % |
| White Whale | warm repeats / 25.6k C6 median first token / six cold 25.6k edits | 10.3–14.5 / 26.4 / 5.3 % |
| vLLM | C1, C6, 25.6k C6, short C4 / C6, essays pass 1 decode | ≤ 2.6 % |
| vLLM | 25.6k C1, short C1, essays pass 2, planning and default sets | 0.2–6.5 % |
| vLLM | prefill-dominated rows (cold prompts, prime, second wave, essays prime, 400k needles) | 18.5–29.4 % (V2's page cache) |

## vLLM prefill and the page cache

Both engines read the two Engram tables (shards 47 and 48, 55.5 GB each) through the page cache. Before each run's
warm-up both shards were read once (`cat` to `/dev/null`), the same for every run.

| Run | At serving | After the read | After the prime | After the cold prompts | IO stall (full, avg300) after the prime |
|---|---:|---:|---:|---:|---:|
| White Whale N1 / N2 (2026-12-21) | 100 / 100 % | 100 / 100 % | 100 / 100 % | 100 / 100 % | 3.9 / 1.9 % |
| vLLM V1 / V2 (2026-12-20) | 0.0 / 0.0 % | 0.8 / 1.1 % | 72.7 / 42.8 % | 71.0 / 41.8 % | 5.3 / 15.5 % |

- The read did not warm vLLM: with vLLM running (~140 GiB host memory in use) the read pages did not stay. Its own
  prime filled the cache.
- **V2's cache was colder than V1's:** 43 % against 73 % after the prime, with 2 GiB of free memory and a 15–20 % IO
  stall. A build from another agent's worktree ran on the host through V2 (frozen only inside the timed windows); it is
  the likely cause, not proven ([report](benchmarks/reports/final-native-vs-vllm-20261220.md#vllm-and-the-engram-page-cache)).
  Since 2026-12-21 every boot waits for a host without a bulk writer.
- V1 (73 % resident) reproduces session cmp-1214's vLLM prefill (64–75 % resident) within 1 %; the prefill table's
  bold and "against V1" column are the like-for-like comparison.
- The vLLM stack's own repository measured 38.3–39.0 s at 505k with the page cache dropped before boot at 225 W, so
  the cache matters less than V2 suggests when the host is otherwise idle; V2's 47.2 s is outside that range.

## Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths): 5/5 in every run on both engines, with
  identical answers.
- **White Whale bit-exactness:** N1 = N2 = 2026-12-20 on every single-shot fixture: prime 6/6 = reference, C6 404k 18/18
  and C1 3/3 = `A1_TURN1`, 25k C6 2/2 = `REF25`, single prompts, warm repeats, short decode, both essay passes, the
  100k (`NEEDLE_REF`) and 400k needles; the decode matrix equals 2026-12-16 row for row.
- **Multi-turn fixtures** (planning and default sets, C3, agent turns) changed with decode-KV reuse: a request that
  extends the engine's previous answer restores the decode-written KV, a new output class
  ([CHANGELOG](CHANGELOG.md#v150)).
- **vLLM (2026-12-20):** prime, 100k and 400k needles, essay primes and the cold set-a prompts identical across runs;
  most decode fixtures, the set-b prompts and the T = 0 app sets differed between runs.

## Quality

Once per engine, not timed: the vLLM stack's `bench/run_quality.sh` (greedy, thinking off, HumanEval sandboxed) against
each engine's OpenAI endpoint, then the harness needles. White Whale 2026-12-21 (N2), vLLM 2026-12-20 (V2).

| Check | White Whale | vLLM |
|---|---|---|
| GSM8K first 200 | 99.0 % | 98.5 % |
| HumanEval 164 | 98.2 % | 97.6 % |
| Short-context sweep, tool calls | 11/11, OK | 11/11, OK |
| Image input | 4/4 | 4/4 |
| Needles ~100k / ~249k / ~448k (recipe) | all found | all found |
| Needles 400k / 100k (harness, 400 tokens) / 100k (2,000 tokens) | 5/5, 4/5, 4/5 | 5/5, 4/5, 5/5 |

- The probes differ on two items (vLLM fails GSM8K item 100 and HumanEval/32). White Whale's 364 items equal its
  2026-12-20 results item for item (the probe is single-turn, so decode-KV reuse does not apply).
- Both miss the 100k needle at depth 0.05 (empty answer) at 400 tokens; at 2,000 tokens vLLM found it.
- Decode-KV reuse's own quality checks (chained GSM8K, own-answer recall, own-turn needles, real clients):
  [session reuse-decode-kv](benchmarks/reports/reuse-decode-kv-20261220.md#quality-new-output-class).

## Where vLLM still wins

From the rows above (White Whale 2026-12-21, vLLM 2026-12-20, not re-run).

1. **Planning decode at ~40–55k context:** C1 T = 1 seed 20261210 −7.3 %, default set T = 1 −7.1 %, C3 aggregate
   −3.3 % (T = 0 −1.1 % and seed 1000 +0.1 % are level; [FINDINGS.md §6](FINDINGS.md#6-where-vllm-still-wins-and-what-is-left)).
   - vLLM verifies 5 drafts per step and lands 2.0–2.4 of them; White Whale's gate proposes 2.9–3.3 and lands 1.8–2.2.
   - White Whale thinks longer on these seeds (14.3k against 7.8–10.5k thinking tokens per task at seed 20261210).
   - C3 moved from −19.1 % to −3.3 % with decode-KV reuse; it is inside vLLM's own run-to-run spread (4.8 %), and
     vLLM still leads per client (119.4 against 111.0 tok/s).
2. **Burst TTFT.** vLLM serves the six prime prompts one at a time: first client 45.3 s against 155.6 s, mean 131.1
   against 155.6 s, while White Whale's last first token comes 39 s before vLLM V1's.
   - A prompt-order choice ([above](#six-client-prime-first-client-against-last-first-token)); arrival order was
     measured in sessions W and X and not promoted; a re-measurement on the current eviction is open.
3. **C6 404k tokens per step** (4.87 against 4.29 per sequence); White Whale's shorter step still decodes 37 % faster.

No longer vLLM wins since 2026-12-20: the 60k cold prompt (V1 led by 5.8 % TTFT, now White Whale by 3.1 %), the
six-client prime and the essays' cold prime (now −20.2 / −8.2 % against V1), six cold 25.6k edits sharing a prefix
(now level, 2.45 against 2.42 s).

## Method

- **White Whale:** `white-whale:c346924` (`sha256:29469fd857ad`, revision `c346924d`), booted by the harness with the
  204 `WW_*` values of the running production container as boot arguments, `WW_PREFIX_OWN_OUTPUT_KV=1` among them
  (the harness's identity pins set it 0; the run script restores production's value). On top of those:
  - `WW_STEP_TIMING=1` and `WW_MOE_STATS=0` (observability);
  - GPU core dumps and the hang watchdog;
  - a fresh [prefix tier](docs/glossary.md#prefix-tier) per boot.

  The bench container's env held every production value unchanged; the harness adds 23 engine defaults explicitly.
- **vLLM (2026-12-20 and 2026-12-16):** the stack's `compose/docker-compose.yml` (sha256 `774ae611f18d34e7`, unchanged
  since `03ce658b`), image `dsv41-flash-1214-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`):
  - [TP2](docs/glossary.md#tp2), 512k context, `--max-num-seqs 6`, chunk 8192, fp8 KV (2.77M-token pool);
  - DSpark k = 5, CPU decode experts, NVMe Engram, host-expert plan `plan-1214-agent30-c512.json`;
  - LMCache 48 GiB RAM + 128 GiB disk; a fresh LMCache disk dir per run (an override of `DSV41_LMCACHE_DIR` only),
    deleted after it.
- **Same for both:**
  - GPUs 1 and 2 (600 W limit, no clock lock, max SM 3,090 MHz; peak 511–521 W White Whale, 542–553 W vLLM; ≤ 54 °C;
    median busy SM clock 2,775–2,782 MHz White Whale, 2,835–2,842 MHz vLLM);
  - GPU 0 running the decision model and the desktop;
  - port 8001, the same key, one warm-up request after boot, production stopped for the session;
  - CPU socket power cap 225 W (225000000 µW in `/sys/class/hwmon/hwmon5/power1_cap` before every run).
- **Run sequence:** [`final.sh`](benchmarks/results/agents/session-cmp-20261221/cmp/final.sh) (session cmp-1214's,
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
| Kernel Xid count | 0 before and after every boot (White Whale four, vLLM four on 2026-12-20) |
| GPU cores, fatal log lines, hangs, request errors | none |
| vLLM preemptions | 0 |
| White Whale MoE allocation OOM | 201 / 211 lines (suite), 25 / 22 (matrix), all recovered (`exhausted=0`), during cold prefill (known since r70) |
| White Whale pooled-scratch recoveries | 68 / 67 lines (2026-12-20: 10,548 / 11,275, before v1.4.0's fix) |
| `/home` free | lowest 841 GiB |

## White Whale vs Hyperflare

Choosing between the two engines by workload, with a feature matrix: [HYPERFLARE.md](HYPERFLARE.md).

**Not a like-for-like weight comparison.** Hyperflare runs Local Inference Lab's **2.65-bit TrellisMX** core; White
Whale and vLLM run the **3-bit EXL3** pack of the same DeepSeek V4.1 Flash 1214 weights. Fewer bits mean less memory
read per token, which by itself favours Hyperflare on decode and other memory-bound rows; prefill is compute-bound and
less affected. The [quality rows](#quality-against-hyperflare) show what the lower bit width costs.

- Routed experts: 2.654 against 3.0 bits per weight (11.5 % fewer). The ~7.6 GiB of non-routed weights read per step
  are 8-bit in both, so a decode step reads ~3–9 % fewer weight bytes on Hyperflare
  ([arithmetic](benchmarks/reports/hyperflare-comparison-20261221.md#what-the-bit-width-explains)). Model files: 386 GiB against 309 GiB (332 GB).
- **Sampling:** Hyperflare's core fixes temperature 1, top-p 1: its "T = 0" rows are sampled. White Whale's and vLLM's
  harness rows are mostly greedy, which favours White Whale's lookup drafter
  ([sampling](#sampling-greedy-and-t--1)). Every row states its sampling per engine.
- Hyperflare was measured with this repository's harness over its OpenAI API; **White Whale and vLLM were not re-run**
  (the columns above: 2026-12-21, 2026-12-20, 2026-12-16).

| | |
|---|---|
| Hyperflare measured | 2026-12-21 20:48 – 23:27 PST (session hyperflare-tiers-20261221): the suite (runs H1, H2), the decode matrix (HM1, HM2), llm-inference-bench (H1's boot), four fresh boots |
| Runtime | `ghcr.io/local-inference-lab/flare:0.7.5-lil-dcp` (`sha256:ee4857382a78`, the model card's image; NVIDIA hyperflare-inference revision `8fee68f4`) |
| Core | [`local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE) branch `gb202`, commit `be569936ac21`, core `gb202-tp1+tp2-202612181442` |
| Launch | the card's 2× 96 GB recommendation (`--deployment gb202-tp2-pool --pool-vram 76G --pool-ram 24G`, Engram from disk with a 16G cache, MTP 7 adaptive, `--max-concurrency 16`) with KV cache tiers sized like White Whale's: `--prefix-cache-memory 54G --prefix-cache-disk /prefix --prefix-cache-disk-limit 192G`, `--kv-cache-extend` not passed; plus `--bypass-performance-check` ([full command](HYPERFLARE.md#5-running-hyperflare-on-this-hardware), [tier choice](benchmarks/reports/hyperflare-tiers-comparison-20261221.md#tier-choice)) |
| Host | the same workstation, GPUs and settings (225 W CPU cap, stock GPU clocks); without the NVIDIA driver options flare's PCIe preflight asks for (Hyperflare may be faster with them, untested) |
| Before | the model card's tiers (`--prefix-cache-memory 12G`, no disk tier), session hyperflare-20261221: only the six cached essays changed (91 → 0.70 s); every other row within −9 to +14 % ([old against new](benchmarks/reports/hyperflare-tiers-comparison-20261221.md#all-suite-rows)) |
| Records | [session record](benchmarks/reports/hyperflare-tiers-comparison-20261221.md) · [raw data](benchmarks/results/agents/hyperflare-tiers-20261221/) · [per-row JSON](benchmarks/results/agents/hyperflare-tiers-20261221/headline.json) · [card-tier session](benchmarks/reports/hyperflare-comparison-20261221.md) |

**Summary.** Hyperflare leads the community benchmark (all at T = 1) in every cell, prefill, long-context decode, T = 1
decode, exact repeats and restores, agent-turn first tokens and boot. White Whale leads every first token where a new
prompt changes inside the last message, and decode at ~25k–32k from C2 on and at short context C4–C6, but those decode
rows are greedy on White Whale against T = 1 on Hyperflare. Several of Hyperflare's leads are far larger than the bit
width explains.

### llm-inference-bench

[local-inference-lab/llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) 0.9.2, the
`lil-bench` profile (C1, C2, C4, C6 × contexts 0, 64k, 128k; reasoning prose, 99 % thinking, cut at 2,048 tokens), the
same command for all three, one run each.

- **The like-for-like sampling comparison:** the decode requests send no temperature, so every engine samples at its
  default T = 1 (Hyperflare: fixed; White Whale: [API.md](API.md); vLLM: its own default, the pack has no
  `generation_config.json`).
- Its GSM8K mode requests T = 0: White Whale and vLLM decode greedily there, Hyperflare still samples.

| Engine | Run |
|---|---|
| Hyperflare | Run H1's boot, after the suite ([session hyperflare-tiers-20261221](benchmarks/reports/hyperflare-tiers-comparison-20261221.md#llm-inference-bench)) |
| White Whale | Production as it serves (`white-whale:9aa9b52`, production settings), 2026-12-21 19:23 PST ([report](benchmarks/reports/llm-inference-bench-prod-20261221.md)): the tool's own aggregate, within 0.1 % of its server-side (Prometheus) validation in every cell |
| vLLM | [Session llm-inference-bench-20261221](benchmarks/reports/llm-inference-bench-20261221.md) |

Aggregate decode tok/s (T = 1 on all three):

| Context | Hyperflare (2.65 bpw) C1 / C2 / C4 / C6 | White Whale (3 bpw) C1 / C2 / C4 / C6 | vLLM (3 bpw) C1 / C2 / C4 / C6 |
|---|---:|---:|---:|
| 0 | **230 / 355 / 530 / 650** | 151 / 233 / 339 / 402 | 89 / 135 / 169 / 191 |
| 64k | **236 / 361 / 525 / 633** | 143 / 223 / 320 / 388 | 100 / 137 / 174 / 197 |
| 128k | **230 / 356 / 522 / 647** | 146 / 225 / 328 / 390 | 101 / 131 / 164 / 202 |
| Cold prefill 32k / 128k (tok/s) | **22,128 / 23,112** | 14,518 / 16,163 | 13,166 / 13,717 |
| GSM8K-200, C6 (White Whale and vLLM greedy, Hyperflare T = 1) | 96.5 % | 96.0 % | 95.5 % |

- Hyperflare leads all 12 decode cells by 52–66 % over White Whale: much more than the 3–9 % the bit width covers.
  Prefill: +52 / +43 %.
- White Whale leads vLLM in all 12 cells by 43–111 %, prefill by 10 / 18 %.
- GSM8K-200: White Whale from session llm-inference-bench-20261221 (v1.5.0); the production run's GSM8K did not fit its
  time budget. Level within the interval.
- Earlier White Whale columns (before its usage fix, and a run with harness test pins) are recorded in
  [session bench-compat](benchmarks/reports/bench-compat-20261221.md#earlier-white-whale-numbers-from-the-tool) and
  [llm-inference-bench-prod](benchmarks/reports/llm-inference-bench-prod-20261221.md#against-the-pinned-run).

### Headline against Hyperflare

This repository's harness. Means of two runs per engine; Δ = (Hyperflare − White Whale) ÷ White Whale (time rows:
negative = Hyperflare faster; rate rows: positive = Hyperflare faster); bold marks the leader of the three, nothing
within 2 %. vLLM: V1 for prefill rows, else the V1 / V2 mean.

| Measure | Sampling | Hyperflare (2.65 bpw) | White Whale (3 bpw) | vLLM (3 bpw) | Δ Hyperflare vs White Whale |
|---|---|---:|---:|---:|---:|
| Cold prefill 60k (tok/s) | prompt only | **20,752** | 15,938 | 15,446 (V1) | +30 % |
| Cold prefill 196k (tok/s) | prompt only | **22,114** | 16,131 | 15,202 (V1) | +37 % |
| Cold prefill 505k (tok/s) | prompt only | **21,989** | 15,454 | 14,130 (V1) | +42 % |
| Cold TTFT 60k (s) | prompt only | **2.90** | 3.77 | 3.89 (V1) | -23 % |
| Cold TTFT 196k (s) | prompt only | **8.85** | 12.13 | 12.87 (V1) | -27 % |
| Cold TTFT 505k (s) | prompt only | **22.97** | 32.69 | 35.75 (V1) | -30 % |
| Warm exact-repeat TTFT 505k (s) | prompt only | **0.093** | 0.123 | 0.399 | -24 % |
| Six-client 404k prime, last first token (s) | prompt only | **115.9** | 155.7 | 195.1 (V1) | -26 % |
| C1 404k decode (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | **444.4** | 317.5 | 287.7 | +40 % |
| C6 404k decode (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | **725.0** | 589.3 | 429.7 | +23 % |
| 25.6k edits C1 (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | 425.0 | **454.7** | 290.6 | -7 % |
| 25.6k edits C6 (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | 833.4 | **877.9** | 578.0 | -5 % |
| 25.6k edits C6, median first token (s) | White Whale and vLLM greedy, Hyperflare T = 1 | 7.13 | **0.26** | 0.59 | 27× longer |
| Short coding decode C4 (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | 584.8 | **830.8** | 576.4 | -30 % |
| Short coding decode C6 (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | 710.2 | **878.0** | 658.1 | -19 % |
| 400k essays decode, cold pass (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | **521.3** | 318.6 | 147.9 | +64 % |
| 400k essays, restore six cached contexts (s) | prompt only | **0.70** | 0.84 | 1.38 | -16 % |
| Planning C1, requested T = 0 (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | **297.0** | 196.7 | 198.9 | +51 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | all T = 1 | **277.6** | 187.0 | 186.8 | +48 % |
| Planning C3, T = 1, aggregate (tok/s) | all T = 1 | **372.2** | 292.5 | 302.4 | +27 % |
| Default set C1, requested T = 0 (tok/s) | White Whale and vLLM greedy, Hyperflare T = 1 | 345.2 | **515.1** | 315.7 | -33 % |
| Default set C1, T = 1 (tok/s) | all T = 1 | **344.3** | 227.3 | 244.7 | +51 % |
| Agent turns, tool, median TTFT (s) | White Whale and vLLM greedy, Hyperflare T = 1 | **0.082** | 0.144 | 0.178 | -43 % |
| Agent turns, user, median TTFT (s) | White Whale and vLLM greedy, Hyperflare T = 1 | **0.110** | 0.193 | 0.249 | -43 % |
| 400k needles (hits of 5) | White Whale and vLLM greedy, Hyperflare T = 1 | 5 | 5 | 5 | +0 % |
| Boot to serving (s) | prompt only | **35** | 79 | 324 | -56 % |

- **Before (card tiers):** the six cached essays took 90.96 s to restore (a White Whale win then); the RAM tier
  (12G) could not hold six ~401k contexts.
- **Lost tasks:** Hyperflare rejects a history with a truncated tool call (HTTP 400) that the other two accept: 3 and 4
  client failures in H1 / H2; default set T = 0 lost 1 / 2 of 5 tasks, C3 11 / 10 of 12 measured, planning T = 1 seed
  20261210 H2 none ([details](benchmarks/reports/hyperflare-tiers-comparison-20261221.md#all-suite-rows)).

### Greedy against T = 1 (Hyperflare)

Which rows are greedy and why it matters: [Sampling](#sampling-greedy-and-t--1). Against Hyperflare:

- **Every decode row White Whale leads is greedy on White Whale against T = 1 on Hyperflare.** On every row where all
  engines sampled at T = 1 (planning, default set T = 1, llm-inference-bench) Hyperflare leads.
- The matrix and edit rows were not re-run at T = 1 (not scheduled).

### Quality against Hyperflare

| Check | Hyperflare (2.65 bpw, T = 1) | White Whale (3 bpw, greedy) | vLLM (3 bpw, greedy) |
|---|---:|---:|---:|
| GSM8K first 200 (thinking off) | 98.5 % | **99.0 %** | 98.5 % |
| HumanEval 164 (thinking off) | 94.5 % | **98.2 %** | 97.6 % |
| GSM8K-200, llm-inference-bench (requests T = 0) | 96.5 % | 96.0 % | 95.5 % |
| Needles 400k (hits of 5) | 5 | 5 | 5 |
| Short-context sweep, tool calls, image input | 11 / 11, OK, 4 / 4 | 11 / 11, OK, 4 / 4 | 11 / 11, OK, 4 / 4 |

- Hyperflare's probe ran after H2 (197 / 200, 155 / 164). HumanEval 155 against 161 is 6 items; the Wilson 95 %
  intervals overlap (89.9–97.1 % against 94.8–99.4 %). T = 1 sampling and the lower bit width are confounded.
- The two Hyperflare sessions differed by +1 / −3 items with the same weights and sampler (T = 1 spread).

### Decode matrix against Hyperflare

Aggregate decode tok/s (the [matrix fixture](#decode-by-concurrency-and-context); White Whale greedy, Hyperflare T = 1):

| Context | | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---:|---:|---:|---:|---:|---:|
| ~4k | Hyperflare (2.65 bpw) | **451** | **650** | 684 | 797 | 858 | 899 |
|  | White Whale (3 bpw) | 423 | 598 | **717** | 796 | 856 | 902 |
|  | Δ | +7 % | +9 % | -5 % | +0 % | +0 % | -0 % |
| ~25k | Hyperflare (2.65 bpw) | 446 | 476 | 548 | 582 | 720 | 694 |
|  | White Whale (3 bpw) | 450 | **615** | **732** | **814** | **875** | **869** |
|  | Δ | -1 % | -23 % | -25 % | -28 % | -18 % | -20 % |
| ~32k | Hyperflare (2.65 bpw) | 418 | 429 | 502 | 558 | 614 | 669 |
|  | White Whale (3 bpw) | **603** | **634** | **683** | **749** | **800** | **811** |
|  | Δ | -31 % | -32 % | -27 % | -25 % | -23 % | -18 % |
| ~128k | Hyperflare (2.65 bpw) | 409 | n/a | n/a | n/a | n/a | n/a |
|  | White Whale (3 bpw) | **456** | 524 | 632 | 706 | 760 | 728 |
|  | Δ | -10 % | - | - | - | - | - |
| ~400k | Hyperflare (2.65 bpw) | 422 | n/a | n/a | n/a | n/a | n/a |
|  | White Whale (3 bpw) | 423 | 495 | 594 | 663 | 687 | 687 |
|  | Δ | -0 % | - | - | - | - | - |

- **n/a:** no measured wave passed the fixture's overlap rule. In every wave one client's prompt changes inside its
  last user message; Hyperflare reuses message checkpoints only, so that client re-prefills its whole context
  (`cached_tokens` 1), and at ~128k / ~400k that outlasts the other streams' decode. Tier size does not change it.
- At ~25k–32k the same re-prefill spreads first tokens by 1.8–8.1 s inside the aggregate window; per client (from
  each client's own first token) Hyperflare is 7–26 % behind there.

### Where White Whale trails Hyperflare

1. **Prefill:** cold single prompts 23–30 % longer TTFT, the six-client prime 26 %; the format (TrellisMX codes map to
   FP4 / FP8 tensor-core formats, EXL3 codes must be decoded) may explain part of it; not measured separately.
2. **T = 1 decode:** llm-inference-bench every cell (−34 to −40 % of Hyperflare's rate); planning C1 187 against 278
   tok/s, C3 292 against 372, default set 227 against 344.
3. **Long-context decode, even greedy:** C1 / C6 404k 318 / 589 against 444 / 725 tok/s; the 400k essays 319
   against 521 tok/s.
4. **First tokens on exact prefixes and agent turns:** tool / user turns 0.144 / 0.193 against 0.082 / 0.110 s;
   restoring six cached ~401k contexts 0.84 against 0.70 s.
5. **Boot:** 79 against 35 s.

White Whale leads Hyperflare on prompts that change inside the last message (25.6k edits 0.26 against 7.13 s first
tokens; ~128k / ~400k concurrent cells not measurable on Hyperflare), on sampling control (greedy, any temperature),
on histories with truncated tool calls, and on the Anthropic API. Its decode leads (matrix ~25k–32k from C2, short
decode C4 / C6, the default set at T = 0) are greedy against T = 1.

## How the engine got here

White Whale's C1 and C6 decode rates rose in three stages, its cold prefill in Phase L. Each change was A/B-gated, with
bit-identical outputs except decode-KV reuse (a new output class, quality-gated).

| Stage | Where it stood |
|---|---|
| Start: the r68c image, 2026-12-05/06 (the ledger's first C1 404k measurements) | about 220 tok/s (C1), 276–303 tok/s (C6) |
| Rounds r68c–r82 | the 2026-12-08 numbers ([benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-08-comparison-r82-three-runs-per-engine)) |
| The sessions of Phases H and I ([FINDINGS.md](FINDINGS.md)) | session cmp-1214's numbers, 2026-12-15 ([benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-15-comparison-session-cmp-1214-1214-pack-two-runs-per-engine)) |
| Phase L: cold prefill, three rounds (2026-12-17 to 12-19) | the 2026-12-20 numbers ([benchmark history](docs/notes/benchmark-history.md#benchmarksmd-2026-12-20-comparison-session-cmp-20261220-1214-pack-two-runs-per-engine)) |
| Phase L round 4, the prime fix (v1.4.0) and decode-KV reuse (v1.5.0), 2026-12-20/21 | the numbers above |

The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return;
- the seven prompt-path settings of Phase L (v1.4.0: sync diet with the prime fix, owner-chain fusion, route read-back
  by SM stores, hot-before-cold, the early x push, the deferred checkpoint decoder, the `wq_b` epilogue;
  [CHANGELOG](CHANGELOG.md#v140));
- decode-KV reuse for requests that extend the engine's own answer (v1.5.0;
  [session reuse-decode-kv](benchmarks/reports/reuse-decode-kv-20261220.md)).

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](docs/notes/idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.
