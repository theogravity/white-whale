# Hyperflare with White Whale-matched KV cache tiers, session hyperflare-tiers-20261221 (2026-12-21)

One GPU session on the benchmark workstation, 2026-12-21 20:48 – 23:27 PST: session
[hyperflare-20261221](hyperflare-comparison-20261221.md) re-run with Hyperflare's KV cache tiers sized like White
Whale's production tiers instead of the model card's. For readers of that report and of
[BENCHMARKS.md](../../BENCHMARKS.md); it answers whether the card's cache size, not the engine, caused Hyperflare's
cache-dependent losses.

> **Not a like-for-like weight comparison.** Hyperflare runs Local Inference Lab's **2.65-bit TrellisMX** core; White
> Whale runs the **3-bit EXL3** pack of the same DeepSeek V4.1 Flash 1214 weights. Per decoded token that is ~3–9 %
> fewer weight bytes for Hyperflare. Hyperflare's core **fixes sampling at temperature 1**: its "T = 0" rows are
> sampled; White Whale's are greedy. White Whale and vLLM were **not re-run**: White Whale's rows are session
> cmp-20261221 ([report](final-native-vs-vllm-20261221.md)), the values the earlier Hyperflare report used.

Code: branch `session/hyperflare-tiers-20261221` from `origin/main` `901c860e` (worktree
`/home/theo/src/ww-hyperflare-tiers`). Raw data:
[results/agents/hyperflare-tiers-20261221/](../results/agents/hyperflare-tiers-20261221/). CPU socket power cap
225 W and stock GPU settings, recorded before every run and unchanged.

**Verdict:**

- **The essays restore was the cache size.** Six cached ~401k contexts re-sent unchanged: **0.70 s** (was 91 s with the
  card's tiers; White Whale 0.84 s). The second-pass decode follows: 525 tok/s (was 322; White Whale 338).
- **The 25.6k edits and the decode matrix are not the cache size.** Both still re-prefill: 25.6k edits median first
  token 7.13 s (was 7.32; White Whale 0.26 s); the matrix at ~128k / ~400k still has no valid wave at C2–C6. Hyperflare
  reuses nothing when a prompt changes inside the last user message (`cached_tokens` 1), whatever the tier size.
- **Everything else is level with the card configuration** within the runs' spread: prefill, prime, 404k decode,
  planning, agent turns, llm-inference-bench (−2.2 to +1.8 % per cell).
- **White Whale wins that remain** ([list](#white-whale-wins-that-remain)): the 25.6k edits (first token, C1 / C6
  decode), short-context decode at C4 / C6, the decode matrix at ~25k–32k with C ≥ 2 and ~32k / ~128k C1, every
  ~128k / ~400k matrix cell with C ≥ 2 (not measurable on Hyperflare), and the greedy default set.
- **Host RAM:** peak 121.8 GiB used of 246 GiB (the Hyperflare container 103.5 GiB); the cap is 230 GiB (host RAM
  − 16 GiB). The earlier session peaked at ~83 GiB.
- **No faults:** Xid 0 before and after every boot; no fatal log line; production restored at 23:27, healthy.

## Tier choice

White Whale's production tiers (`~/llm/models/white-whale.yml`): live KV swap 48 GiB RAM + 128 GiB disk, prefix cache
6 GiB RAM + 64 GiB disk, both disk tiers on `/home` (PCIe 5 NVMe). In all: **54 GiB RAM + 192 GiB disk**.

Hyperflare's cache flags (`flare` 0.7.5 CLI source; sizes in binary units, `54G` = 54 GiB):

| Flag | Role |
|---|---|
| `--prefix-cache-memory SIZE` | host RAM for prefix checkpoints and prepared inputs |
| `--prefix-cache-disk DIR`, `--prefix-cache-disk-limit SIZE` | the prefix tier on disk |
| `--kv-cache-extend auto\|off\|ram\|TOKENS` | online KV beyond VRAM in host-backed CUDA VMM; idle checkpoints demote there |
| `--lossless-kv-compression cpu\|gpu` | compresses checkpoints at the VRAM ↔ RAM boundary; White Whale has no equivalent, left off |

The natural mapping, White Whale's swap RAM onto `--kv-cache-extend` and its prefix RAM onto
`--prefix-cache-memory`, failed in four smoke boots
([`smoke/`](../results/agents/hyperflare-tiers-20261221/smoke/), [`smoke.sh`](../results/agents/hyperflare-tiers-20261221/smoke.sh)):

| Boot | Extend flag | Prefix memory | VRAM KV tokens | Host KV tokens | Snapshot slots | Expert pool VRAM | Result |
|---|---|---:|---:|---:|---:|---:|---|
| Card (session hyperflare-20261221) | not passed | 12G | 7,077,888 | 0 | 1,178 | 152 GiB | the reference |
| S1 | `21500000` | 6G | 3,538,944 | 17,961,088 (24.1 GiB) | 341 | 152 GiB | VRAM KV halved; clients not run (no key file in the new worktree) |
| S2 | `39300000` (~48 GiB) | 6G | 131,072 | 39,169,024 (52.5 GiB) | 9,298 | 148 GiB | cold 401k essay 38.2 s (S4: 21.6 s), decode 141 tok/s (S4: 218); stopped |
| S3 | `auto` | 54G | 131,072 | 26,453,376 (35.5 GiB) | 6,289 | 152 GiB | "limited by pinned device KV VRAM"; stopped before clients |
| **S4 (this session)** | **not passed** | **54G** | **6,946,816** | **0** | **1,147** | **152 GiB** | see below |

- **Any explicit `--kv-cache-extend` value**, `auto` included, moved online KV into host VMM and shrank the VRAM KV:
  to half at 24 GiB of host KV, to 0.13M tokens at 48 GiB. With KV in host RAM a cold 401k prompt took 1.8× as long
  and decoded at 0.65× the rate. Left out, the flag keeps the card's behaviour: no host KV pages.
- So this core has no usable host-RAM live-KV tier comparable to White Whale's swap RAM tier. Its VRAM KV (6.9M tokens)
  already holds what White Whale's swap tier is for (six 404k sessions are 2.4M tokens), and its prefix tier restores
  finished contexts.
- **Chosen:** all 54 GiB of RAM to `--prefix-cache-memory 54G` (flare reports 47.5 GiB of checkpoint slots plus a
  6.8 GiB prepared-input limit; the card's 12G was 10.5 + 1.5), all 192 GiB of disk to
  `--prefix-cache-disk /prefix --prefix-cache-disk-limit 192G` on `/home`, `--kv-cache-extend` not passed, no
  compression. Everything else is the card configuration of the earlier session.
- **Cost:** VRAM KV 6.95M against 7.08M tokens (−1.9 %), snapshot slots 1,147 against 1,178, boot to serving 35 against
  30.5 s (flare populates and registers the pinned 54 GiB at boot: 3.4 + 1.0 s).

### Smoke S4

One boot, untimed for the tables (`smoke.sh`, the suite's essay client `long_ctx.sh WORDS=127000`, seed 4242):

| Step | Prime (s) | Where the prompt came from |
|---|---:|---|
| e1: one cold ~401k essay | 21.6 | cold |
| e1r: the same essay re-sent unchanged | 0.072 | VRAM (`flare_cache_hits_total`) |
| e6: the six essays | 92.0 | five cold, the first cached |
| x6, p6: six other essays (seed 999) and the suite's six-client 404k prime | 110.4, 111.8 | cold (~4.8M more tokens, more than the VRAM KV holds besides the essays) |
| e6r: the six essays re-sent unchanged | **0.716** | host RAM tier: 12 `flare_host_cache_restores_total{tier="dram"}` |

## Setup

As session hyperflare-20261221 ([setup](hyperflare-comparison-20261221.md#setup)): same image
(`ghcr.io/local-inference-lab/flare` `sha256:ee4857382a78`, `flare 0.7.5-lil-dcp`), core
(`/mnt/models/dsv41-flash-1214-trellismx-2.65-flare`, kept), GPUs 1 and 2, `--bypass-performance-check`, fixtures,
seeds, order and client adaptations. The harness is that session's, unchanged except:

| Change | Detail |
|---|---|
| Hyperflare arguments ([`hf_lib.sh`](../results/agents/hyperflare-tiers-20261221/hf_lib.sh)) | `--prefix-cache-memory 54G` (was 12G); added `--prefix-cache-disk /prefix --prefix-cache-disk-limit 192G` |
| Prefix disk tier | `~/.cache/flare-hyperflare/prefix` bind-mounted at `/prefix`, owned by the invoking user, emptied before every boot (a fresh tier per boot, as the White Whale harness does) |
| Paths | the new worktree and results directory |
| Driver ([`session.sh`](../results/agents/hyperflare-tiers-20261221/session.sh)) | a smoke run type (`S*`) and a host-RAM sampler: `free -m` every 10 s into `mem.log` |

Runs: H1 (suite + llm-inference-bench), HM1 (decode matrix), H2 (suite + quality), HM2 (decode matrix): four fresh
boots, two per fixture as before. The probes P0–P3 of the earlier session (API shapes, untimed) were not repeated: the
tiers do not change request handling.

## Host state

The driver waited for `nr_dirty` < 100k pages and IO pressure some avg10 < 1 % before every boot (no wait over 30 s).
CPU cap 225 W, LACT config `ad4424ce96036f53`, both RTX PRO 6000 Blackwell at 600 W and 3,090 MHz max SM clock:
unchanged at the start, before every run and at the end.

| Run | Time (PST) | `nr_dirty` before boot | IO pressure avg10 | Boot to serving | Peak GPU power, temperature | Median busy SM clock |
|---|---|---:|---:|---:|---|---:|
| H1 | 21:13 – 22:06 | 2,483 | 0.11 % | 35 s | 592 W, 57 °C | 2,745 MHz |
| HM1 | 22:06 – 22:23 | 452 | 0.30 % | 36 s | 591 W, 56 °C | 2,700 MHz |
| H2 | 22:23 – 23:08 | 379 | 0.00 % | 35 s | 590 W, 56 °C | 2,737 MHz |
| HM2 | 23:08 – 23:26 | 2,260 | 0.16 % | 36 s | 589 W, 56 °C | 2,704 MHz |

- **Host RAM** ([`mem.log`](../results/agents/hyperflare-tiers-20261221/mem.log), every 10 s): peak 121.8 GiB used,
  124.9 GiB available (23:20, HM2); the Hyperflare container at most 103.5 GiB (`host-state-*.txt`). Cap 230 GiB:
  ~108 GiB of margin. Swap stayed at ~8–9 GiB (unchanged from before the session).
- **Prefix tier use:** the RAM tier peaked at 28.7 GiB of 47.5 GiB (`flare_host_cache_memory_bytes`, end of the suite);
  **the disk tier was never written** (0 bytes, 0 NVMe records in every run). This suite does not exercise it.
- **VRAM:** 96.9 GiB of 97.3 GiB used on each card from boot on, as before.
- **Engram page cache:** 0.0 % resident at every snapshot, as before.

## Results

### All suite rows

Hyperflare with the card's tiers (session hyperflare-20261221, mean of H1 / H2) and with White Whale-matched tiers
(this session) against White Whale (session cmp-20261221, mean of N1 / N2). Δ = (new − other) ÷ other; time rows:
negative = new faster. Bold: the leader of the new Hyperflare and White Whale, nothing within 2 %.

| Fixture | Hyperflare (2.65 bpw), card tiers | Hyperflare (2.65 bpw), WW-matched tiers, H1 / H2 | Hyperflare (2.65 bpw), WW-matched, mean | White Whale (3 bpw) | Δ new vs card tiers | Δ new vs White Whale |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, mean of seed sets a and b) | 20,238 | 20,776 / 20,727 | **20,752** | 15,938 | +2.5 % | +30.2 % |
| Cold prefill rate 196k (tok/s) | 21,925 | 22,031 / 22,198 | **22,114** | 16,131 | +0.9 % | +37.1 % |
| Cold prefill rate 505k (tok/s) | 21,572 | 22,069 / 21,908 | **21,989** | 15,454 | +1.9 % | +42.3 % |
| Cold TTFT 60k (s) | 2.97 | 2.89 / 2.90 | **2.90** | 3.77 | -2.5 % | -23.2 % |
| Cold TTFT 196k (s) | 8.9 | 8.9 / 8.8 | **8.8** | 12.1 | -0.9 % | -27.1 % |
| Cold TTFT 505k (s) | 23.4 | 22.9 / 23.1 | **23.0** | 32.7 | -1.9 % | -29.7 % |
| Warm exact-repeat TTFT 60k (s) | 0.052 | 0.048 / 0.052 | **0.050** | 0.058 | -3.8 % | -13.9 % |
| Warm exact-repeat TTFT 196k (s) | 0.069 | 0.061 / 0.070 | **0.065** | 0.083 | -5.8 % | -21.3 % |
| Warm exact-repeat TTFT 505k (s) | 0.112 | 0.080 / 0.107 | **0.093** | 0.123 | -16.6 % | -24.4 % |
| Six-client 404k cold prime: last first token (s) | 118 | 116 / 116 | **116** | 156 | -1.6 % | -25.6 % |
| Six-client 404k cold prime: mean TTFT (s) | 117 | 115 / 115 | **115** | 156 | -1.5 % | -26.1 % |
| Six-client 404k cold prime: first client's TTFT (s) | 115 | 112 / 113 | **113** | 156 | -2.2 % | -27.5 % |
| Prime aggregate prefill rate (tok/s) | 20,579 | 20,873 / 20,953 | **20,913** | 15,564 | +1.6 % | +34.4 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 114 | 111 / 116 | **114** | 156 | -0.8 % | -27.4 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 469 | 435 / 453 | **444** | 318 | -5.3 % | +40.0 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 725 | 711 / 739 | **725** | 589 | +0.0 % | +23.0 % |
| C6 404k first token after the prime, slowest client (s) | 0.579 | 0.529 / 0.543 | **0.536** | 0.712 | -7.4 % | -24.7 % |
| C1 404k first token (s) | 0.046 | 0.043 / 0.045 | **0.044** | 0.131 | -3.5 % | -66.4 % |
| 25.6k edits C1, measured wave (tok/s) | 467 | 393 / 457 | 425 | **455** | -9.0 % | -6.5 % |
| 25.6k edits C6, measured wave (tok/s) | 844 | 849 / 817 | 833 | **878** | -1.3 % | -5.1 % |
| Six concurrent cold 25.6k edits sharing a prefix, slowest first token (s) | 8.10 | 8.13 / 7.67 | 7.90 | **2.45** | -2.5 % | +222.8 % |
| 25.6k edits C6, measured wave, median first token (s) | 7.321 | 7.018 / 7.245 | 7.131 | **0.263** | -2.6 % | +2606.7 % |
| Short coding decode C1, median of 6 waves (tok/s) | 445 | 446 / 448 | 447 | **463** | +0.4 % | -3.4 % |
| Short coding decode C4 (tok/s) | 514 | 615 / 555 | 585 | **831** | +13.7 % | -29.6 % |
| Short coding decode C6 (tok/s) | 655 | 758 / 663 | 710 | **878** | +8.4 % | -19.1 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 112 | 114 / 110 | **112** | 156 | -0.4 % | -28.3 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 526 | 497 / 545 | **521** | 319 | -1.0 % | +63.6 % |
| 400k essays pass 2: restore six cached ~401k (s) | 90.960 | 0.708 / 0.701 | **0.704** | 0.839 | -99.2 % | -16.1 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 322 | 538 / 512 | **525** | 338 | +63.1 % | +55.0 % |
| 400k needles: hits of 5 | 5 | 5 / 5 | 5 | 5 | +0.0 % | +0.0 % |
| 400k needles: mean s per request | 18.5 | 18.9 / 18.5 | **18.7** | 26.1 | +1.2 % | -28.5 % |
| Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 279 | 284 / 310 | **297** | 197 | +6.4 % | +51.0 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 287 | 281 / 274 | **278** | 187 | -3.4 % | +48.5 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | 276 | 275 / n/a | **275** | 178 | -0.5 % | +54.3 % |
| Planning C3, T = 1, aggregate (tok/s) | 362 | 397 / 348 | **372** | 292 | +2.9 % | +27.3 % |
| Default (code) set C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 332 | 356 / 334 | 345 | **515** | +3.9 % | -33.0 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 344 | 348 / 341 | **344** | 227 | +0.1 % | +51.5 % |
| Agent turns: tool turns, median TTFT (s) | 0.090 | 0.084 / 0.080 | **0.082** | 0.144 | -9.4 % | -43.3 % |
| Agent turns: user turns, median TTFT (s) | 0.113 | 0.113 / 0.107 | **0.110** | 0.193 | -2.3 % | -42.9 % |
| Agent turns: all requests, median TTFT (s) | 0.088 | 0.086 / 0.083 | **0.084** | 0.111 | -4.0 % | -23.8 % |
| Boot to serving (s) | 30.5 | 35.0 / 35.0 | **35.0** | 79.0 | +14.8 % | -55.7 % |

- **Essays restore:** both runs restored the six prompts from the RAM tier during pass 2
  (`flare_host_cache_restores_total{tier="dram"}` +18 in H1, +16 in H2: the prime and both waves of each essay). With
  the card's tiers: +3 per run (the earlier H2: 1.2M of the 2.4M prompt tokens from RAM); the rest re-prefilled. The
  RAM tier held 26.9 GiB after pass 1 (the card's 12G tier: 10.3 GiB, full).
- **25.6k edits:** every request of the C6 waves reports `cached_tokens` 1 (H1 `-c6-25k-c6.jsonl`): the edit sits at
  the end of the same user message, and Hyperflare reuses message checkpoints only. Tier size does not enter.
- **Short coding decode C4 / C6:** +13.7 / +8.4 % in the mean, carried by H1 (615 / 758; H2 555 / 663 is inside the
  earlier session's 500–529 / 648–663). The phase restored more prompts from RAM (29 / 33 against 13 / 21 DRAM
  restores by its end); the cause is not isolated.
- **Lost tasks** (HTTP 400 on a truncated tool call, as before;
  [API differences](hyperflare-comparison-20261221.md#api-differences)): default set T = 0 H1 1 of 5 measured, H2 2 of
  5; default set T = 1 H1 1 of 5; planning T = 1 seed 20261210 H2 none (the row is H1 alone); C3 H1 11, H2 10 of 12;
  agent turns H2 `ud1` none (H2 = `ud2` alone).

### Decode matrix

Hyperflare HM1 / HM2 against the card-tier runs and White Whale M1 / M2 (session cmp-20261221); fixture as in
[the earlier report](hyperflare-comparison-20261221.md#decode-matrix). Aggregate tok/s; per-client rates in the last
column.

| Context | C | Hyperflare (2.65 bpw), card tiers | Valid waves card | Hyperflare (2.65 bpw), WW-matched tiers | Valid waves new | White Whale (3 bpw) | Δ new vs card tiers | Δ new vs White Whale | Per client: new / White Whale |
|---|---:|---:|---|---:|---|---:|---:|---:|---|
| ~4k | 1 | 451 | 2 / 2 | **451** | 2 / 2 | 423 | -0.1 % | +6.6 % | 451 / 423 |
| ~4k | 2 | 613 | 2 / 2 | **650** | 2 / 2 | 598 | +6.0 % | +8.7 % | 339 / 343 |
| ~4k | 3 | 716 | 2 / 2 | 684 | 2 / 2 | **717** | -4.4 % | -4.6 % | 274 / 328 |
| ~4k | 4 | 805 | 2 / 2 | 797 | 2 / 2 | 796 | -1.0 % | +0.1 % | 224 / 276 |
| ~4k | 5 | 842 | 2 / 2 | 858 | 2 / 2 | 856 | +1.9 % | +0.3 % | 191 / 240 |
| ~4k | 6 | 889 | 2 / 2 | 899 | 2 / 2 | 902 | +1.2 % | -0.4 % | 171 / 209 |
| ~25k | 1 | 443 | 2 / 2 | 446 | 2 / 2 | 450 | +0.7 % | -0.8 % | 446 / 450 |
| ~25k | 2 | 471 | 2 / 2 | 476 | 2 / 2 | **615** | +1.0 % | -22.6 % | 315 / 369 |
| ~25k | 3 | 535 | 2 / 2 | 548 | 2 / 2 | **732** | +2.4 % | -25.2 % | 260 / 296 |
| ~25k | 4 | 586 | 2 / 2 | 582 | 2 / 2 | **814** | -0.8 % | -28.5 % | 212 / 251 |
| ~25k | 5 | 630 | 2 / 2 | 720 | 2 / 2 | **875** | +14.3 % | -17.7 % | 198 / 218 |
| ~25k | 6 | 719 | 2 / 2 | 694 | 2 / 2 | **869** | -3.6 % | -20.2 % | 171 / 184 |
| ~32k | 1 | 424 | 2 / 2 | 418 | 2 / 2 | **603** | -1.3 % | -30.6 % | 418 / 603 |
| ~32k | 2 | 467 | 2 / 2 | 429 | 2 / 2 | **634** | -8.2 % | -32.4 % | 295 / 400 |
| ~32k | 3 | 497 | 2 / 2 | 502 | 2 / 2 | **683** | +1.0 % | -26.5 % | 257 / 314 |
| ~32k | 4 | 567 | 1 / 2 | 558 | 2 / 2 | **749** | -1.6 % | -25.4 % | 231 / 260 |
| ~32k | 5 | 634 | 2 / 2 | 614 | 2 / 0 | **800** | -3.1 % | -23.2 % | 196 / 224 |
| ~32k | 6 | 640 | 1 / 0 | 669 | 2 / 2 | **811** | +4.6 % | -17.5 % | 177 / 190 |
| ~128k | 1 | 411 | 2 / 2 | 409 | 2 / 2 | **456** | -0.7 % | -10.5 % | 409 / 456 |
| ~128k | 2 | n/a | 0 / 0 | n/a | 0 / 0 | 524 | - | - | n/a / 325 |
| ~128k | 3 | n/a | 0 / 0 | n/a | 0 / 0 | 632 | - | - | n/a / 264 |
| ~128k | 4 | n/a | 0 / 0 | n/a | 0 / 0 | 706 | - | - | n/a / 219 |
| ~128k | 5 | n/a | 0 / 0 | n/a | 0 / 0 | 760 | - | - | n/a / 190 |
| ~128k | 6 | n/a | 0 / 0 | n/a | 0 / 0 | 728 | - | - | n/a / 164 |
| ~400k | 1 | 441 | 2 / 2 | 422 | 2 / 2 | 423 | -4.4 % | -0.4 % | 422 / 423 |
| ~400k | 2 | n/a | 0 / 0 | n/a | 0 / 0 | 495 | - | - | n/a / 287 |
| ~400k | 3 | n/a | 0 / 0 | n/a | 0 / 0 | 594 | - | - | n/a / 244 |
| ~400k | 4 | n/a | 0 / 0 | n/a | 0 / 0 | 663 | - | - | n/a / 209 |
| ~400k | 5 | 427 | 0 / 2 | n/a | 0 / 0 | 687 | - | - | n/a / 179 |
| ~400k | 6 | n/a | 0 / 0 | n/a | 0 / 0 | 687 | - | - | n/a / 155 |

- **Why ~128k / ~400k C2–C6 still fail:** in every measured wave one client's prompt changes inside its last user
  message; that client gets `cached_tokens` 1 and re-prefills its whole context, the others reuse theirs (HM1 ~32k C6
  wave 1: five clients 32,805 cached tokens, first token 0.39–0.45 s; one client 1 cached token, 8.09 s). At ~128k and
  ~400k that re-prefill outlasts the other streams' decode and `edit_scaling.py` rejects the wave ("streams did not
  overlap"). The unchanged warm-up waves reuse 131,127 / 399,927 of 131,129 / 399,929 tokens.
- The cells that ran are level with the card-tier runs (−8.2 to +14.3 %, most within ±5 %). ~32k C5 has two valid waves
  in HM1 only; ~400k C5 (two waves in the earlier HM2) has none.

### llm-inference-bench

H1's boot after the suite, the earlier session's command
([llm-inference-bench](hyperflare-comparison-20261221.md#llm-inference-bench)). Hyperflare only.

| Measure | Hyperflare (2.65 bpw), card tiers | Hyperflare (2.65 bpw), WW-matched tiers | Δ |
|---|---:|---:|---:|
| Cold prefill 32k (tok/s) | 22,115 | 22,128 | +0.1 % |
| Cold prefill 128k (tok/s) | 23,086 | 23,112 | +0.1 % |
| Decode, context 0, C1 / C2 / C4 / C6 (tok/s) | 231.0 / 359.2 / 521.1 / 655.1 | 230.3 / 354.8 / 529.8 / 650.2 | −0.3 / −1.2 / +1.7 / −0.7 % |
| Decode, context 64k, C1 / C2 / C4 / C6 (tok/s) | 233.5 / 369.2 / 515.3 / 638.0 | 235.7 / 361.1 / 524.8 / 633.3 | +0.9 / −2.2 / +1.8 / −0.7 % |
| Decode, context 128k, C1 / C2 / C4 / C6 (tok/s) | 230.7 / 356.1 / 517.2 / 652.6 | 229.9 / 356.2 / 521.9 / 647.2 | −0.4 / +0.0 / +0.9 / −0.8 % |
| GSM8K-200, concurrency 6 | 193 / 200 | 193 / 200 | – |

### Quality

After H2's timed phases, not timed; the earlier session's probe and needles
([quality](hyperflare-comparison-20261221.md#quality)).

| Check | Hyperflare (2.65 bpw, T = 1), card tiers | Hyperflare (2.65 bpw, T = 1), WW-matched tiers | White Whale (3 bpw, greedy) |
|---|---|---|---|
| GSM8K first 200 (thinking off) | 196 / 200 = 98.0 % | 197 / 200 = 98.5 % | **198 / 200 = 99.0 %** |
| HumanEval 164 (thinking off) | 158 / 164 = 96.3 % | 155 / 164 = 94.5 % | **161 / 164 = 98.2 %** |
| Short-context sweep, tool calls, image input | 11 / 11, OK, 4 / 4 | 11 / 11, OK, 4 / 4 | 11 / 11, OK, 4 / 4 |
| Recipe needles ~100k / ~249k / ~448k | found × 3 | found × 3 | found × 3 |
| Harness needles 400k | 5 / 5 | 5 / 5 | 5 / 5 |
| Harness needles 100k, 400 / 2,000 tokens | 4 / 5, 5 / 5 | 5 / 5, 5 / 5 | 4 / 5, 4 / 5 |

- The cache tiers do not change the weights or the sampler: the GSM8K / HumanEval differences between the two
  Hyperflare runs (+1 / −3 items) are T = 1 sampling spread. HumanEval 155 against 161 is 6 items; the Wilson 95 %
  intervals overlap (89.9–97.1 % against 94.8–99.4 %).

## What got slower

Against the card-tier runs, means of two runs each:

| Row | Card tiers | WW-matched tiers | Δ | Assessment |
|---|---:|---:|---:|---|
| Boot to serving | 30.5 s | 35.0 s | +14.8 % | real: flare populates and registers 54 GiB of pinned prefix memory at boot (3.4 + 1.0 s) |
| 25.6k edits C1 | 467 tok/s | 425 tok/s | −9.0 % | H1 393, H2 457 (card runs 452 / 482); the edits re-prefill in both configurations; T = 1 spread likely, not isolated |
| C1 404k coding decode | 469 tok/s | 444 tok/s | −5.3 % | 435 / 453 against 461 / 477: the ranges do not overlap; cause not isolated (VRAM KV −1.9 %, sampled text) |
| Matrix ~32k C2, ~4k C3, ~400k C1 | 467, 716, 441 tok/s | 429, 684, 422 tok/s | −8.2, −4.4, −4.4 % | single cells, other cells level or faster |
| Planning C1 T = 1 seed 1000 | 287 tok/s | 278 tok/s | −3.4 % | sampled text differs per run |

## White Whale wins that remain

Hyperflare (2.65 bpw) with White Whale-matched tiers against White Whale (3 bpw):

| Row | Hyperflare (2.65 bpw) | White Whale (3 bpw) | Why |
|---|---:|---:|---|
| 25.6k edits C6, median first token | 7.13 s | **0.26 s** | Hyperflare reuses message checkpoints only: an edit at the end of the same message re-prefills everything |
| Six concurrent cold 25.6k edits sharing a prefix, slowest first token | 7.90 s | **2.45 s** | White Whale computes a shared prefix once |
| 25.6k edits C1 / C6 decode | 425 / 833 tok/s | **455 / 878** | the same fixture |
| Short coding decode C4 / C6 | 585 / 710 tok/s | **831 / 878** | — |
| Decode matrix ~25k–32k, C2–C6 | 429–720 tok/s | **615–875** | −17.5 to −32.4 % aggregate; per client −7 to −26 % |
| Decode matrix ~32k C1, ~128k C1 | 418, 409 tok/s | **603, 456** | — |
| Decode matrix ~128k / ~400k, C2–C6 | not measurable | 495–760 tok/s | the re-prefill rule above |
| Default (code) set C1, "T = 0" | 345 tok/s (sampled) | **515** (greedy) | greedy code edits are where White Whale's lookup drafts accept most |
| GSM8K-200 / HumanEval-164 | 98.5 / 94.5 % (T = 1) | **99.0 / 98.2 %** (greedy) | sampling and bit width confounded; the Wilson 95 % intervals overlap ([quality](#quality)) |

- **No longer a White Whale win:** six cached ~401k contexts restored in 0.70 s against White Whale's 0.84 s (−16 %),
  and the decode after it, 525 against 338 tok/s.
- **Hyperflare's leads are unchanged** ([all rows](#all-suite-rows)): cold prefill +30 to +42 %, the six-client prime
  −26 %, C1 / C6 404k decode +40 / +23 %, essays decode +64 %, planning T = 1 +48 to +54 %, agent-turn first tokens
  −43 %, boot −56 %.

## Tier settings for daily use

From this session, for a Hyperflare rotation entry on this workstation (246 GiB host RAM, 16 GiB OS reserve):

| Flag | Value | Basis |
|---|---|---|
| `--prefix-cache-memory` | `54G` | the suite peaked at 28.7 GiB of the 47.5 GiB slots; host peak 121.8 GiB with ~108 GiB to the cap. Leaves room for longer histories |
| `--prefix-cache-disk`, `--prefix-cache-disk-limit` | a directory on `/home`, `192G` | untested here: the RAM tier never filled, so nothing reached the disk |
| `--kv-cache-extend` | **do not pass** (not even `auto`) | every explicit value moved KV into host VMM and shrank the VRAM KV to 3.5M / 0.13M tokens ([tier choice](#tier-choice)) |
| `--lossless-kv-compression` | not set | not measured |

## Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after every boot (four runs, four smoke boots) |
| Fatal, panic, CUDA error lines | none |
| Client failures | H1 3, H2 4 (the HTTP 400s); HM1 10, HM2 11 cells incomplete (the overlap rule) |
| `/home` free | 898 GiB throughout |
| Production down | 20:48 – 20:50 (S1), 20:51 – 20:56 (S2), 20:56 – 20:59 (S3), 20:59 – 21:12 (S4), 21:12 – 23:27 (the runs) |

- **Smokes S2 and S3 were stopped** by hand once their boot lines showed 0.13M VRAM KV tokens (S2 after one essay);
  each driver restored production. S1 ran without a key file in the new worktree: the server booted, the clients were
  refused; only its boot lines are used.

## Production at the end

| Item | Value |
|---|---|
| Restore | the driver's `EXIT` trap with the rotation tool, 23:26; `/health` 200 at 23:27 |
| Container / image | `white-whale` on `white-whale:latest` (`sha256:ec2bced6e087`), unchanged |
| Environment | the restored container's `WW_*` / `CUDA_*` environment equals the pre-run record |
| Chat through LiteLLM | `DeepSeek V4.1 Flash` answered "HARBOR" as asked, `finish: stop` ([production-after-chat.json](../results/agents/hyperflare-tiers-20261221/production-after-chat.json)) |
| Xid | 0 |
| Hyperflare core, prefix directory | core left at `/mnt/models/dsv41-flash-1214-trellismx-2.65-flare`; `~/.cache/flare-hyperflare/prefix` left empty |

## Raw data

[`results/agents/hyperflare-tiers-20261221/`](../results/agents/hyperflare-tiers-20261221/): `run.log`, `mem.log`,
`host-check-*.txt`, `host-settings-*.txt`, `smoke/` (S1–S4: boot lines, per-step `/metrics`), `tables-old-new.md` and
`old_new.json` ([`old_new_tbl.py`](../results/agents/hyperflare-tiers-20261221/old_new_tbl.py)), `tables-report.md`
([`report_tables.py`](../results/agents/hyperflare-tiers-20261221/report_tables.py)), `headline.json`, `quality.json`,
`matrix.json`, `matrix-cmp.json`;

- `cmp/`: per suite run `<run>.meta`, `.ambient`, `.smi.csv`, `.vram`, `.server.log.gz`, client JSONL per fixture,
  `/metrics` snapshots, `host-state-<run>-<phase>.txt`; `runs.jsonl`, `app_runs.jsonl`, `three_way.json`,
  `tables-three-way.md`, the quality outputs;
- `runs/`: per matrix run the same files and per context `<run>-<ctx>-prime.jsonl`, `-c1.jsonl` … `-c6.jsonl`;
- `llmbench/`: the tool's JSON and console output, `llmbench.json`, `tables-llmbench.md`.
