# Session cold-prefetch-copy-hide: cold-expert prefetch a layer ahead, with and without copy hiding (2026-12-17 13:23 – 14:36 PST host clock)

> Record copied to main 2026-12-20; code and raw data stay on branch `experiment/cold-prefetch-copy-hide` (not merged).

GPU session for the prompt-path lever "upload each layer's cold experts a layer ahead, then re-enable the r80 copy
hiding". For whoever works on cold prefill (TTFT against vLLM). Design, profile and mechanism:
[cold prefetch note](../../docs/notes/cold-prefetch-copy-hide-2026-12-17.md).

Code: branch `experiment/cold-prefetch-copy-hide` from `origin/main` `11c29c75` (worktree
`/home/theo/src/ww-cold-prefetch`); image `white-whale:f02174e` (branch commit `f02174e3`, `LATEST=0`). Plan:
[cold-prefetch-copy-hide](https://github.com/theogravity/white-whale/blob/experiment/cold-prefetch-copy-hide/benchmarks/harness/plans/cold-prefetch-copy-hide.md). Raw data:
[results/agents/cold-prefetch-copy-hide-20261217/](https://github.com/theogravity/white-whale/tree/experiment/cold-prefetch-copy-hide/benchmarks/results/agents/cold-prefetch-copy-hide-20261217/) (`prof/` step 1,
`bracket/` the arms; nsys captures stay in `/tmp`, they embed the key).

**Verdict:**

- **The premise does not hold.** A layer's cold set is not static: ~640 of the 2,108 cold-plan experts of layers
  0–20 get rows in a 12,288-row chunk (~16 per layer per GPU). The built flag therefore predicts each layer's set from
  the previous chunk ([note §2](../../docs/notes/cold-prefetch-copy-hide-2026-12-17.md#2-is-the-cold-set-of-a-layer-static-no)).
- **The prediction is good, the timing is not.** 70 % of the cold uploads arrive prefetched, 82 % of the prefetched
  experts are read. But uploads moved into the attention / owner-only window slow that window's peer copies, so
  TTFT gets worse ([section 3](#3-why-it-is-slower)).
- **Results** (mean of two seeds; controls C1 / C2):

  | Arm | 60k TTFT | 196k TTFT | vs controls (60k / 196k) |
  |---|---:|---:|---|
  | C1, C2 (flags off) | 4.62 / 4.56 s | 14.83 / 14.36 s | — |
  | X1 prefetch | 4.88 s | 15.30 s | +6.3 % / +4.8 % |
  | X2 prefetch + copy hide | 4.80 s | 15.46 s | +4.5 % / +5.9 % |
  | X3 copy hide alone | 4.58 s | 14.74 s | −0.2 % / +1.0 % |

- **Identity:** every arm's four cold-prompt content and reasoning hashes equal C1's and session cmp-1214's; planning
  greedy `61da3309f2d4` on X1, X2, X3. GPU test: [section 4](#4-gpu-identity-test).
- **Rejected; production unchanged.** The win gate (≥ 4 % lower TTFT at 60k and 196k) fails on every arm; X1 and X2
  regress beyond the control spread (C1 → C2 −3.2 % at 196k). Not run: the 505k prompt and the decode check (no arm
  passed).
- **Xid 0 → 0** on every boot. CPU cap 225 W, GPU clocks stock (600 W limit, max SM 3090 MHz), recorded per arm.

## 1. Step 1: fresh per-chunk profile on production

One cold 196k prompt on `white-whale:latest` (`c39f589`), 8 s nsys window, 8 full chunks at 74k–160k
([note §1](../../docs/notes/cold-prefetch-copy-hide-2026-12-17.md#1-fresh-profile-one-cold-196k-prompt-on-production)):

| Per 12,288-row chunk | ms |
|---|---:|
| Wall | 900 |
| Both GPUs busy / GPU 0 alone / GPU 1 alone | 369 / 243 / 125 |
| Neither busy (of which a copy runs) | 163 (123) |
| P2P 0→1 link / exposed | 122.7 / 63.3 |
| P2P 1→0 link / exposed | 119.4 / 47.6 |
| Cold uploads GPU 0 / GPU 1 (13.3 MB each) | 354 / 318 copies, 83.8 / 73.9 ms link, 12.2 / 12.1 ms exposed |

Since r78: the indexer fell from 132 / 142 ms to 28 / 36 ms per chunk (indexer v2), inter-chunk gaps are ~0 except at
checkpoints (async stores), P2P 1→0 exposure 54.4 → 47.6 ms (sliced Engram return). Neither-busy time is unchanged
(156–163 ms).

## 2. Arms

| Arm | Settings | 60k s1 / s2 | 196k s1 / s2 | 196k tok/s | Prefetched / hits / late / unused | Min free MiB in the prompts (GPU 1 / GPU 2) |
|---|---|---|---|---:|---|---|
| C1 | off | 4.58 / 4.66 | 14.80 / 14.86 | 13,194 | — | 624 / 740 |
| X1 | `WW_COLD_PREFETCH_LAYERS=1` | 4.86 / 4.90 | 15.34 / 15.25 | 12,795 | 26,624 / 21,854 / 9,261 / 4,860 | 678 / 730 |
| X2 | + `WW_PREFILL_COPY_HIDE=1` | 4.82 / 4.77 | 15.61 / 15.31 | 12,659 | 26,900 / 22,122 / 9,599 / 4,862 | 1,118 / 592 |
| X3 | `WW_PREFILL_COPY_HIDE=1` | 4.61 / 4.55 | 14.77 / 14.71 | 13,280 | — | 658 / 208 |
| C2 | off | 4.59 / 4.53 | 14.41 / 14.32 | 13,625 | — | 1,012 / 66 |

- Seeds `602041` / `5817` (~60k) and `602042` / `5818` (~196k), each after a 5k warm-up; one cold boot per arm, in this
  order; image `white-whale:f02174e` for all.
- Counters are the `/metrics` `cold_prefetch` deltas over the four timed prompts. `short` was 0 (the 256-slot ring
  never ran out).
- VRAM floor: the prefetch reuses the existing cold ring (no new allocation). The per-arm minimum free VRAM over the
  timed prompts varies 66–1,118 MiB across arms, controls included; no prefetch effect is visible. During X1's
  planning run GPU 1 dipped to 62 MiB (the controls ran no planning).
- Arm table: `bracket/table.txt`; script `table.py`.

## 3. Why it is slower

nsys light (8 s from +5 s into one cold 196k prompt, seed `700001`; N1 = X1, N2 = X2, N3 = X3 settings; P1 = the
step-1 production capture as the control):

| ms per chunk | P1 (off) | N1 prefetch | N2 prefetch + hide | N3 hide |
|---|---:|---:|---:|---:|
| Wall | 900 | 952 | 948 | 915 |
| Neither busy | 163 | 217 | 186 | 163 |
| Copy-only | 123 | 174 | 124 | 98 |
| H2D GPU 0 link / exposed | 88 / 16 | 122 / 21 | 126 / 11 | 124 / 38 |
| H2D GPU 1 link / exposed | 75 / 13 | 155 / 69 | 159 / 73 | 90 / 24 |
| P2P 0→1 link / exposed | 123 / 63 | 146 / 71 | 144 / 20 | 151 / 44 |
| P2P 1→0 link / exposed | 119 / 48 | 181 / 96 | 182 / 95 | 119 / 44 |
| Cold uploads in this GPU's expert kernels (GPU 0 / 1) | 32 / 35 | 6 / 8 | 6 / 6 | 31 / 33 |

- The prefetch did what it was built for: the cold uploads left the expert phase (32–35 → 6–8 ms of overlap with
  expert kernels per GPU).
- In their new window they collide with the attention phase's peer traffic. P2P 1→0 (attention-output halves,
  `wo_b` half, Engram return) takes 181 ms instead of 119 ms of link time per chunk, and exposed 96 instead of 48.
  GPU 1's uploads run at about half their usual rate (155 ms for ~370 copies against 75 ms for ~320).
- There is no NVLink: peer copies and pinned-host reads share the host's PCIe fabric. Today's expert-phase window has
  no peer traffic beside the uploads (step 1: 0 ms of overlap), which is why the uploads hide there.
- The unused predictions (18 %) add ~15 % more upload bytes.
- Copy hiding (N2, N3) cuts P2P 0→1 exposure (63 → 20 ms with the prefetch, → 44 ms alone), as in r80. Without the
  prefetch it again pushes the x copy onto the uploads (H2D exposed 16 / 13 → 38 / 24 ms): net flat in the timed arms,
  as in r80.

## 4. GPU identity test

`batch::tests::cuda_cold_prefetch_matches` (3 × 12,288 + 77 tokens, lead 0 / 1 / 2 / 0 on one model after a discarded
pass, tokens + KV + DSpark snapshots), run after the bracket from the branch tree `bb9973c2` (test-only changes after
the image's `f02174e3`). Production settings except two:

- a 336-expert subset plan (`cold-test-plan.json`, layers 0–20): the production plan's 61 GiB of pinned cold experts
  exceed the build wrapper's 32 GiB test cap, as in session cmp-1214;
- `WW_HOT_PIN` unset: the pinned hot set does not fit beside a small plan.

- First run (13:59): the two off arms differed. The first prompt after the model load took the rank-shard path
  (`rank shards dropped: 47.9 GiB` after it), the later arms the full-slot path. Fixed in the test with a discarded first
  pass (`bb9973c2`).
- Second run (14:38–14:44): **passed**. Tokens and KV + DSpark snapshots at every checkpoint identical at lead 0 / 1 /
  2 / 0; counters lead 1: 186 prefetched, 141 hits, 127 late, 44 unused; lead 2: 284 / 222 / 46 / 62; the off arms
  counted nothing. Log: `gpu-test/G.log`.

## 5. Production

Production was stopped and restored by the harness restore trap for each driver run (13:23, 13:40, 13:42, 13:47,
13:53, 14:01–14:36, 14:38–14:45). At the end: container `white-whale` on `white-whale:latest` (`c39f589`, image id
`sha256:817c0ef03ff6`), `tools/ww status` healthy, `/health` 200, one chat request answered; Xid 0;
`white-whale:latest` not moved, `white-whale:f02174e` not rolled.
