# Session collect-wait: cold-upload ordering and the prompt owner share (2026-12-19)

Record of the collect-wait bracket ([plan](../harness/plans/collect-wait.md),
[note](../../docs/notes/collect-wait-2026-12-19.md)). For whoever promotes or rejects the two levers.

## 1. Setup

| Item | Value |
|---|---|
| Time | 2026-12-19 20:30 – 21:08 PST |
| Branch / image | `experiment/collect-wait` (from `candidate/prefill-round2`), `white-whale:60f07d5` (`sha256:439439d42eef`) |
| Base of every arm | `WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1`: the controls are production's configuration since the round-2 promotion (`white-whale:d457236`) |
| Host | CPU cap 225 W (`power1_cap` 225000000), stock GPU clocks; Xid 0 → 0 over every boot |
| Arms | C1, XD (`WW_COLD_AFTER_X=1`), XS53 / XS56 (`WW_PROMPT_OWNER_SHARE=0.53` / `0.56`, `WW_BALANCE_PLAN=/plans/owner-share-1214.json`), C2; one cold boot each, empty private prefix tier |
| Prompts | `prompts.sh` items of cmp-1214: 60k `19000,602041` / `19000,5817`, 196k `62000,602042` / `62000,5818` (two seeds per size) |
| Untimed | XD: planning (`app_build.py --tasks planning`). XS53, XS56, C2: quality suite (vLLM serving repo `bench/run_quality.sh`, `tools/needles.py` 100k / 400k / 100k at 2,000 tokens) |
| Production | stopped by the harness at 20:30:05, restored by its trap at 21:08:15 (`production: up`, `white-whale:latest` = `d457236`, healthy) |

## 2. Results

Cold TTFT, mean of the two seeds (s):

| Arm | 60k | 196k | vs C1 / C2, 60k | vs C1 / C2, 196k | Content hashes | Min free VRAM in timed prompts, GPU 1 / 2 (MiB) | OOM retries in prompts |
|---|---:|---:|---|---|---|---|---:|
| C1 | 4.19 | 12.96 | — | — | equal | 516 / 920 | 1 |
| XD | 4.10 | 12.86 | −2.0 / −0.6 % | −0.7 / −0.6 % | equal | 1100 / 934 | 0 |
| XS53 | **4.02** | **12.54** | **−4.0 / −2.6 %** | **−3.3 / −3.1 %** | equal | 858 / 812 | 0 |
| XS56 | 4.03 | 12.71 | −3.8 / −2.4 % | −1.9 / −1.8 % | equal | 396 / 996 | 0 |
| C2 | 4.13 | 12.94 | — | — | equal | 790 / 890 | 0 |

- **Noise:** the controls differ by 1.4 % at 60k and 0.2 % at 196k.
- **Identity:**
  - every arm's content hashes equal session cmp-1214's (`3fc17bbcefdd`, `c9381c90daa7`, `0875c8c13364`, `9cd7e4e2545f`);
  - XD's planning `61da3309f2d4`, and XD's reasoning hashes equal the controls';
  - the share arms differ in reasoning hashes (XS53 two of four prompts, XS56 three of four), as expected: they are not bit-identical.
- **Quality (XS53, XS56, C2):** GSM8K 198 / 200 and HumanEval 161 / 164 on every arm, per item identical to N2
  (cmp-1214) and to C2. Needles 400k 5 / 5 everywhere; 100k 4 / 5 (XS53, C2) and 5 / 5 (XS56); 100k at 2,000 tokens
  5 / 5 (XS53, XS56) and 4 / 5 (C2).
- **Levers took effect:**
  - XD: `cold_after_x_groups` 18,543, `cold_after_x_inert` 0.
  - XS53: owner row share 0.469 → 0.559 (1.3 experts moved per layer).
  - XS56: 0.469 → 0.577.
  - The placement overshoots the target: the most-rows-first rule accepts a move that lands up to the deficit beyond it.
- **Scratch recoveries (whole arm, incl. the untimed phases):** XS53 572, XS56 581, C2 394 (same quality phases);
  XD 279 (planning). Pooled-scratch bursts: max 189 / 193 against C2's 188. Timed prompts: 0 on every arm but C1 (1).
- VRAM floors stay inside the controls' range (396–1100 MiB); no failed allocation.

## 3. Verdicts

| Lever | Verdict | Why |
|---|---|---|
| `WW_COLD_AFTER_X=1` | **not shown** (code kept, default off) | Exact. Faster than both controls at both sizes, but at 196k by 0.6–0.7 % and at 60k by 0.6 % against C2: inside the ~1 % noise |
| `WW_PROMPT_OWNER_SHARE=0.53` | **kept, candidate for promotion** | Faster than both controls outside the noise at 60k (−4.0 / −2.6 %) and 196k (−3.3 / −3.1 %); quality per item identical to N2 and C2; needles equal or better; no VRAM or OOM regression |
| `WW_PROMPT_OWNER_SHARE=0.56` | passes, second to 0.53 | 60k −3.8 / −2.4 %, 196k −1.9 / −1.8 %; quality identical |

- The estimate in the note (−11 to −20 ms per 900 ms chunk) was low. XS53 saves ~0.42 s per 196k prompt, ~26 ms per
  chunk. The parity split was owner-light (0.469) on these prompts, so the move did more than half the measured
  MoE-end gap.
- Not measured: 505k, warm decode with the replicas loaded (decode does not use them), planning on the share arms,
  `WW_COLD_AFTER_X=peer`, XD with the share.

## 4. Open

- Promotion of `WW_PROMPT_OWNER_SHARE=0.53` + `WW_BALANCE_PLAN=/plans/owner-share-1214.json` needs:
  - a 505k pair;
  - a warm decode guard (C1 404k, C6), because the ~1.2 GiB of replicas per GPU shrink the expert cache;
  - a planning run;
  - the prefix-tier key changes once (two new `PROMPT_NUMERICS_FLAGS` names).
- A target-aware stop rule (no overshoot) or a lower share (0.50) may do better; 0.53 landed at 0.559.
- `WW_COLD_AFTER_X`: re-measure on top of the share (the peer's earlier start moves the best share), or drop.

Raw data: [results/agents/collect-wait-20261219/](../results/agents/collect-wait-20261219/) (`bracket/table.md`,
`session.log`, per arm `.meta`, `.jsonl`, quality and needle files; server logs and VRAM samples gzipped; the scratch
prefix tier deleted).
