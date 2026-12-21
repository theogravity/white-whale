# Plan: session hyperflare-20261221 (2026-12-21)

Hyperflare (NVIDIA `hyperflare-inference`, `flare` runtime) on the same base model and the same fixtures, for a
three-way comparison with White Whale (session cmp-20261221) and vLLM (sessions cmp-20261220, decode-matrix-20261216).
For the session agent and for readers of the [report](../../reports/hyperflare-comparison-20261221.md).

- **Why:** readers ask for it. Hyperflare cannot load the Diffbot EXL3 3 bpw pack; it serves only its own prepared
  "FLARE cores". **Not a like-for-like weight comparison:** the core is Local Inference Lab's 2.65 bpw TrellisMX
  quantization of the same DeepSeek V4.1 Flash 1214 weights.
- **Branch:** `session/hyperflare-20261221` from `origin/main` `a2a18745`, worktree `/home/theo/src/ww-hyperflare`.
- **Not re-run:** White Whale and vLLM. Their rows come from the reports named above.

| Item | Value |
|---|---|
| Core | `local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`, branch `gb202`, commit `be569936ac21`, core `gb202-tp1+tp2-202612181442` (386.17 GiB), in `/mnt/models/dsv41-flash-1214-trellismx-2.65-flare` |
| Runtime | `ghcr.io/local-inference-lab/flare:0.7.5-lil-dcp` (the card's Quick Start image), pinned by digest `sha256:ee4857382a78` |
| Deployment | the card's "TP=2 Recommended (2× 96 GB)": `gb202-tp2-pool`, `--pool-vram 76G --pool-ram 24G`, Engram from disk with a 16G row cache (host < 320 GiB RAM), 12G warm prefix memory, MTP 7 drafts adaptive; launch in `results/agents/hyperflare-20261221/hf_lib.sh` |
| Port, auth | `127.0.0.1:8001` only, `--api-key-file` with the harness key (0600 file outside the repository) |

| Run | Script | Fixtures |
|---|---|---|
| H1, H2 | `arm.sh` → `cmp/final.sh` (session cmp-20261221's, the vLLM arm's client flags; engine `hyperflare`) | warm-up, six-client 404k prime, C6 / C1 404k, 25.6k edits, 100k needle hash, single prompts a / w / b (60k / 196k / 505k), short decode, 400k essays twice, 400k needles, agent turns (OpenAI route), planning and default sets; H2 adds the quality phase (not timed) |
| HM1, HM2 | `matrix.sh` (session cmp-20261221's) | the decode matrix: C1–C6 at ~4k / ~25k / ~32k / ~128k / ~400k |
| P0 | `probe.sh` | one boot before H1: API compatibility of every fixture's request shape (thinking switch, greedy, `/tokenize`, streaming usage, tools), no timing |

- **Host check before every boot:** `nr_dirty` < 100k pages and `/proc/pressure/io` some avg10 < 1 % (the download's
  writeback must have drained), Engram page-cache residency, running builds; CPU cap 225 W and stock GPU settings
  compared with the start; Xid before and after every boot.
- **Engram page cache:** the card's configuration reads Engram rows from disk; the driver evicts the core's Engram files
  from the page cache before every boot (a defined cold state) and records residency at every phase.
- **External-server path:** the vLLM runs' client flags (`--external`, `--baseline`, `--no-metrics`,
  `SERVER=external`). `long_decode.py` gains `--external-metrics none` (skips the vLLM-only Prometheus checks); the
  output and length checks stay.
- **Stop rules:** a new Xid, a fatal log line, a dead container, `/home` < 80 GiB or a changed host setting stops the
  queue; the `EXIT` trap restores production.
- **Time:** download ~25 min; P0 ~30 min; ~75 min per suite run, ~25 min per matrix run, quality ~10 min: ~4.5 h.
