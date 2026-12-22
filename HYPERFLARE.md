# White Whale or Hyperflare?

For anyone choosing between White Whale and NVIDIA Hyperflare for DeepSeek V4.1 Flash on 2× RTX PRO 6000 Blackwell:
which engine fits which workload, how the two differ, then the measured rows. The method and every row are in
[BENCHMARKS.md, White Whale vs Hyperflare](BENCHMARKS.md#white-whale-vs-hyperflare); this page repeats the headline rows.

> **Not like-for-like weights.** [Hyperflare](https://github.com/NVIDIA/hyperflare-inference) runs Local Inference
> Lab's [**2.65-bit TrellisMX** build](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE);
> White Whale runs the **3-bit EXL3** pack of the same weights. That is ~3–9 % fewer weight bytes per decode step for
> Hyperflare; most gaps below are larger. The [quality rows](#4-quality) show what the lower bit width costs.

- **Measured:** Hyperflare on 2026-12-21 with KV cache tiers sized like White Whale's
  ([session hyperflare-tiers-20261221](benchmarks/reports/hyperflare-tiers-comparison-20261221.md), means of two runs).
  White Whale was not re-run: session cmp-20261221 (v1.5.0); llm-inference-bench rows: production `white-whale:9aa9b52`.
- **Sampling:** Hyperflare always samples at T = 1. Most of this repository's White Whale rows are greedy, which
  favours its drafter ([why](BENCHMARKS.md#sampling-greedy-and-t--1)); each row says which. The
  [community benchmark](#community-baseline-llm-inference-bench) samples both at T = 1.

## 1. Which engine for which job

| Workload | Better engine | Measured reason (Hyperflare 2.65 bpw against White Whale 3 bpw) |
| --- | --- | --- |
| Coding agent that edits inside a long cached prompt, or a harness that re-renders history | **White Whale** | 25.6k edits, median first token **0.26** against 7.13 s; six cold edits sharing a prefix, slowest first token **2.45** against 7.90 s. Hyperflare reuses nothing when the last message changes (White Whale greedy, Hyperflare T = 1) |
| Coding agent growing its context by appending messages (tool results, user turns), one session | **Hyperflare** | agent turns, median first token tool / user **0.082 / 0.110** against 0.144 / 0.193 s; C1 404k decode **444** against 318 tok/s. Mind the truncated tool-call rule ([feature matrix](#2-feature-matrix)) (White Whale greedy, Hyperflare T = 1) |
| Several concurrent agents at 128k–400k | **White Whale** when prompts change inside the last message; **Hyperflare** when they only append | changing prompts: White Whale 495–760 tok/s aggregate, Hyperflare not measurable (each wave re-prefills whole contexts); appended prompts: C6 404k decode **725** against 589 tok/s (White Whale greedy, Hyperflare T = 1) |
| Several agents at ~25k–32k | **White Whale** ahead, measured greedy against Hyperflare T = 1 (not re-run at T = 1) | decode matrix C2–C6 **615–875** against 429–720 tok/s aggregate (Hyperflare −17.5 to −32.4 %), per client −7 to −26 %; ~32k C1 **603** against 418 |
| Short prompts (~4k), several sessions | level | matrix ~4k C1–C6 −4.6 to +8.7 %; short coding decode C4 / C6 **831 / 878** against 585 / 710 tok/s for White Whale, greedy only |
| One-shot long documents, cold long prompts | **Hyperflare** | cold prefill 60k / 196k / 505k **20.8k / 22.1k / 22.0k** against 15.9k / 16.1k / 15.5k tok/s; six cold 404k prompts, last first token **116** against 156 s |
| Re-sending unchanged long prompts | **Hyperflare** | six cached ~401k contexts restored in **0.70** against 0.84 s (card tiers before: 91 s); exact repeat at 505k **0.093** against 0.123 s |
| Single-user long-context decode | **Hyperflare** | C1 404k **444** against 318 tok/s and 400k essays **521** against 319 tok/s with White Whale greedy (its best case); llm-inference-bench C1 at 128k **230** against 146 tok/s (both T = 1) |
| Chat, planning, prose | **Hyperflare** | planning C1 **278 / 275** against 187 / 178 tok/s (two seed bases), C3 aggregate **372** against 292; llm-inference-bench, all 12 decode cells, +52 to +66 % (both T = 1) |
| Reproducible runs, evals, greedy or low temperature | **White Whale** | Hyperflare's core fixes T = 1, top-p 1. White Whale takes the request's temperature; its single-shot greedy outputs were identical across runs on every hashed fixture |
| Tool-heavy agents | **White Whale** (robustness); Hyperflare faster per turn | a tool call cut by `max_tokens` makes Hyperflare reject every later request with that history (HTTP 400): 3 and 4 client failures in the two suite runs |
| Vision (image input) | either | 4 / 4 image probe on both |
| Anthropic-API clients such as Claude Code | **White Whale** | White Whale serves Anthropic Messages natively; Hyperflare documents OpenAI Chat Completions only, so Claude Code needs a translating proxy (LiteLLM here) |

- **Every decode row White Whale leads is greedy on White Whale against T = 1 on Hyperflare.** Where both sampled at
  T = 1 (planning, the default set at T = 1, llm-inference-bench), Hyperflare leads every row.
- No real-harness A/B has been run; try both on your own harness.

## 2. Feature matrix

| Feature or behaviour | White Whale (3 bpw) | Hyperflare (2.65 bpw) |
|---|---|---|
| Sampling | per-request temperature; greedy available | fixed by the core: T = 1, top-p 1; requests for T = 0 are sampled without a signal |
| History with a truncated tool call (a length stop inside the call) | accepted | HTTP 400 "invalid tool arguments JSON": the conversation cannot continue with that history |
| Prompt-cache reuse | any token prefix, including edits inside the last message and the engine's own previous answer | message boundaries only: a change inside the last user message reuses nothing (`cached_tokens` 1) |
| APIs | Anthropic Messages, OpenAI Chat Completions and Responses, DeepSeek paths ([API.md](API.md)) | OpenAI Chat Completions (documented and tested) |
| Weights | EXL3 3 bpw routed experts, 8-bit rest; 309 GiB pack | TrellisMX 2.65 bpw routed experts, 8-bit rest; 386 GiB core |
| Quality, measured here | GSM8K-200 99.0 %, HumanEval-164 98.2 % (greedy) | GSM8K-200 98.5 %, HumanEval-164 94.5 % (T = 1; intervals overlap, [quality](#4-quality)) |
| Image input | yes (4 / 4 probe) | yes (4 / 4 probe) |
| Max context | 524,288 tokens | 1,048,576 tokens |
| Prefix cache tiers | VRAM + 6 GiB RAM + 64 GiB disk (production) | VRAM + RAM + disk; tested with 54 GiB RAM + 192 GiB disk (the disk tier was never written in the suite) |
| Live KV beyond VRAM | swap tier: 48 GiB RAM + 128 GiB disk | none usable here: `--kv-cache-extend` shrinks the VRAM KV ([tested configuration](#tested-configuration)); VRAM KV holds 6.95M tokens |
| Concurrency | 6 sessions decode together, up to 32 admitted | `--max-concurrency 16` as launched |
| Boot to serving | 79 s | 35 s |
| Performance preflight | none | wants NVIDIA driver options this host lacks; ran with `--bypass-performance-check` (may be faster with them, untested) |
| Hardware | exactly two RTX PRO 6000 Blackwell | this core: `gb202` TP2 (2× 96 GB); other cores and deployments exist (not tested here) |
| Licence | MIT (engine) | Apache-2.0 (runtime); MIT (TrellisMX model) |

## 3. Benchmarks

### Community baseline: llm-inference-bench

[local-inference-lab/llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) 0.9.2, its
`lil-bench` profile (C1, C2, C4, C6 × contexts 0, 64k, 128k; reasoning prose, cut at 2,048 tokens), the same command
on both engines, one run each.

- **The like-for-like sampling comparison:** the decode requests send no temperature, so both engines sample at their
  default T = 1 (Hyperflare: fixed; White Whale: [API.md](API.md) default 1).
- Hyperflare: run H1 of the tier-matched session. White Whale: production `white-whale:9aa9b52` as it serves
  ([report](benchmarks/reports/llm-inference-bench-prod-20261221.md)).

| Context | Hyperflare (2.65 bpw) C1 / C2 / C4 / C6 (tok/s) | White Whale (3 bpw) C1 / C2 / C4 / C6 (tok/s) | Δ |
|---|---:|---:|---:|
| 0 | **230 / 355 / 530 / 650** | 151 / 233 / 339 / 402 | +53 / +52 / +56 / +62 % |
| 64k | **236 / 361 / 525 / 633** | 143 / 223 / 320 / 388 | +65 / +62 / +64 / +63 % |
| 128k | **230 / 356 / 522 / 647** | 146 / 225 / 328 / 390 | +57 / +58 / +59 / +66 % |
| Cold prefill 32k / 128k (tok/s) | **22,128 / 23,112** | 14,518 / 16,163 | +52 / +43 % |
| GSM8K-200, C6 (the tool requests T = 0) | 193 / 200 = 96.5 % (T = 1) | 192 / 200 = 96.0 % (greedy) | level |

- GSM8K-200: White Whale from session llm-inference-bench-20261221 (v1.5.0); the production run's GSM8K did not fit
  its time budget.

### This repository's harness

Means of two runs per engine. Δ = (Hyperflare − White Whale) ÷ White Whale; rates: positive = Hyperflare faster;
times: negative = Hyperflare faster. Bold: the leader, nothing within 2 %.

#### Where Hyperflare is faster

| Measure | Sampling | Hyperflare (2.65 bpw) | White Whale (3 bpw) | Δ |
| --- | --- | ---: | ---: | ---: |
| Cold prefill 60k / 196k / 505k (tok/s) | prompt only | **20,752 / 22,114 / 21,989** | 15,938 / 16,131 / 15,454 | +30 / +37 / +42 % |
| Cold TTFT 60k / 196k / 505k (s) | prompt only | **2.90 / 8.85 / 22.97** | 3.77 / 12.13 / 32.69 | −23 / −27 / −30 % |
| Six cold 404k prompts, last first token (s) | prompt only | **115.9** | 155.7 | −26 % |
| Exact repeat 60k / 196k / 505k, TTFT (s) | prompt only | **0.050 / 0.065 / 0.093** | 0.058 / 0.083 / 0.123 | −14 / −21 / −24 % |
| Six cached ~401k contexts re-sent unchanged, restore (s) | prompt only | **0.70** | 0.84 | −16 % |
| Decode at 404k, C1 / C6 (tok/s) | White Whale greedy, Hyperflare T = 1 | **444 / 725** | 318 / 589 | +40 / +23 % |
| 400k essays decode, pass 1 / pass 2 (tok/s) | White Whale greedy, Hyperflare T = 1 | **521 / 525** | 319 / 338 | +64 / +55 % |
| Planning C1, seed base 1000 / 20261210 (tok/s) | both T = 1 | **278 / 275** | 187 / 178 | +48 / +54 % |
| Planning C3, aggregate (tok/s) | both T = 1 | **372** | 292 | +27 % |
| Default (code) set C1 (tok/s) | both T = 1 | **344** | 227 | +51 % |
| Planning C1, requested T = 0 (tok/s) | White Whale greedy, Hyperflare T = 1 | **297** | 197 | +51 % |
| Agent turns, tool / user, median first token (s) | White Whale greedy, Hyperflare T = 1 | **0.082 / 0.110** | 0.144 / 0.193 | −43 / −43 % |
| 400k needles, mean time per request (s) | White Whale greedy, Hyperflare T = 1 | **18.7** | 26.1 | −29 % |
| Boot to serving (s) | prompt only | **35** | 79 | −56 % |

- **Before (card tiers, [session hyperflare-20261221](benchmarks/reports/hyperflare-comparison-20261221.md)):** with the
  model card's 12 GiB RAM prefix tier and no disk tier, the six cached essays took 91 s to restore, a White Whale win.
  Every other row was within −9 to +14 % of the tier-matched run, most within ±5 %.
- Planning seed base 20261210: Hyperflare run H1 alone (H2 lost those tasks to the truncated tool-call rule).

#### Where White Whale is faster

| Measure | Sampling | Hyperflare (2.65 bpw) | White Whale (3 bpw) | Δ |
| --- | --- | ---: | ---: | ---: |
| 25.6k edits C6, median first token (s) | White Whale greedy, Hyperflare T = 1 | 7.13 | **0.26** | 27× longer |
| Six cold 25.6k edits sharing a prefix, slowest first token (s) | White Whale greedy, Hyperflare T = 1 | 7.90 | **2.45** | +223 % |
| 25.6k edits decode, C1 / C6 (tok/s) | White Whale greedy, Hyperflare T = 1 | 425 / 833 | **455 / 878** | −7 / −5 % |
| Decode matrix ~25k, C2–C6, aggregate (tok/s) | White Whale greedy, Hyperflare T = 1 | 476–720 | **615–875** | −17.7 to −28.5 % |
| Decode matrix ~32k, C1–C6, aggregate (tok/s) | White Whale greedy, Hyperflare T = 1 | 418–669 | **603–811** | −17.5 to −32.4 % |
| Decode matrix ~128k C1 (tok/s) | White Whale greedy, Hyperflare T = 1 | 409 | **456** | −10 % |
| Decode matrix ~128k / ~400k, C2–C6, aggregate | White Whale greedy, Hyperflare T = 1 | not measurable | 495–760 tok/s | – |
| Short coding decode, C1 / C4 / C6 (tok/s) | White Whale greedy, Hyperflare T = 1 | 447 / 585 / 710 | **463 / 831 / 878** | −3 / −30 / −19 % |
| Default (code) set C1, requested T = 0 (tok/s) | White Whale greedy, Hyperflare T = 1 | 345 | **515** | −33 % |

- The edit and matrix rows are Hyperflare's message-boundary reuse: each later wave changes the end of the same user
  message, so Hyperflare re-prefills that client's whole context. At ~128k / ~400k the re-prefill outlasts the other
  streams' decode and no wave passes the fixture's overlap rule.
- Level: matrix ~4k (−4.6 to +8.7 %), ~25k C1 (−0.8 %), ~400k C1 (−0.4 %); needles 400k 5 / 5 on both.

### Greedy against T = 1

Which fixtures are greedy and why it matters: [BENCHMARKS.md, Sampling](BENCHMARKS.md#sampling-greedy-and-t--1). In
short, greedy favours White Whale's lookup drafter, and agent harnesses such as Claude Code send T = 1. So White
Whale's decode leads above may shrink or reverse at T = 1; Hyperflare's leads on greedy rows (404k decode, essays) are
against White Whale's best case.

## 4. Quality

Measured here (not timed; [BENCHMARKS.md, Quality against Hyperflare](BENCHMARKS.md#quality-against-hyperflare)):

| Check | Hyperflare (2.65 bpw, T = 1) | White Whale (3 bpw, greedy) |
|---|---:|---:|
| GSM8K first 200 (thinking off) | 197 / 200 = 98.5 % | **198 / 200 = 99.0 %** |
| HumanEval 164 (thinking off) | 155 / 164 = 94.5 % | **161 / 164 = 98.2 %** |
| Needles 400k (hits of 5) | 5 | 5 |
| Short-context sweep, tool calls, image input | 11 / 11, OK, 4 / 4 | 11 / 11, OK, 4 / 4 |

- HumanEval: 6 items; the Wilson 95 % intervals overlap (89.9–97.1 % against 94.8–99.4 %). T = 1 sampling and bit
  width are confounded. The two Hyperflare runs differed by +1 / −3 items (T = 1 spread).

The lab's own figures (self-reported on the
[model card](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE), not
reproduced here), against the Diffbot EXL3 3.0 pack White Whale serves:

| Measure (lower KL is better) | TrellisMX 2.654 bpw (Hyperflare) | Diffbot EXL3 3.00, FP8 Engram (White Whale) |
|---|---:|---:|
| OOD15 full KL | 0.0320 | **0.0262** |
| OOD15 top-1 agreement | 93.54 % | 93.44 % |
| OOD15 perplexity | 3.868 | 3.859 |
| Agentic zero-floor KL 2K / 8K | **0.0888 / 0.0779** | 0.1088 / 0.0958 |

## 5. Running Hyperflare on this hardware

| Item | Value |
|---|---|
| Image | `ghcr.io/local-inference-lab/flare:0.7.5-lil-dcp`, digest `sha256:ee4857382a787d81b6e8e21f258553b0a5de4b5c2bd52552bfaf0aac5bda21eb` |
| Core | [`local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE), branch `gb202`, commit `be569936ac21` (386.17 GiB) |
| Guide | Hyperflare's [QUICKSTART](https://github.com/NVIDIA/hyperflare-inference/blob/main/QUICKSTART.md) |

The launch measured here (the model card's command with the tier flags below; host GPUs 1, 2, a key file, port 8001
and `$HF_PREFIX_DIR` are this host's):

```sh
docker run -d --init --name hyperflare --gpus '"device=1,2"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  --user "$(id -u):$(id -g)" -e HOME=/home/flare -v "$HF_STATE/home:/home/flare" \
  -v "$HF_STATE/secrets/api-key:/run/flare/api-key:ro" -v "$HF_PREFIX_DIR:/prefix" \
  --mount type=bind,src=/mnt/models/dsv41-flash-1214-trellismx-2.65-flare,dst=/models,readonly \
  -p 127.0.0.1:8001:8001 --stop-timeout 120 \
  ghcr.io/local-inference-lab/flare@sha256:ee4857382a787d81b6e8e21f258553b0a5de4b5c2bd52552bfaf0aac5bda21eb \
  run /models/model.safetensors --publisher-keys /models/publisher.json \
  --dangerously-accept-publisher local-inference-lab --dangerously-approve-key 937c0143…f703a8c1 \
  --deployment gb202-tp2-pool --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --pool-vram 76G --pool-ram 24G --embedding-table-storage disk --embedding-table-cache-size 16G \
  --prefix-cache-memory 54G --prefix-cache-disk /prefix --prefix-cache-disk-limit 192G \
  --kv-cache-limit memory --bypass-performance-check \
  --served-model-name "DeepSeek V4.1 Flash" --api-key-file /run/flare/api-key --no-advertise --host 0.0.0.0 --port 8001
```

- The publisher key is shortened here; the full key is in the core's `publisher.json`
  ([session record, Setup](benchmarks/reports/hyperflare-comparison-20261221.md#setup)).
- `--bypass-performance-check`: flare refuses TP2 on this host without it. Its preflight wants these NVIDIA driver
  options, not set here: `EnablePCIERelaxedOrderingMode=1`, `EnableResizableBar=1`, `RegistryDwords`
  `ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1`.

### Tested configuration

Hyperflare has its own tiered prefix cache, no LMCache
([Hyperflare: tiered prefix cache offload](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/prefix-cache-offload.md)).
The tiers were sized like White Whale's production tiers, 54 GiB RAM + 192 GiB disk in all
([tier choice](benchmarks/reports/hyperflare-tiers-comparison-20261221.md#tier-choice)):

| Flag | Value | Measured effect |
|---|---|---|
| `--prefix-cache-memory` | `54G` (the card: `12G`) | 47.5 GiB of checkpoint slots; the suite peaked at 28.7 GiB; six cached ~401k contexts restore in 0.70 s (card: 91 s) |
| `--prefix-cache-disk DIR`, `--prefix-cache-disk-limit` | a directory on NVMe, `192G` | configured, but never written in this suite (the RAM tier never filled); untested |
| `--kv-cache-extend` | **do not pass** (not even `auto`) | any value moves live KV into host memory and shrinks the VRAM KV: 7.08M → 0.13M tokens at `auto` and at ~48 GiB; there a cold 401k prompt took 1.8× as long and decoded at 141 against 218 tok/s |
| `--lossless-kv-compression` | not set | not measured |

- **Cost of the 54G tier:** VRAM KV 6.95M against 7.08M tokens (−1.9 %); boot 35 against 30.5 s; host RAM peak
  121.8 GiB used (the container 103.5 GiB) on this 246 GiB host.
- **What tiers do not change:** reuse stays at message boundaries; the 25.6k edits and the ~128k / ~400k matrix cells
  re-prefill with either tier size.
- **Persistence across restarts:** the disk tier with `--prefix-cache-drain-on-shutdown` (from Hyperflare's docs;
  not tested here).

## 6. A full-quality option (not tested here)

[`jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202)
is a community Hyperflare build that keeps the original MXFP4 experts on 2× RTX PRO 6000 + 256 GB RAM (cold experts in
host RAM). Self-reported:

- decode C1 129.7–132.9 tok/s;
- cold prefill 12.4k tok/s at 128k;
- opt-in per-request steering circuits (off by default).
