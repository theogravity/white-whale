# White Whale or Hyperflare?

For anyone choosing between White Whale and NVIDIA Hyperflare for DeepSeek V4.1 Flash on 2× RTX PRO 6000 Blackwell.
The method and every measured row are in [BENCHMARKS.md, White Whale vs Hyperflare](BENCHMARKS.md#white-whale-vs-hyperflare)
and the [session record](benchmarks/reports/hyperflare-comparison-20261221.md); this page repeats the headline rows only.

## Summary

[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (NVIDIA, Apache-2.0 runtime) with Local Inference Lab's
[TrellisMX 2.65-bit build](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE)
is faster on most rows on this hardware. White Whale is faster when a prompt extends or restores a cached one, and for
mid-context decode with several sessions. Quality is about equal.

> **Not like-for-like:**
>
> - Hyperflare runs 2.65-bit weights, White Whale 3-bit: ~3–9 % fewer weight bytes per decode step for Hyperflare;
>   most of the gaps below are larger than that.
> - Hyperflare always samples at T = 1; White Whale's greedy rows are greedy.
> - Hyperflare was measured on 2026-12-21; White Whale was not re-run: its rows come from session cmp-20261221
>   (v1.5.0), except llm-inference-bench (production `white-whale:9aa9b52` as it serves, after the usage fix).

## Where Hyperflare is faster

Δ = (Hyperflare − White Whale) ÷ White Whale; rates: positive = Hyperflare faster; times: negative = Hyperflare faster.

| Measure | Hyperflare (2.65 bpw) | White Whale (3 bpw) | Δ |
|---|---:|---:|---:|
| Cold prefill 60k / 196k / 505k (tok/s) | **20.2k / 21.9k / 21.6k** | 15.9k / 16.1k / 15.5k | +27 / +36 / +40 % |
| Six cold 404k prompts, last first token (s) | **117.8** | 155.7 | −24 % |
| Decode at 404k, C1 / C6 (tok/s) | **469 / 725** | 318 / 589 | +48 / +23 % |
| 400k essays, decode (tok/s) | **526** | 319 | +65 % |
| Planning text C1 / C3, T = 1 (tok/s) | **287 / 362** | 187 / 293 | +54 / +24 % |
| Agent turns, tool / user, median first token (s) | **0.090 / 0.113** | 0.144 / 0.193 | −37 / −42 % |
| llm-inference-bench decode, 12 cells C1–C6 × 0–128k (tok/s) | **231–655** | 143–402 | +53 to +67 % |
| llm-inference-bench cold prefill 32k / 128k (tok/s) | **22,115 / 23,086** | 14,518 / 16,163 | +52 / +43 % |
| Boot to serving (s) | **30** | 79 | −61 % |

- llm-inference-bench: White Whale measured 2026-12-21 on production (`white-whale:9aa9b52`, production settings,
  one run) ([BENCHMARKS.md, llm-inference-bench](BENCHMARKS.md#llm-inference-bench)).
- *Correction (2026-12-21, later):* these two rows first held the bench-compat re-run (harness test pins, decode-KV
  reuse off): 133–394 tok/s, 14,623 / 16,209, Hyperflare +58 to +74 % / +51 / +42 %
  ([production run](benchmarks/reports/llm-inference-bench-prod-20261221.md#against-the-pinned-run)).

## Where White Whale is faster

| Measure | Hyperflare (2.65 bpw) | White Whale (3 bpw) | Δ |
|---|---:|---:|---:|
| Decode matrix ~25k, C2–C6, aggregate (tok/s) | 471–719 | **615–875** | −17 to −28 % |
| Decode matrix ~32k, C2–C6, aggregate (tok/s) | 467–640 | **634–811** | −21 to −27 % |
| Short coding decode C4 / C6 (tok/s) | 514 / 655 | **831 / 878** | −38 / −25 % |
| Extending a cached prompt: 25.6k edits, median first token (s) | 7.32 | **0.26** | +2,679 % |
| Restoring six cached ~401k contexts, re-sent unchanged (s)¹ | 91 | **0.84** | +10,740 % |
| Default (code) set C1, greedy (tok/s; Hyperflare cannot decode greedily) | 332 (T = 1) | **515** | −35 % |
| Decode matrix ~128k / ~400k, C2–C6 | not measurable | 495–760 tok/s | – |

- Hyperflare reuses its prefix cache only at message boundaries: a prompt that changes the end of the last message
  re-prefills it, which is what the edit and matrix rows hit.
- ¹ The six essays are re-sent unchanged, so message boundaries do not apply here. Hyperflare ran with the model
  card's 12 GB RAM prefix tier and no disk tier, which could not hold six ~401k contexts, so it re-prefilled them.
  This row reflects that configuration rather than an engine limit; a re-test with a disk tier
  ([persistent prefix cache](#persistent-prefix-cache-optional-not-tested-here)) is pending (2026-12-21).

## Quality

The lab's own figures (self-reported on the [model card](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE),
not reproduced here), against the Diffbot EXL3 3.0 pack White Whale serves:

| Measure (lower KL is better) | TrellisMX 2.654 bpw (Hyperflare) | Diffbot EXL3 3.00, FP8 Engram (White Whale) |
|---|---:|---:|
| OOD15 full KL | 0.0320 | **0.0262** |
| OOD15 top-1 agreement | **93.54 %** | 93.44 % |
| OOD15 perplexity | 3.868 | **3.859** |
| Agentic zero-floor KL 2K / 8K | **0.0888 / 0.0779** | 0.1088 / 0.0958 |

Measured here ([BENCHMARKS.md, Quality against Hyperflare](BENCHMARKS.md#quality-against-hyperflare)):

| Check | Hyperflare (T = 1) | White Whale (greedy) |
|---|---:|---:|
| GSM8K first 200 | 98.0 % | 99.0 % |
| HumanEval 164 | 96.3 % | 98.2 % |
| Needles 400k (hits of 5) | 5 | 5 |

- The differences are 1–3 items, inside the interval; T = 1 sampling and bit width are confounded. With all engines
  sampled (llm-inference-bench GSM8K-200) they are level: 96.5 against 96.0 %.
  *Correction (2026-12-21):* that tool requests temperature 0, so White Whale decoded greedily there too
  ([report](benchmarks/reports/llm-inference-bench-prod-20261221.md#gsm8k)).

## If your use case is agentic coding

No real-harness A/B has been run yet; try both on your own harness.

- **One agent at a time on long sessions:** Hyperflare is likely faster: agent-turn first tokens 0.090 / 0.113 against
  0.144 / 0.193 s, long-context decode, prefill and planning text.
- **Several agents in parallel at 25k–32k, or harnesses that edit or re-render history:** White Whale may hold up
  better.
  - Claude Code re-rendered its previous assistant turn on 2 of 3 later requests in one measured task
    ([reuse-decode-kv](benchmarks/reports/reuse-decode-kv-20261220.md#real-clients-through-litellm)).
  - Hyperflare reuses its cache only at message boundaries. Whether those turns hit its cache is untested.
- **Truncated tool calls:** when output hits `max_tokens` inside a tool call, Hyperflare rejects the next request with
  that history (HTTP 400); White Whale accepts it.
- **APIs:** White Whale serves the Anthropic Messages API natively. Hyperflare's Quick Start documents OpenAI Chat
  Completions only, so Claude Code went through LiteLLM; its metrics also count `messages` requests (untested here).
- **Sampling:** Hyperflare fixes T = 1; no greedy decoding.

## Other differences

| | Hyperflare | White Whale |
|---|---|---|
| APIs | OpenAI Chat Completions (tested) | Anthropic Messages, OpenAI Chat Completions and Responses, DeepSeek paths ([API.md](API.md)) |
| Temperature | Fixed at T = 1, top-p 1 by the core | Per request; greedy available |
| Cache reuse | At message boundaries | Any token prefix, including the engine's own previous answer |
| Image input | Yes (4 / 4 probe) | Yes (4 / 4 probe) |
| Host RAM | `--pool-ram 24G` with this build; the container used 55–65 GiB | 256 GB default; 192 / 128 GB configurations ([requirements](docs/requirements.md#smaller-hosts-192-gb-and-128-gb)) |
| Licence | Runtime Apache-2.0; TrellisMX model MIT | MIT |

**Driver options Hyperflare's preflight asks for** (not set on this host; it ran with `--bypass-performance-check`, so
it may be faster on a host that sets them):

- `EnablePCIERelaxedOrderingMode=1`
- `EnableResizableBar=1`
- `RegistryDwords` `ForceP2P=0x11`
- `RMForceP2PType=1`
- `RMPcieP2PType=2`
- `GrdmaPciTopoCheckOverride=1`

## Running Hyperflare on this hardware

| Item | Value |
|---|---|
| Image | `ghcr.io/local-inference-lab/flare:0.7.5-lil-dcp`, digest `sha256:ee4857382a787d81b6e8e21f258553b0a5de4b5c2bd52552bfaf0aac5bda21eb` |
| Core | [`local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE), branch `gb202`, commit `be569936ac21` (386.17 GiB) |
| Guide | Hyperflare's [QUICKSTART](https://github.com/NVIDIA/hyperflare-inference/blob/main/QUICKSTART.md) |

The launch used here (the model card's command; host GPUs 1, 2, a key file and port 8001 are this host's):

```sh
docker run -d --init --name hyperflare --gpus '"device=1,2"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  --user "$(id -u):$(id -g)" -e HOME=/home/flare -v "$HF_STATE/home:/home/flare" \
  -v "$HF_STATE/secrets/api-key:/run/flare/api-key:ro" \
  --mount type=bind,src=/mnt/models/dsv41-flash-1214-trellismx-2.65-flare,dst=/models,readonly \
  -p 127.0.0.1:8001:8001 --stop-timeout 120 \
  ghcr.io/local-inference-lab/flare@sha256:ee4857382a787d81b6e8e21f258553b0a5de4b5c2bd52552bfaf0aac5bda21eb \
  run /models/model.safetensors --publisher-keys /models/publisher.json \
  --dangerously-accept-publisher local-inference-lab --dangerously-approve-key 937c0143…f703a8c1 \
  --deployment gb202-tp2-pool --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --pool-vram 76G --pool-ram 24G --embedding-table-storage disk --embedding-table-cache-size 16G \
  --prefix-cache-memory 12G --kv-cache-limit memory --bypass-performance-check \
  --served-model-name "DeepSeek V4.1 Flash" --api-key-file /run/flare/api-key --no-advertise --host 0.0.0.0 --port 8001
```

- The publisher key is shortened here; the full key is in the core's `publisher.json`
  ([session record, Setup](benchmarks/reports/hyperflare-comparison-20261221.md#setup)).

### Persistent prefix cache (optional, not tested here)

Hyperflare does not support LMCache (no connector; LMCache plugs into vLLM and SGLang). It has its own tiered prefix
cache instead ([Hyperflare: tiered prefix cache offload](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/prefix-cache-offload.md)).
The run above used only the RAM tier, as the model card recommends.

| Tier | Flag | LMCache counterpart |
|---|---|---|
| GPU | always on | vLLM's own prefix cache |
| Host RAM | `--prefix-cache-memory 12G` (used above) | CPU tier |
| Local disk | `--prefix-cache-disk DIR` with `--prefix-cache-disk-limit SIZE` | Disk tier |
| Shared pool | `--prefix-cache-pool unix:PATH` or `HOST:PORT` (a pool manager service) | Remote backends |

- **Persistence across restarts:** add a disk tier, for example `--prefix-cache-disk /prefix-cache
  --prefix-cache-disk-limit 64G`, and bind-mount a host directory on NVMe at `/prefix-cache`.
  `--prefix-cache-drain-on-shutdown` writes pending checkpoints before exit.
- **Lossless compression:** `--lossless-kv-compression cpu|gpu` stores compressed checkpoints in every offload tier
  (`cpu` uses no VRAM; `gpu` reserves a small SM partition).
- **What tiers do not change:** Hyperflare stores checkpoints at request endpoints, so a larger or persistent cache
  still reuses only at message boundaries. Edits inside a long cached prompt
  ([Where White Whale is faster](#where-white-whale-is-faster)) are a granularity limit, not a capacity limit.
- Flags from Hyperflare's `docs/cli-design.md` and `flare-cli/src/cli.rs`; this configuration was not benchmarked here.

## A full-quality option (not tested here)

[`jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202)
is a community Hyperflare build that keeps the original MXFP4 experts on 2× RTX PRO 6000 + 256 GB RAM (cold experts in
host RAM). Self-reported:

- decode C1 129.7–132.9 tok/s;
- cold prefill 12.4k tok/s at 128k;
- opt-in per-request steering circuits (off by default).
