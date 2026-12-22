# Hyperflare against White Whale and vLLM on DeepSeek V4.1 Flash 1214, session hyperflare-20261221 (2026-12-21)

> **Correction 2026-12-21:** the essays pass-2 restore (91 s) is not a message-boundary limit: the six prompts are re-sent unchanged. Hyperflare ran with the model card's 12 GB RAM prefix tier and no disk tier, which could not hold six ~401k contexts. Treat the row as a configuration result; a re-test with a disk tier is pending. The "Key findings" grouping of that row with the 25.6k edits is superseded.

One GPU session on the benchmark workstation, 2026-12-21 15:34 – 18:04 PST (host clock, probes from 15:10): NVIDIA's
Hyperflare (the `flare` runtime) on the same base model, fixtures, GPUs and host as the White Whale / vLLM comparison,
for a three-way comparison. For readers of [BENCHMARKS.md](../../BENCHMARKS.md) and the [ledger](../experiment-ledger.md).

> **Not a like-for-like weight comparison.** Hyperflare cannot load the 3-bit EXL3 pack White Whale and vLLM serve; it
> runs Local Inference Lab's **2.65-bit TrellisMX** core of the same DeepSeek V4.1 Flash 1214 weights.
>
> - Routed experts: 2.654 against 3.0 bits per weight (11.5 % fewer).
> - The ~7.6 GiB of non-routed weights read per decode step are 8-bit in both (FP8 against MXFP8).
> - Per decoded token that is ~3–9 % fewer weight bytes for Hyperflare (3 % for one sequence without drafts; ~8 %
>   when a verify step touches ~30 experts per layer); [the arithmetic](#what-the-bit-width-explains).
> - Hyperflare's core also **fixes sampling at temperature 1** (top-p 1): requests for T = 0 are served at T = 1
>   without a signal. Every Hyperflare row is sampled; White Whale's and vLLM's T = 0 rows are greedy.
> - **White Whale and vLLM were not re-run:** White Whale's rows are session cmp-20261221
>   ([report](final-native-vs-vllm-20261221.md)), vLLM's sessions cmp-20261220 and decode-matrix-20261216.

Code: branch `session/hyperflare-20261221` from `origin/main` `a2a18745` (worktree `/home/theo/src/ww-hyperflare`).
Plan: [hyperflare-20261221](../harness/plans/hyperflare-20261221.md). Raw data:
[results/agents/hyperflare-20261221/](../results/agents/hyperflare-20261221/). CPU socket power cap 225 W and stock GPU
settings, recorded before every run and unchanged.

**Verdict:**

- **Hyperflare leads every prefill row:** cold 60k / 196k / 505k at 20.2k / 21.9k / 21.6k tok/s against White Whale's
  15.9k / 16.1k / 15.5k (TTFT −21 / −26 / −28 %) and vLLM V1's 15.4k / 15.2k / 14.1k; the six-client 404k prime
  117.8 against 155.7 s (−24 %).
- **Hyperflare leads long-context and T = 1 decode:** C1 / C6 404k 469 / 725 against 318 / 589 tok/s (+48 / +23 %);
  400k essays 526 against 319 tok/s; planning C1 T = 1 +54 / +55 %, C3 +24 %; default set T = 1 +51 %. These leads
  are far larger than the 3–9 % the bit width can explain.
- **Hyperflare leads agent-turn first tokens and boot:** tool / user turns 0.090 / 0.113 against 0.144 / 0.193 s;
  boot to serving 30 against 79 s.
- **White Whale leads:**
  - short-context decode at C4 / C6 (831 / 878 against 514 / 655 tok/s);
  - the decode matrix at ~25k–32k with C ≥ 2 (Hyperflare −17 to −28 % aggregate, −5 to −22 % per client);
  - the greedy default set (515 against 332 tok/s; Hyperflare samples at T = 1);
  - first tokens wherever a prompt shares a long prefix with an earlier one but differs at the end of the same
    message: 25.6k edits 0.26 against 7.32 s; six cached 400k essays restored in 0.84 against 91 s.
- **Not measurable on Hyperflare:** the decode matrix at ~128k and ~400k with C ≥ 2 (each wave re-prefills and the
  fixture's overlap rule fails; [matrix](#decode-matrix)), and parts of the T = 1 app arms (a truncated tool call in
  the history gets HTTP 400; [API differences](#api-differences)).
- **Quality** (Hyperflare at T = 1, the others greedy): GSM8K-200 98.0 against 99.0 / 98.5 %, HumanEval-164 96.3
  against 98.2 / 97.6 %; needles 400k 5 / 5 for all three; llm-inference-bench GSM8K-200 (all at T = 1) 96.5 / 96.0 /
  95.5 %.
- **llm-inference-bench** (local-inference-lab's tool, all engines at their default T = 1): Hyperflare leads every
  decode cell (+23 to +76 % over White Whale) and both prefill rows (+48 to +53 %).
- **No faults:** Xid 0 before and after every boot; no fatal log line; production restored at 18:04, healthy.

> **Correction (2026-12-21, after the session):** the llm-inference-bench verdict above used White Whale's pre-fix tool
> numbers. With White Whale's post-fix re-run Hyperflare leads every decode cell by +58 to +74 % and both prefill rows by
> +42 / +51 % ([corrected table](#correction-2026-12-21-white-whale-after-the-usage-fix)).

## Setup

| Item | Value |
|---|---|
| Core | [`local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE), branch `gb202`, commit `be569936ac21`, core `gb202-tp1+tp2-202612181442` (`carrier_1214_265bpw_v7_flare`), 164 files, 386.17 GiB, MIT |
| Core location | `/mnt/models/dsv41-flash-1214-trellismx-2.65-flare` (`hf download --revision gb202 --local-dir`, 14:10 – 14:34 PST; sizes checked against the repository listing; left in place) |
| Deployment | `gb202-tp2-pool`, the card's "TP=2 Recommended (2× 96 GB)": `--pool-vram 76G --pool-ram 24G` (92.4 % of routed experts in VRAM, the rest from 24 GiB of pinned host RAM), Engram from disk with a 16 GiB row cache (the card's setting below 320 GiB host RAM), 12 GiB warm prefix memory, MTP 7 drafts adaptive |
| Runtime | `ghcr.io/local-inference-lab/flare:0.7.5-lil-dcp` (the card's Quick Start image), digest `sha256:ee4857382a78`, `flare 0.7.5-lil-dcp`, built from [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) revision `8fee68f4` (image label). NVIDIA's latest binary release on the day was v0.7.8 (not used) |
| Publisher trust | the core's `publisher.json` (identical to the repository's main-branch file); `flare inspect` reported "signatures verified, published key"; accepted unattended for namespace `local-inference-lab`, key `937c0143f685…f703a8c1` |
| Sampling | fixed by the core: temperature 1, top-p 1, top-k −1; seed request-controlled, default 0 ([core-inspect.txt](../results/agents/hyperflare-20261221/core-inspect.txt)) |
| Context | 1,048,576 tokens; prefill chunk 8,192; 16 concurrent requests |
| Drivers | [`session.sh`](../results/agents/hyperflare-20261221/session.sh) (GPU job lock, idle check, production stopped and restored with the rotation tool), [`arm.sh`](../results/agents/hyperflare-20261221/arm.sh) → [`cmp/final.sh`](../results/agents/hyperflare-20261221/cmp/final.sh) (session cmp-20261221's suite on its vLLM client path), [`matrix.sh`](../results/agents/hyperflare-20261221/matrix.sh); the launch in [`hf_lib.sh`](../results/agents/hyperflare-20261221/hf_lib.sh) |
| Runs | H1 (suite + llm-inference-bench), HM1 (decode matrix), H2 (suite + quality), HM2 (decode matrix): four fresh boots |

Launch (the card's command; the differences follow):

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

| Difference from the card | Why |
|---|---|
| `--bypass-performance-check` | flare refuses TP2 on this host without it: its PCIe preflight ([flare-doctor.txt](../results/agents/hyperflare-20261221/flare-doctor.txt)) wants NVIDIA module options the workstation does not set (`EnablePCIERelaxedOrderingMode=1`, `EnableResizableBar=1`, `RegistryDwords` `ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1`). Setting them needs a driver reload under production; White Whale and vLLM ran without them. GPU 1 ↔ 2 peer reads report OK; IOMMU is off. **Hyperflare may be faster with them (untested)** |
| Host GPUs 1, 2; the local core; port 8001 on 127.0.0.1; a bearer key file; the served name; the invoking user; the image by digest | the harness's GPUs, port, key and model id; never GPU 0; no key on a command line; a reproducible image |

## Host state

The driver waited for `nr_dirty` < 100k pages and IO pressure some avg10 < 1 % before every boot (no wait over 30 s).
CPU cap 225 W, LACT config `ad4424ce96036f53`, both RTX PRO 6000 at 600 W and 3,090 MHz max SM clock: unchanged at the
start, before every run and at the end.

| Run | Time (PST) | `nr_dirty` before boot | IO pressure avg10 | Boot to serving | Peak GPU power, temperature | Median busy SM clock |
|---|---|---:|---:|---:|---|---:|
| H1 | 15:34 – 16:30 | 623 | 0.36 % | 30 s | 591 W, 57 °C | 2,730 MHz |
| HM1 | 16:30 – 16:48 | 535 | 0.23 % | 31 s | 602 W, 58 °C | 2,707 MHz |
| H2 | 16:48 – 17:43 | 1,263 | 0.05 % | 31 s | 590 W, 56 °C | 2,745 MHz |
| HM2 | 17:44 – 18:03 | 1,727 | 0.16 % | 31 s | — | — |

- **VRAM:** 96.9 GiB of 97.3 GiB used on each card from boot on (386 / 392 MiB free): the pool fills its budget.
- **Host RAM:** the container used 55–65 GiB (24 GiB pinned expert pool, 16 GiB Engram row cache, 10.5 GiB prefix
  memory and the rest); the host stayed at ~80 GiB used, ~165 GiB available.
- **Engram page cache:** the driver dropped the core's Engram files (189 GiB, MXFP8) from the page cache before every
  boot; they stayed **0.0 % resident** at every snapshot (flare reads rows directly, into its own 16 GiB row cache). IO
  pressure rose to 11–14 % during the cold prefills (its own reads). White Whale's int4 tables (103 GiB) were 100 % in
  the page cache in its session.
- **Faults:** Xid 0 before and after every boot; no fatal, panic or CUDA error line in any server log.

## Method

- **Fixtures:** session cmp-20261221's suite and session decode-matrix's matrix, scripts, seeds and order unchanged,
  through the vLLM runs' external-server client path (`--external`, `--baseline`, `--no-metrics`, `SERVER=external`).
- **Statistic and sign:** H1 / H2 (HM1 / HM2) and their mean. Δ % = (Hyperflare − other) ÷ other. Time rows: negative =
  Hyperflare faster; rate rows: positive = Hyperflare faster. Prefill-dominated rows compare with vLLM's run V1 (as in
  cmp-20261221), the others with the V1 / V2 mean.
- **Bold:** the leading engine of the three (higher rate, lower time); nothing when the best two are within 2 %.
- **Client adaptations** (request shapes only; [API differences](#api-differences)):

  | Client | Change | Effect on the measurement |
  |---|---|---|
  | `six_streams.py` (prime) | `--local-size`: prompts sized with the checkpoint tokenizer's thinking-off template instead of `/v1/messages/count_tokens` | none: the same 404,000-token prompts (receipts and sizes equal cmp-20261221's) |
  | `long_decode.py` (C1 / C6 404k) | `--external-metrics none` (no vLLM Prometheus names), `--tokenize-kwargs '{"enable_thinking": false}'` | none on timing; the `/tokenize` digest check passes |
  | `app_build.py` (planning, agent turns) | `chat_template_kwargs` `{"enable_thinking": true, "reasoning_effort": "high"}` (vLLM's arms sent `thinking`) | none: thinking on at effort high, as for vLLM |
  | Quality probe, `needles.py` | through [`ctk_proxy.py`](../results/agents/hyperflare-20261221/ctk_proxy.py) (rewrites `chat_template_kwargs.thinking` to `enable_thinking`) | untimed phase only; 399 requests, all 200 |

- **Probes** (not timed): P0 / P1 (request shapes), P2 (every fixture client in miniature), P3 (an `app_build` 400).

## API differences

| Finding | Effect |
|---|---|
| Sampling fixed at T = 1, top-p 1 by the core | no greedy decoding; "T = 0" rows are sampled (default seed 0); draft acceptance on sampled text is lower than on greedy text |
| `chat_template_kwargs.thinking` → HTTP 400 ("unsupported DeepSeek prompt option: thinking"); `reasoning_effort: "none"` inside it → 400; `enable_thinking` and a top-level `reasoning_effort: "none"` work | the client adaptations above |
| A top-level `thinking: {"type": ...}` and unknown fields are ignored | none |
| `/v1/messages/count_tokens` takes Anthropic requests only | the prime's sizing done locally |
| A history whose assistant turn holds a **truncated tool call** (a length stop inside the call) → HTTP 400 "invalid tool arguments JSON: EOF while parsing" | `app_build.py` re-sends such turns after a length stop; White Whale and vLLM accept them. Lost tasks are listed under [All rows](#all-rows) |
| Prefix reuse at message checkpoints: a prompt that matches a cached one except at the end of the same user message reuses nothing (`cached_tokens` 1) | the 25.6k edits (7.3 s first tokens), the decode matrix's later waves and the essays' second pass re-prefill |

## Results

### All rows

Hyperflare H1 / H2 (this session) against White Whale N1 / N2 (session cmp-20261221) and vLLM (session cmp-20261220;
V1 for prefill rows).

| Fixture | Hyperflare (2.65 bpw) H1 / H2 | Hyperflare (2.65 bpw) mean | White Whale (3 bpw) mean | vLLM (3 bpw) | Δ HF vs WW | Δ HF vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill rate 60k (tok/s, mean of seed sets a and b) | 20,450 / 20,027 | **20,238** | 15,938 | 15,446 (V1) | +27.0 % | +31.0 % |
| Cold prefill rate 196k (tok/s) | 21,517 / 22,333 | **21,925** | 16,131 | 15,202 (V1) | +35.9 % | +44.2 % |
| Cold prefill rate 505k (tok/s) | 21,164 / 21,979 | **21,572** | 15,454 | 14,130 (V1) | +39.6 % | +52.7 % |
| Cold TTFT 60k (s) | 2.94 / 3.00 | **2.97** | 3.77 | 3.89 (V1) | -21.2 % | -23.7 % |
| Cold TTFT 196k (s) | 9.10 / 8.76 | **8.93** | 12.13 | 12.87 (V1) | -26.4 % | -30.6 % |
| Cold TTFT 505k (s) | 23.87 / 22.98 | **23.43** | 32.69 | 35.75 (V1) | -28.3 % | -34.5 % |
| Warm exact-repeat TTFT 60k (s) | 0.055 / 0.050 | **0.052** | 0.058 | 0.172 | -10.5 % | -69.7 % |
| Warm exact-repeat TTFT 196k (s) | 0.069 / 0.070 | **0.069** | 0.083 | 0.257 | -16.4 % | -73.0 % |
| Warm exact-repeat TTFT 505k (s) | 0.114 / 0.109 | **0.112** | 0.123 | 0.399 | -9.4 % | -72.0 % |
| Six-client 404k cold prime: last first token (s) | 119.5 / 116.1 | **117.8** | 155.7 | 195.1 (V1) | -24.4 % | -39.6 % |
| Six-client 404k cold prime: mean TTFT (s) | 118.4 / 114.9 | **116.6** | 155.6 | 122.0 (V1) | -25.1 % | -4.4 % |
| Six-client 404k cold prime: first client's TTFT (s) | 117.5 / 113.4 | 115.4 | 155.6 | **45.4** (V1) | -25.8 % | +154.6 % |
| Prime aggregate prefill rate (tok/s) | 20,286 / 20,873 | **20,579** | 15,564 | 12,421 (V1) | +32.2 % | +65.7 % |
| Second cold 6 x 404k prefill (C6 wave 0, last first token, s) | 114.0 / 114.8 | **114.4** | 156.3 | 182.6 (V1) | -26.8 % | -37.3 % |
| C1 404k coding decode, mean of waves 1-2 (tok/s) | 461.3 / 476.9 | **469.1** | 317.5 | 287.7 | +47.7 % | +63.1 % |
| C6 404k coding decode, mean of waves 1-2 (tok/s) | 699.2 / 750.3 | **724.7** | 589.3 | 429.7 | +23.0 % | +68.7 % |
| C6 404k first token after the prime, slowest client (s) | 0.61 / 0.54 | **0.58** | 0.71 | 1.83 | -18.7 % | -68.3 % |
| C1 404k first token (s) | 0.04 / 0.05 | **0.05** | 0.13 | 0.38 | -65.2 % | -88.0 % |
| 25.6k edits C1, measured wave (tok/s) | 452.5 / 482.0 | **467.3** | 454.7 | 290.6 | +2.8 % | +60.8 % |
| 25.6k edits C6, measured wave (tok/s) | 859.9 / 828.2 | 844.1 | **877.9** | 578.0 | -3.9 % | +46.0 % |
| Six concurrent cold 25.6k edits sharing a prefix, slowest first token (s) | 8.03 / 8.18 | 8.10 | 2.45 | 2.42 | +231.0 % | +234.2 % |
| 25.6k edits C6, measured wave, median first token (s) | 7.48 / 7.17 | 7.32 | **0.26** | 0.59 | +2678.8 % | +1139.4 % |
| Short coding decode C1, median of 6 waves (tok/s) | 455.7 / 434.2 | 445.0 | **462.7** | 277.8 | -3.8 % | +60.2 % |
| Short coding decode C4 (tok/s) | 499.5 / 528.7 | 514.1 | **830.8** | 576.4 | -38.1 % | -10.8 % |
| Short coding decode C6 (tok/s) | 662.9 / 647.6 | 655.3 | **878.0** | 658.1 | -25.4 % | -0.4 % |
| 400k essays pass 1: cold prime of six ~401k (s) | 109.7 / 114.9 | **112.3** | 156.1 | 170.1 (V1) | -28.1 % | -34.0 % |
| 400k essays pass 1: decode, mean of 2 waves (tok/s) | 527.5 / 525.1 | **526.3** | 318.6 | 147.9 | +65.2 % | +255.8 % |
| 400k essays pass 2: restore six cached ~401k (s) | 91.06 / 90.86 | 90.96 | **0.84** | 1.38 | +10739.5 % | +6470.6 % |
| 400k essays pass 2: decode, mean of 2 waves (tok/s) | 332.1 / 311.0 | 321.6 | **338.5** | 221.2 | -5.0 % | +45.4 % |
| 400k needles: hits of 5 | 5 / 5 | 5 | 5 | 5 | +0.0 % | +0.0 % |
| 400k needles: mean s per request | 18.4 / 18.5 | **18.5** | 26.1 | 29.8 (V1) | -29.4 % | -38.1 % |
| Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 284.8 / 273.5 | **279.2** | 196.7 | 198.9 | +41.9 % | +40.3 % |
| Planning C1, T = 1, seed base 1000 (tok/s) | 291.4 / 283.4 | **287.4** | 187.0 | 186.8 | +53.7 % | +53.8 % |
| Planning C1, T = 1, seed base 20261210 (tok/s) | - / 276.4 | **276.4** | 178.2 | 192.4 | +55.1 % | +43.7 % |
| Planning C3, T = 1, aggregate (tok/s) | 425.9 / 297.7 | **361.8** | 292.5 | 302.4 | +23.7 % | +19.6 % |
| Default (code) set C1, T = 0 (tok/s; Hyperflare samples at T = 1) | 337.7 / 326.9 | 332.3 | **515.1** | 315.7 | -35.5 % | +5.3 % |
| Default set C1, T = 1, seed base 20261210 (tok/s) | 348.7 / 339.3 | **344.0** | 227.3 | 244.7 | +51.4 % | +40.6 % |
| Agent turns: tool turns, median TTFT (s) | 0.095 / 0.086 | **0.090** | 0.144 | 0.178 | -37.4 % | -49.2 % |
| Agent turns: user turns, median TTFT (s) | 0.114 / 0.112 | **0.113** | 0.193 | 0.249 | -41.6 % | -54.6 % |
| Agent turns: all requests, median TTFT (s) | 0.088 / 0.088 | **0.088** | 0.111 | 0.192 | -20.6 % | -54.1 % |
| Boot to serving (s) | 30 / 31 | **30** | 79 | 324 | -61.4 % | -90.6 % |

- **Lost tasks** (HTTP 400 on a truncated tool call): planning T = 0 H2 2 of 4 tasks measured; T = 1 seed 1000 H1 3 of
  4; seed 20261210 H1 none (the row is H2 alone); default set T = 1 H1 2 of 5; C3 H2 8 of 12 (most of the gap between
  H2's 297.7 and H1's 425.9 tok/s); agent turns H1 `ud2` 1 of 2 tasks (30 / 35 requests per run).
- Planning and default-set rows decode different texts on the three engines (sampler, thinking length); Hyperflare
  thinks 7–18k tokens per planning task.
- The 400k essays' second pass re-sends the six prompts unchanged; Hyperflare re-prefilled them (91 s): its prefix tiers
  did not keep six ~401k contexts.

### Quality

Once, after H2's timed phases, not timed: the vLLM stack's `bench/run_quality.sh` at `7227aac` (through the proxy) and
the harness needles. White Whale: session cmp-20261221 N2; vLLM: session cmp-20261220 V2.

| Check | Hyperflare (2.65 bpw, T = 1 fixed) | White Whale (3 bpw, greedy) | vLLM (3 bpw, greedy) |
|---|---|---|---|
| GSM8K first 200 (sandboxed probe, thinking off) | 196 / 200 = 98.0 % | **198 / 200 = 99.0 %** | 197 / 200 = 98.5 % |
| HumanEval 164 (sandboxed, thinking off) | 158 / 164 = 96.3 % | **161 / 164 = 98.2 %** | 160 / 164 = 97.6 % |
| Short-context sweep | 11 / 11 | 11 / 11 | 11 / 11 |
| Tool calls | OK | OK | OK |
| Image input | 4 / 4 | 4 / 4 | 4 / 4 |
| Recipe needles ~100k / ~249k / ~448k | found / found / found | found / found / found | found / found / found |
| Harness needles 400k (`--seed 4102 --words 127000`) | 5 / 5 | 5 / 5 | 5 / 5 |
| Harness needles 100k, 400 / 2,000 tokens | 4 / 5, 5 / 5 | 4 / 5, 4 / 5 | 4 / 5, 5 / 5 |
| GSM8K-200 in llm-inference-bench (all at T = 1, concurrency 6) | 193 / 200 = 96.5 % | 192 / 200 = 96.0 % | 191 / 200 = 95.5 % |

- The differences are 1–5 items, inside the binomial interval (Wilson 95 % on 200 items spans about ±3 points).
  Sampling (T = 1 against greedy) and bit width are confounded in the probe; llm-inference-bench's GSM8K (all three
  sampled) has them level.
- In the timed 100k needle hash (thinking on, 400 tokens) Hyperflare's T = 1 reasoning used the whole budget on some
  depths and gave no answer; the quality needles above run with thinking off.

### What the bit width explains

Weights read per decoded token, from the safetensors headers of the EXL3 pack and the core's routed-expert size
(167.95 GiB for 15,360 experts, the card's figure):

| Weights read per step | White Whale / vLLM (3 bpw) | Hyperflare (2.65 bpw) |
|---|---:|---:|
| Routed experts, 6 of 384 per layer × 40 layers | 2.98 GiB | 2.62 GiB |
| Non-routed (attention 4.80, shared expert 1.32, `lm_head` 1.23, router and mixing 0.29) | 7.64 GiB (FP8 / BF16) | ~7.6 GiB (MXFP8 / BF16) |
| Total, one sequence | 10.62 GiB | ~10.3 GiB (−3.3 %) |
| With ~30 experts per layer touched by a draft-verify step | 22.6 GiB | ~20.8 GiB (−7.8 %) |

- The bit width can explain **3–9 % of decode speed** on weight-bound steps, less at long context, where KV reads add
  to both. Hyperflare's decode leads at 404k (+23 / +48 %), on the essays (+65 %) and at T = 1 (+42 to +55 %) are
  several times larger: the runtime, not the weight size, makes most of them.
- Hyperflare also streams ~7.6 % of its routed experts from host RAM (the pool), which works against it.
- Prefill is compute-bound; 2.65 against 3 bits alone predicts little there. TrellisMX's E2M1 / E4M3 codes map to the
  GPU's FP4 / FP8 tensor-core formats while EXL3's trellis codes must be decoded first: a format difference that may
  favour Hyperflare's prefill (+27 to +40 %); not measured separately.
- The model files: 386.17 GiB for Hyperflare (189 GiB of it MXFP8 Engram, 168 GiB routed experts) against 309 GiB
  (332 GB; 103 GiB int4 Engram, 190 GiB routed experts).

## Decode matrix

Hyperflare HM1 / HM2 against White Whale M1 / M2 (session cmp-20261221) and vLLM V1b / V2 (session decode-matrix,
2026-12-16), fixture and window as in that session ([fixture](decode-matrix-20261216.md#fixture)): per context an
untimed cold prime of six distinct modules, then per client count a warm-up wave and two measured waves; the
aggregate window opens at the first client's first token. Aggregate tok/s; per-client rates in the last column.

| Context | C | Hyperflare (2.65 bpw) | Valid measured waves HM1 / HM2 | First-token spread (s) | White Whale (3 bpw) | vLLM (3 bpw) | Δ HF vs WW | Δ HF vs vLLM | Per client: HF / WW / vLLM |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| ~4k | 1 | **451** | 2 / 2 | 0.0 | 423 | 278 | +6.7 % | +62.4 % | 451 / 423 / 278 |
| ~4k | 2 | **613** | 2 / 2 | 0.2 | 598 | 419 | +2.5 % | +46.4 % | 330 / 343 / 216 |
| ~4k | 3 | 716 | 2 / 2 | 0.3 | 717 | 531 | -0.2 % | +34.8 % | 268 / 328 / 183 |
| ~4k | 4 | 805 | 2 / 2 | 0.3 | 796 | 606 | +1.1 % | +32.8 % | 219 / 276 / 157 |
| ~4k | 5 | 842 | 2 / 2 | 0.8 | 856 | 426 | -1.6 % | +97.8 % | 192 / 240 / 87 |
| ~4k | 6 | 889 | 2 / 2 | 1.0 | 902 | 702 | -1.5 % | +26.5 % | 170 / 209 / 120 |
| ~25k | 1 | 443 | 2 / 2 | 0.0 | 450 | 276 | -1.5 % | +60.6 % | 443 / 450 / 276 |
| ~25k | 2 | 471 | 2 / 2 | 1.8 | **615** | 422 | -23.4 % | +11.8 % | 299 / 369 / 217 |
| ~25k | 3 | 535 | 2 / 2 | 2.8 | **732** | 506 | -26.9 % | +5.7 % | 252 / 296 / 178 |
| ~25k | 4 | 586 | 2 / 2 | 4.6 | **814** | 578 | -28.0 % | +1.4 % | 217 / 251 / 150 |
| ~25k | 5 | 630 | 2 / 2 | 5.6 | **875** | 405 | -28.0 % | +55.4 % | 185 / 218 / 85 |
| ~25k | 6 | 719 | 2 / 2 | 6.2 | **869** | 642 | -17.3 % | +12.1 % | 175 / 184 / 113 |
| ~32k | 1 | 424 | 2 / 2 | 0.0 | **603** | 276 | -29.7 % | +53.6 % | 424 / 603 / 276 |
| ~32k | 2 | 467 | 2 / 2 | 1.9 | **634** | 412 | -26.4 % | +13.3 % | 312 / 400 / 214 |
| ~32k | 3 | 497 | 2 / 2 | 3.8 | **683** | 478 | -27.3 % | +4.0 % | 251 / 314 / 170 |
| ~32k | 4 | 567 | 1 / 2 | 5.8 | **749** | 557 | -24.2 % | +1.9 % | 229 / 260 / 147 |
| ~32k | 5 | 634 | 2 / 2 | 6.2 | **800** | 392 | -20.7 % | +62.0 % | 196 / 224 / 81 |
| ~32k | 6 | 640 | 1 / 0 | 8.4 | **811** | 648 | -21.1 % | -1.2 % | 168 / 190 / 113 |
| ~128k | 1 | 411 | 2 / 2 | 0.0 | **456** | 261 | -9.9 % | +57.6 % | 411 / 456 / 261 |
| ~128k | 2 | n/a | 0 / 0 | - | **524** | 380 | - | - | n/a / 325 / 198 |
| ~128k | 3 | n/a | 0 / 0 | - | **632** | 466 | - | - | n/a / 264 / 168 |
| ~128k | 4 | n/a | 0 / 0 | - | **706** | 519 | - | - | n/a / 219 / 140 |
| ~128k | 5 | n/a | 0 / 0 | - | **760** | 370 | - | - | n/a / 190 / 78 |
| ~128k | 6 | n/a | 0 / 0 | - | **728** | 572 | - | - | n/a / 164 / 105 |
| ~400k | 1 | **441** | 2 / 2 | 0.0 | 423 | 265 | +4.2 % | +66.3 % | 441 / 423 / 265 |
| ~400k | 2 | n/a | 0 / 0 | - | **495** | 341 | - | - | n/a / 287 / 184 |
| ~400k | 3 | n/a | 0 / 0 | - | **594** | 437 | - | - | n/a / 244 / 156 |
| ~400k | 4 | n/a | 0 / 0 | - | **663** | 460 | - | - | n/a / 209 / 124 |
| ~400k | 5 | 427 | 0 / 2 | 12.9 | **687** | 331 | -37.8 % | +29.0 % | 128 / 179 / 73 |
| ~400k | 6 | n/a | 0 / 0 | - | **687** | 507 | - | - | n/a / 155 / 92 |

- **Why cells are missing:** each wave asks for different functions at the end of the same user message, so
  Hyperflare re-prefills every client's whole context ([API differences](#api-differences)); White Whale and vLLM reuse
  the token prefix. At ~128k and ~400k a client's re-prefill (17.6 s at ~400k) outlasts another client's decode, the
  streams stop overlapping, and `edit_scaling.py` rejects the wave. ~400k C5 has two valid waves in HM2 only.
- **The aggregate counts the re-prefill:** the window opens at the first client's first token, so Hyperflare's
  1.8–8.4 s first-token spread at ~25k–32k lowers its aggregate. Per client (each from its own first token) White
  Whale still leads at C ≥ 2 (Hyperflare −5 to −22 % at ~25k–32k).
- **Where Hyperflare leads:** C1 at ~4k and ~400k, C2 at ~4k; the cold primes at ~4k / ~25k / ~128k / ~400k (last
  first token 2.0 / 8.7 / 34.5 / 106.6 s against White Whale's 2.3 / 11.3 / 41.6 / 117.2 s).
- The matrix is greedy for White Whale and vLLM and sampled for Hyperflare; greedy code edits are where White Whale's
  lookup drafts accept most.

## llm-inference-bench

[local-inference-lab/llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) 0.9.2 (commit
`13ffdf5`, its venv) with the commands of session llm-inference-bench-20261221 (only `--output` differs): Hyperflare on
H1's boot after the suite; White Whale (production) and vLLM from that session, one run each (its raw data:
`benchmarks/results/agents/llm-inference-bench-20261221/`). The tool sends no temperature, so every engine samples at
its default T = 1, with `ignore_eos`; it detects Flare and reads its Prometheus counters. The tool is published by the
same lab as the core.

| Cold prefill (standalone) | Hyperflare (2.65 bpw) tok/s | White Whale (3 bpw) tok/s | vLLM (3 bpw) tok/s | Δ HF vs WW |
|---|---:|---:|---:|---:|
| 32k | **22,115** | 14,459 | 13,166 | +52.9 % |
| 128k | **23,086** | 15,632 | 13,717 | +47.7 % |

| Context | C | Hyperflare (2.65 bpw) tok/s | White Whale (3 bpw) tok/s | vLLM (3 bpw) tok/s | Δ HF vs WW | Hyperflare TTFT p50 s | White Whale TTFT p50 s | vLLM TTFT p50 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | **231.0** | 187.3 | 89.3 | +23.3 % | **0.028** | 0.041 | 0.218 |
| 0 | 2 | **359.2** | 205.8 | 134.8 | +74.5 % | **0.043** | 0.075 | 0.289 |
| 0 | 4 | **521.1** | 414.1 | 168.7 | +25.8 % | **0.054** | 0.091 | 0.502 |
| 0 | 6 | **655.1** | 446.6 | 190.7 | +46.7 % | **0.061** | 0.205 | 0.543 |
| 64k | 1 | **233.5** | 160.7 | 99.9 | +45.3 % | **0.037** | 0.042 | 0.288 |
| 64k | 2 | **369.2** | 266.8 | 136.5 | +38.4 % | **0.054** | 0.079 | 0.380 |
| 64k | 4 | **515.3** | 375.1 | 173.8 | +37.4 % | **0.055** | 0.133 | 0.750 |
| 64k | 6 | **638.0** | 413.0 | 197.2 | +54.5 % | **0.123** | 0.184 | 0.638 |
| 128k | 1 | **230.7** | 160.9 | 100.8 | +43.4 % | **0.043** | 0.060 | 0.324 |
| 128k | 2 | **356.1** | 285.6 | 130.5 | +24.7 % | **0.054** | 0.100 | 0.495 |
| 128k | 4 | **517.2** | 350.2 | 163.5 | +47.7 % | **0.067** | 0.110 | 0.766 |
| 128k | 6 | **652.6** | 370.1 | 201.9 | +76.3 % | **0.151** | 0.357 | 1.208 |

| GSM8K-200, concurrency 6 | Hyperflare (2.65 bpw) | White Whale (3 bpw) | vLLM (3 bpw) |
|---|---:|---:|---:|
| Correct (Wilson 95 %) | 193 / 200 = 96.5 % (93.0–98.3) | 192 / 200 = 96.0 % (92.3–98.0) | 191 / 200 = 95.5 % (91.7–97.6) |

- The three engines' like-for-like sampling comparison: all at T = 1. Hyperflare leads every cell; the bit width covers
  3–9 % of it.

### Correction (2026-12-21): White Whale after the usage fix

The White Whale columns above are the tool's own aggregates from v1.5.0, which sent no `continuous_usage_stats`: the
tool credited each request at its end, −9 to +28 % off the engine's counts
([session bench-compat](bench-compat-20261221.md#earlier-white-whale-numbers-from-the-tool)). Below, White Whale is
the same command measured 2026-12-21 on `white-whale:9aa9b52` after the usage fix
([re-run](bench-compat-20261221.md#llm-inference-bench-re-run): the tool's aggregate within ±0.1 % of the server-side
count; harness pins, decode-KV reuse off; one run). Hyperflare and vLLM are unchanged; the TTFT columns above are not
re-stated (client-side, unaffected by the usage gap).

| Cold prefill (standalone) | Hyperflare (2.65 bpw) tok/s | White Whale (3 bpw) tok/s | vLLM (3 bpw) tok/s | Δ HF vs WW |
|---|---:|---:|---:|---:|
| 32k | **22,115** | 14,623 | 13,166 | +51.2 % |
| 128k | **23,086** | 16,209 | 13,717 | +42.4 % |

| Context | C | Hyperflare (2.65 bpw) tok/s | White Whale (3 bpw) tok/s | vLLM (3 bpw) tok/s | Δ HF vs WW |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | **231.0** | 132.5 | 89.3 | +74.3 % |
| 0 | 2 | **359.2** | 217.0 | 134.8 | +65.5 % |
| 0 | 4 | **521.1** | 327.2 | 168.7 | +59.3 % |
| 0 | 6 | **655.1** | 394.0 | 190.7 | +66.3 % |
| 64k | 1 | **233.5** | 140.8 | 99.9 | +65.8 % |
| 64k | 2 | **369.2** | 221.0 | 136.5 | +67.1 % |
| 64k | 4 | **515.3** | 316.9 | 173.8 | +62.6 % |
| 64k | 6 | **638.0** | 378.7 | 197.2 | +68.5 % |
| 128k | 1 | **230.7** | 138.6 | 100.8 | +66.5 % |
| 128k | 2 | **356.1** | 212.8 | 130.5 | +67.3 % |
| 128k | 4 | **517.2** | 327.6 | 163.5 | +57.9 % |
| 128k | 6 | **652.6** | 385.3 | 201.9 | +69.4 % |

- Hyperflare's lead over White Whale is +58 to +74 % in every decode cell (was read as +23 to +76 %).

### Correction (2026-12-21, later): White Whale in production

The re-run above used the harness test pins (decode-KV reuse and own-output replay off), not production. Production
White Whale as it serves (`white-whale:9aa9b52`, same command, one run,
[report](llm-inference-bench-prod-20261221.md)): C1 / C6 151 / 402 (context 0), 143 / 388 (64k), 146 / 390 (128k)
tok/s; prefill 14,518 / 16,163 tok/s. Hyperflare's lead is +53 to +67 % per decode cell, +52 / +43 % on prefill. The
tables above are unchanged.

- *Also (2026-12-21):* the tool's GSM8K mode requests temperature 0, so White Whale and vLLM decoded greedily there;
  only Hyperflare (fixed T = 1) sampled. "All at T = 1" in the GSM8K rows of this report is wrong.

## Hyperflare's card against this session

| Measure | Card (`gb202-tp2-pool`, 76G pool) | This session |
|---|---|---|
| Cold prefill | 23.0k / 24.0k / 23.6k tok/s at 128K / 262K / 524K | 21.9k / 21.6k tok/s at 196k / 505k (fixtures); 23.1k at 128k (llm-inference-bench) |
| Decode 32K, C1 / C4 | 167.9 / 521.4 tok/s | ~32k matrix C1 / C4 424 / 567 tok/s; llm-inference-bench 64k C1 / C4 234 / 515 tok/s |
| KV capacity | 7.08M tokens | not measured |

- The card's harness, prompts and sampling are not stated, so its decode rows are not comparable with ours. Its
  prefill is 5–9 % above our fixtures' and level with llm-inference-bench's; this host lacks the driver settings
  flare's preflight asks for.

## Not run, or partly

| Fixture | Status | Why |
|---|---|---|
| Decode matrix ~128k / ~400k, C2–C6 (except ~400k C5 in HM2) | no valid wave | re-prefill per wave; the streams do not overlap ([matrix](#decode-matrix)) |
| Decode matrix ~32k C4 / C6 | one valid wave in one run | the same |
| Planning and default-set T = 1 arms, agent turns `ud2` | partly | HTTP 400 on a truncated tool call ([API differences](#api-differences)) |
| Greedy decoding | not possible | the core fixes T = 1 |
| 505k cold prompt | ran | context 1,048,576 tokens |

## Faults, disk, Xid

| Check | Result |
|---|---|
| Kernel Xid count | 0 before and after every boot (four runs, four probes, two aborted starts, one refused start) |
| Fatal, panic, CUDA error lines | none |
| Client failures | H1 4, H2 2 (the HTTP 400s); HM1 12, HM2 10 cells incomplete (the overlap rule) |
| `/home` free | 900–903 GiB throughout |
| Production down | 15:10 – 15:12 (P0, refused by the preflight), 15:12 – 15:14 (P0), 15:15 – 15:17 (P1), 15:18 – 15:20 and 15:23 – 15:27 (aborted starts), 15:27 – 15:30 (P2), 15:32 – 15:34 (P3), 15:34 – 18:04 (the runs) |

- **Aborted starts:** the first H1 start (15:18) sourced its helpers in the wrong order and stopped before the boot; the
  second (15:23) was stopped after the prime's HTTP 400 on `count_tokens` (the container drained by SIGTERM). Both under
  [aborted-start/](../results/agents/hyperflare-20261221/aborted-start/).

## Production at the end

| Item | Value |
|---|---|
| Restore | the driver's `EXIT` trap with the rotation tool, 18:03; `/health` 200 at 18:04 |
| Container / image | `white-whale` on `white-whale:latest` = `sha256:29469fd857ad` (`c346924`), unchanged |
| Environment | the restored container's `WW_*` / `CUDA_*` environment equals the pre-run record |
| Chat through LiteLLM | `DeepSeek V4.1 Flash`, one turn answered "HARBOR" as asked, `finish: stop` ([production-after-chat.json](../results/agents/hyperflare-20261221/production-after-chat.json)) |
| Xid | 0 |
| Hyperflare core | left at `/mnt/models/dsv41-flash-1214-trellismx-2.65-flare` (386.17 GiB) |

## Raw data

[`results/agents/hyperflare-20261221/`](../results/agents/hyperflare-20261221/): `run.log`, `host-check-*.txt`,
`host-settings-*.txt`, `core-inspect.txt`, `flare-doctor.txt`, `probe/` (P0–P3), `aborted-start/`, `headline.json`
(the per-row numbers for the infographic), `quality.json`, `matrix.json`, `matrix-cmp.json`;

- `cmp/`: per suite run `<run>.meta`, `.ambient`, `.smi.csv`, `.vram`, `.models.json`, `.server.log.gz`, client JSONL
  per fixture, `/metrics` snapshots (Prometheus text and JSON), `host-state-<run>-<phase>.txt`; `runs.jsonl`,
  `app_runs.jsonl`, `three_way.json`, `tables-three-way.md`, the quality outputs;
- `runs/`: per matrix run the same files and per context `<run>-<ctx>-prime.jsonl`, `-c1.jsonl` … `-c6.jsonl`;
- `llmbench/`: the tool's JSON and console output for Hyperflare, `llmbench.json`, `tables-llmbench.md`.
