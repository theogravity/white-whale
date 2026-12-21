# Requirements

What a host needs to run White Whale, for anyone choosing or checking hardware before setup: hardware, software, sizing, memory and storage budget, and platform caveats. Summary: [README, Requirements](../README.md#requirements).

## Requirements table

| What | Needed | Notes |
|---|---|---|
| GPUs | **2 × NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)** | Enforced at startup and assumed by the sizing ([below](#gpu-check-and-fixed-sizing)). Other GPUs on the host are fine; `WW_GPUS` picks the two |
| NVIDIA driver | 615.71.09 tested | It reports CUDA 13.4; the CUDA 13.5 runtime runs on it through minor-version compatibility |
| Docker / Compose | Docker 29.10.1 with Compose v5.8.0 tested | No lower bound is claimed; Compose must support nested `${A:-${B:?}}` defaults and `runtime:` |
| NVIDIA Container Toolkit | The `nvidia` runtime registered (`sudo nvidia-ctk runtime configure --runtime=docker`; tested 1.20.2) | Compose selects the GPUs through `runtime: nvidia` + `NVIDIA_VISIBLE_DEVICES` |
| Host RAM | 256 GB tested; 192 GB and 128 GB run with the settings files in `deploy/` (not benchmarked) | Budget [below](#memory-and-storage-budget); [smaller hosts](#smaller-hosts-192-gb-and-128-gb) |
| Storage | NVMe: ~328 GiB model pack + ~192 GiB for the prefix (64 GiB) and live-swap (128 GiB) tiers | The Engram tables are read randomly from the pack |
| CPU | x86-64; tested on a 24-core Threadripper PRO 9965WX | Set `RAYON_NUM_THREADS` to the physical core count (default 24, this host's; not derived) |
| Model | [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000), revision `aae4c05689a832b9e9c2ab682c4674a1537bd6a2` | The 1214 pack only: the engine refuses any other checkpoint at boot ([below](#model-pack)) |
| Container paths | `/mnt/models/dsv41-flash-1214-exl3`, `/prefix`, `/plans` | Container paths are fixed; only the host side is configurable |
| Build | Docker BuildKit only (`deploy/build-image.sh source`), or on the host: CUDA 13.5 toolkit, Rust 1.100, FlashInfer `946200de` (`deploy/build-image.sh host`) | [Build the image](setup.md#build-the-image) |

## Model pack

| Pack | Repository and revision | Served by |
|---|---|---|
| 1214 (recommended, the only one this version serves) | [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) at `aae4c05689a832b9e9c2ab682c4674a1537bd6a2`; default directory `/mnt/models/dsv41-flash-1214-exl3` | This version (`src/pack.rs` checks `config.json` at boot) |
| 1017 | [`diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) at `6110453b901e4b51da66f539f3802b5c7f18e8e8` (the workstation's weights carry `451f7dcb`, byte-identical weight and JSON files) | The `1017-pack` tag, image `ghcr.io/theogravity/white-whale:1017` (same digest as `0.1.1`) |

- Both revisions were read from each download's `.cache/huggingface` metadata. Later revisions of either repository are untested.
- What differs between the packs and what the engine does about it: [1214 pack note](notes/pack-1214-2026-12-14.md).
- The build reads the pack's `recipe/kernels/` (`WW_RECIPE_DIR`); those files are byte-identical in both packs.

## GPU check and fixed sizing

- The engine refuses to start unless exactly two CUDA devices are visible and both report a name containing "RTX PRO 6000" and compute capability 12.0 (memory size is not checked).
- Kernels are built for sm_120 only (`WW_CUDA_ARCH` sm_120 / sm_120f / sm_120a).
- `plans/cold-local.json` depends on the model and the 2 × 96 GB split, not on the host.

The sizing is fixed, not re-derived per host, and assumes these cards:

| Setting | TP2 profile | Base `compose.yml` alone |
|---|---:|---:|
| Expert cache per GPU | 80 GiB | 88 GiB |
| MoE headroom | 1 GiB | 4 GiB |
| Transient pool | 12 GiB | 4 GiB |

It also assumes a 524,288-token context, six resident sessions and the KV tiers [below](#memory-and-storage-budget).

## Memory and storage budget

| Use | Size |
|---|---|
| Pinned cold experts (host RAM) | ~70 GB |
| Page cache for the Engram tables (host RAM) | ~100 GB |
| Engine process (host RAM) | ~12 GB |
| Live-KV RAM tier + prefix RAM tier (host RAM) | 48 GiB + 6 GiB = 54 GiB |
| Vision encoder weights, pinned at boot (host RAM; `WW_VISION=0` removes them) | 926 MiB ([session vision](../benchmarks/reports/vision-20261217.md)); per image in flight, its raw bytes plus ≤ 20 MiB of patches (design estimate, [design note §6](notes/vision-design-2026-12-16.md#6-budget-estimates-until-measured)) |
| Model pack (NVMe) | ~328 GiB |
| Prefix tier + live swap (NVMe) | 64 GiB + 128 GiB = ~192 GiB |

## Smaller hosts (192 GB and 128 GB)

**Yes, both run**, with one settings file passed after `deploy/.env`. Boot and workload verified 2026-12-21 under a
memory cap (single samples, not a benchmark; [report](../benchmarks/reports/smaller-hosts-20261221.md)):

| Host RAM | Settings file | Answer | What changes |
|---|---|---|---|
| 256 GB | none | Yes, tested | The published numbers |
| 192 GB | `deploy/ram-192gb.env` | Yes, verified | Swap RAM tier 48 → 8 GiB; Engram readahead off. Cold prefill 1.3–1.7× the 256 GB time, decode 4–6 % lower |
| 128 GB | `deploy/ram-128gb.env` | Yes, verified, slower | Swap tier 48 → 2 GiB, prefix RAM tier 6 → 4 GiB; Engram readahead off. Cold prefill 2.6–2.9× the 256 GB time, decode 9–15 % lower |
| Under 128 GB | none | No (estimate, not tested) | The pinned host memory (~64 GiB), the RAM tiers and the 16 GB reserve leave ~2 GiB of page cache on a 96 GB host |

```sh
docker compose --env-file deploy/.env --env-file deploy/ram-192gb.env -f deploy/compose.published.yml up -d
```

### Reserve for the OS and other programs

Both files leave **8–16 GB** of host RAM to the OS and other programs. The verification used the 16 GB end: the engine
container was capped at host RAM minus 16 GB (163 GiB and 104 GiB).

### Verification 2026-12-21

Image `white-whale:c346924` (v1.5.0), production's compose files plus the settings file; one boot per configuration
([report](../benchmarks/reports/smaller-hosts-20261221.md)).

| Measure | 256 GB (production) | 192 GB (163 GiB cap) | 128 GB (104 GiB cap) |
|---|---:|---:|---:|
| Boot (`/metrics` `boot_time_s`, pack not in the page cache) | 93 s | 87 s | 86 s |
| Cold 60k TTFT | 3.8 s | 6.5 s | 11.0 s |
| Cold 196k TTFT | 12.1 s | 15.6 s | 31.1 s |
| C1 decode ~25k / ~400k (tok/s) | 532 / 471 | 513 / 448 | 484 / 402 |
| C6 decode ~25k (tok/s) | 932 | 873 | 799 |
| Engram tables in the page cache during the workload | 100 % | 71–82 % | 16–25 % |
| OOM kills, request errors, engine faults, new Xid | — | 0 | 0 |

- **256 GB column:** TTFT from [session cmp-20261221](../benchmarks/reports/final-native-vs-vllm-20261221.md) (mean of
  N1 / N2), decode from its matrix runs (first measured wave), boot from production's restart after this verification.
- **Workload:** cold 60k and 196k prompts, C1 decode of 1,500 tokens at ~25k and ~400k, six concurrent sessions at
  ~25k, a three-turn chat with decode-KV reuse (`kv_reused_decode_rows` rose by 50), one image request. Every
  single-shot output was hash-identical to the 256 GB references.
- **Engram readahead (`WW_ENGRAM_RANDOM_READ=1`):** both files set it. A missed 128-byte row otherwise pulls ~128 KiB
  into the page cache and evicts other rows. Without it: 128 GB cold 60k / 196k 46.8 / 160.5 s (111 GiB cap);
  192 GB 10.8 / 17.5 s (163 GiB cap).
- **Fewer concurrent sessions do not help:** `WW_MAX_SEQS=4` on 128 GB left the expert-cache capacity (12,902 slots,
  set by `WW_MOE_CACHE_GIB`), the TTFTs and C1 decode unchanged; only C6 dropped (two sessions waited).

### Host RAM budget per configuration (GiB)

Measured on the verification boots, with both RAM tiers counted full:

| Use | 256 GB (238 GiB) | 192 GB (179 GiB) | 128 GB (119 GiB) |
|---|---:|---:|---:|
| Pinned host memory: cold experts (`cold-planning-1214.json`, 4,900 experts, 60.8), embedding table (1.2), vision encoder (0.9, `WW_VISION=0` removes it), staging | 64.4 | 64.4 | 64.4 |
| Engine process and its kernel memory | ~2.2 | ~2.2 | ~2.2 |
| Live-KV swap RAM tier (`WW_SWAP_RAM_MIB`) | 48 | 8 | 2 |
| Prefix RAM tier (`WW_PREFIX_RAM_MIB`; decode-KV reuse lives here) | 6 | 6 | 4 |
| OS and other programs (8–16 GB reserve) | 7.5–14.9 | 7.5–14.9 | 7.5–14.9 |
| **Left for the page cache with the 16 GB reserve** | **~103** | **~83** | **~32** |

- **Page cache:** the Engram tables (~103 GiB) share it with the pack's other files and the prefix tier's disk writes,
  so less of the tables stays cached than the last row suggests. Rows that are not cached are read from the NVMe pack
  during prefill and decode.
- **Swap tier:** it holds suspended live requests only when more than six run at once (`WW_MAX_SEQS`); a smaller RAM
  tier moves them to the NVMe swap tier sooner. The RAM tiers fill on demand.
- **Keep the pack on a fast NVMe drive** on these hosts; the Engram reads come from it.

## Platform

- White Whale was built and tuned on the [benchmark workstation](../README.md#benchmark-workstation), and every published number comes from it.
- Other systems that meet the hard requirements (two RTX PRO 6000 cards, ≥ 256 GB RAM) can run it but may not reach the same performance. Other platforms are untested.
- The CPU model is not the constraint: decode is GPU-paced. At six sessions the host spends 33.4 ms of each step waiting in the route read-back ([kernel roofline](notes/kernel-roofline-r73-2026-12-07.md)).
- Other x86-64 CPUs are untested; set `RAYON_NUM_THREADS` to their physical core count.
- The GPUs need two CPU-attached PCIe slots, for two kinds of traffic:
  - cold experts are copied from pinned host RAM over PCIe ([static expert placement](notes/static-expert-placement.md));
  - the two cards exchange activations peer-to-peer in every layer ([hop fusion](notes/r4-9-hop-fusion-2026-12-06.md)).
- The link generation and width of the tested Threadripper PRO slots were not recorded.
- **Untested:** a platform that splits the lanes x8 + x8 (as AM5 boards do) halves each card's link bandwidth for expert fetches and peer-to-peer copies; expect lower throughput at high concurrency.
- Host RAM: 256 GB is the tested configuration. The budget above leaves ~103 GiB for the page cache with both RAM tiers full and a 16 GB reserve; smaller hosts need the settings in [Smaller hosts](#smaller-hosts-192-gb-and-128-gb).
- The model pack needs an NVMe drive, because the Engram tables are read randomly from it (the tested pack drive sits on a PCIe Gen5 x4 link, [round 8](../benchmarks/reports/round8-20261129.md)).
- The optional CPU-experts path (`WW_CPU_EXPERTS=1`) pays off only from about 180 GB/s of DRAM bandwidth ([research note](notes/research-next-levers-2026-11-30.md)). It is off in production; platforms with less memory bandwidth leave it off.
