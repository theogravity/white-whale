<!-- status: open
conclusion: Phase 1 (specification, CPU only) 2026-12-21: GO. White Whale can serve Local Inference Lab's TrellisMX 2.65 bpw DeepSeek V4.1 Flash 1214 model with its weights unchanged, beside the EXL3 pack in the same image (format chosen at boot). Load the source branch (per-layer, per-rank sidecars plus the QAD non-expert file) over the official 1214 base shards, not the compiled gb202 core: the core's dense weights sit in anonymous kernel-prepared allocations (0 named views) and its drafter was re-quantized at export, although its expert streams and Engram rows are byte-identical to the source and the official files. The expert format is EXL3's trellis (16x16 tiles of 256 tail-biting 16-bit windows, same bit order and lane map, EXL3's MCG state law) plus a quantizer to E2M1 (k2, p25, k3) or E4M3 (k4), UE8M0 scales per 32 inputs and a coupled H512/H128 boundary; a CPU decode of four layer-0 experts matches the official MXFP4 weights (cosine 0.94 / 0.97 / 0.984 / 0.996 for k2 / p25 / k3 / k4). The decode kernels can be parameterised from moe.cu; the boundaries, the 2.5-bit pair rate, variable slot sizes and the prompt kernels are new. Estimate: correct end-to-end serve after phases 2-3 (~22 agent-days, ~8 GPU hours), competitive after phases 4-6 (~52 agent-days in total, ~42 GPU hours), dual-format support included (+6 days over a TrellisMX-only port).
-->
# TrellisMX 2.65 bpw support: specification and plan (2026-12-21)

Phase 1 design record for whoever builds or reviews TrellisMX support in White Whale: which files to load, the exact
weight format, what changes in the engine, how to verify it and what it costs. CPU only; no GPU was used.

Branch `feature/trellismx` from `main` `4775f8c3`. Evidence scripts and their output:
[`benchmarks/results/agents/trellismx-phase1-20261221/`](../../benchmarks/results/agents/trellismx-phase1-20261221/).

## 0. Summary

| Question | Answer |
|---|---|
| Goal (user decision) | White Whale serves `local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE` unchanged, so it and Hyperflare can be compared on identical weights ([why](#61-why)) |
| Second requirement (user decision) | One engine and image serve both the Diffbot EXL3 pack (unchanged behaviour, bit-identical outputs) and TrellisMX, chosen at boot ([§4.3](#43-dual-format-design)) |
| Artifact | The **source branch** over the official 1214 base shards ([§1](#1-which-artifact-to-load)) |
| Expert format | EXL3's trellis stream and MCG state law, plus an E2M1 / E4M3 quantizer, UE8M0 K32 scales and a coupled H512 / H128 boundary ([§2](#2-the-trellismx-expert-format)) |
| Verified on the CPU | Decoded layer-0 experts match the official MXFP4 weights at all four rates ([§2.5](#25-cpu-check-against-the-official-weights)) |
| Kernels | Decode: parameterise `native/moe.cu`'s tile loop. New: boundaries, the 2.5-bit pair rate, block scales, prompt kernels ([§2.8](#28-reuse-verdict)) |
| Verdict | **GO** ([§6](#6-verdict-and-plan)) |
| Cost (estimates) | Correct serve: phases 2–3, ~22 agent-days, ~8 GPU hours. Competitive: phases 2–6, ~52 agent-days, ~42 GPU hours |

## 1. Which artifact to load

### 1.1 What each artifact contains

| Artifact | Where | Contents | Size |
|---|---|---|---:|
| `gb202` branch (compiled Flare core, `be569936ac21`) | `/mnt/models/dsv41-flash-1214-trellismx-2.65-flare` | `model.safetensors` (signed protobuf manifest, tokenizer), `weights/` (`shard-00`/`shard-01` LCM shards, `shared/`, `tp1/`, `tp2/`), `deployments/gb202-tp{1,2}-pool/rank-*/` (cubins, CUDA graphs, initial state) | 386 GiB |
| `source` branch | HF only; small files in `/mnt/models/dsv41-flash-1214-trellismx-2.65-source` | `trellismx_tp2/layer-{000..039}-rank-{0,1}.safetensors` (80 sidecars, 167.95 GiB), `model-1214-nonexpert.safetensors` (7.4 GiB), `model-qad-engram-norm-delta.safetensors` (310 MiB), `assignment_1214_2600bpw_v7.json`, `config.json`, index, `assemble_carrier.sh` | 176 GiB |
| Official 1214 base shards 1, 2, 43–48 | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa` | Embed, head, vision patch / aligner, final norm, MTP (DSpark) layers, MXFP8 Engram tables | ~211 GB |
| EXL3 pack shards 1, 2, 43 | `/mnt/models/dsv41-flash-1214-exl3` | Byte-identical to the official shards (SHA-256 equal to the HF LFS ids `17a6baca…`, `c388fc7b…`, `e9de2207…`) | 2.8 GB |

### 1.2 The compiled core, decoded

The core's `model.safetensors` holds five U8 tensors (`flare.manifest`, `flare.locations`, `frontend.tokenizer`, two
`align.*`). The manifest is a `ProtectedCore` protobuf (`helios/proto/core.proto`); decoded with `protoc` on the CPU
([`m1.py`](../../benchmarks/results/agents/trellismx-phase1-20261221/m1.py)):

| Finding | Evidence |
|---|---|
| Two deployments, `gb202-tp1-pool` (1 rank) and `gb202-tp2-pool` (2 ranks); model identity `carrier_1214_265bpw_v7_flare` | [`manifest_ranks.out`](../../benchmarks/results/agents/trellismx-phase1-20261221/manifest_ranks.out) |
| No named weights: every `RankBody` has **0** `PreparedWeightView`s; weights are byte slices copied into anonymous allocations (`device-126` 10.4 GiB, `device-20`, `host-0` …) by 2,745 / 2,868 `Initializer`s | same |
| Routed-expert streams are the source sidecars' bytes: each expert's extent (directory `[u32 segment, u32 reserved, u64 offset, u64 nbytes]`, `core.proto` `ExternalExtentTable`) equals gate ‖ up ‖ down tiles of its rate bank, SHA-256 equal for 8 of 8 layer-0 experts checked | [`cmp_ext.out`](../../benchmarks/results/agents/trellismx-phase1-20261221/cmp_ext.out) |
| `extents-experts-seg-000` (1,756,200,960 bytes) = the sum of the eight `w*_trellis_*` banks of `layer-000-rank-0` | sidecar header sizes |
| Engram tables are the official MXFP8 rows, with the 24 hash-head sub-tables permuted (even heads in `shard-00`, odd in `shard-01`; offsets in the signed `EngramTable.hash.offsets`) | [`cmp_engram4.out`](../../benchmarks/results/agents/trellismx-phase1-20261221/cmp_engram4.out), [`engram_tables.out`](../../benchmarks/results/agents/trellismx-phase1-20261221/engram_tables.out) |
| Per-layer `intermediate_scales_fp16`, `gate_up_suh_fp16`, `down_svh_fp16` appear raw in `weights/tp2/rank-*/group-000`; the CSF scale bitplanes were not found raw (prepared form) | byte search over the 60 group files |
| The drafter is re-quantized at export | the card's export flags `--draft-head-quantization nvfp4 --markov-head-quantization fp8` |

### 1.3 Recommendation

- **Load the source branch** as the canonical weights, over the official base shards. Reasons:
  - named tensors with per-tensor SHA-256 in each sidecar's metadata and a fixed schema
    (`trellismx-p8-coupled-per-expert-rank.v2`);
  - the non-expert QAD weights (`model-1214-nonexpert.safetensors`) exist only there in a readable form;
  - the compiled core's dense weights are in kernel-prepared layouts without names, and its drafter is not the
    published one. Mapping them would mean reverse-engineering Flare's preparation;
  - the source layout is the publisher's documented rebuild path (`assemble_carrier.sh`), so other hosts can repeat it.
- **Directory layout ("carrier")**, as `assemble_carrier.sh` builds it, with two differences:
  - the QAD delta is applied by the loader as a by-name overlay instead of rewriting shards 43 / 47 / 48 (the script
    copies ~200 GB to change 9 tensors);
  - on this host, shards 1, 2 and 43 are links to the EXL3 pack's identical copies.
- **Engram on this host:** two options, decision for phase 2:
  - download official shards 47 / 48 (203 GB), no code indirection;
  - or read the gb202 core's `weights/shard-0{0,1}/engram-*` files through a generated head-offset map (0 bytes
    downloaded; the rows are verified identical). Portable hosts use the first.
- Downloads for phase 2: the source branch (176 GiB) and official shards 44–46 (~7 GB, the published drafter) plus,
  with the first Engram option, 47 / 48. `/mnt/models` has 1.1 TB free.

### 1.4 Licences

| Item | Licence | Use in White Whale |
|---|---|---|
| TrellisMX model, both branches | MIT (`LICENSE` in the repo, Local Inference Lab) | Loaded at run time, not distributed; a `THIRD_PARTY_NOTICES.md` row like Diffbot's |
| DeepSeek V4.1 Flash 1214 base | MIT | As today |
| Hyperflare runtime (`NVIDIA/hyperflare-inference` `305cd673`), recipes (`local-inference-lab/hyperflare-recipes` `e3e874ad`) | Apache-2.0 (NVIDIA copyright) | Format reference only; no code copied |
| b12x kernels and references (`local-inference-lab/flashinfer` `f09fca28`, `flashinfer/experimental/b12x/`) | Apache-2.0 | A port of the CPU reference decode (`npk_state_law.py`, `testing/reference/trellismx_moe.py`) into a White Whale test tool needs the Apache-2.0 notice in `THIRD_PARTY_NOTICES.md` |

The benchmarked Hyperflare image ran revision `8fee68f4`
([BENCHMARKS.md](../../BENCHMARKS.md#white-whale-vs-hyperflare)); the clones read here are newer. The format is pinned
by the sidecar schema, not by the runtime revision.

## 2. The TrellisMX expert format

### 2.1 Sidecar tensors

`trellismx_tp2/layer-000-rank-0.safetensors` (header read over HTTP ranges, then downloaded, 1.8 GB). `E` = experts
of that rate in this layer-rank; `I_r` = 1,152 intermediate channels per rank; `H` = 5,120.

| Tensor | dtype | Shape (layer 0, rank 0) | Meaning |
|---|---|---|---|
| `w13_trellis_{k2,p25,k3,k4}` | I16 | `[2, E, 320, 72, W]`, `W` = 32 / 40 / 48 / 64 | Gate (index 0) and up (1) tiles: `[K16 = H/16, N16 = I_r/16, words]` |
| `w2_trellis_{k2,p25,k3,k4}` | I16 | `[E, 72, 320, W]` | Down tiles: `[K16 = I_r/16, N16 = H/16, words]` |
| `expert_rate_u8` | U8 | `[384]` | Rate code per expert: 0 k2, 1 p25, 2 k3, 3 k4 |
| `expert_slot_u16` | U16 | `[384]` | Index of the expert inside its rate bank |
| `w13_scale_csf_{base,bitplane,exceptions,exc_index}` | U8 / U8 / U8 / U32 | `[884736]`, `[884736, 20]`, `[1462745]`, `[1462745]` | UE8M0 K32 scales `[384, 2·I_r, H/32]`, lossless CSF |
| `w2_scale_csf_*` | same | `[1966080]`, `[1966080, 5]`, … | UE8M0 K32 scales `[384, H, I_r/32]` |
| `intermediate_scales_fp16` | F16 | `[384, 3456]` | Per expert: `gate_svh ‖ up_svh ‖ down_suh` (3 × 1,152) |
| `gate_up_suh_fp16`, `down_svh_fp16` | F16 | `[5120]` | Hidden-side vectors, one per layer, replicated on both ranks |
| `coupled_sign_draw_u8` | U8 | `[384]` | Sign draw for the intermediate boundary; **0** everywhere in this model (all signs +1) |

Metadata (every sidecar): `schema=trellismx-p8-coupled-per-expert-rank.v2`, `law=procedural-npk`, `alphabet=hybrid`,
`compander_scale=2.0`, `pregain_e2m1=1.4`, `pair_mix_multiplier=1664525`, `pair_mix_increment=1013904223`,
`scale=ue8m0-k32`, `csf_encoding=ue8m0-row-base-offset1-u32-exceptions.v1`, `rate_set=k2,p25,k3,k4`,
`rate_assignment_sha256=2977d0f5…`, `tp_size=2`, `rank`, `layer`, and a `sha256_<tensor>` per tensor
([headers](../../benchmarks/results/agents/trellismx-phase1-20261221/hdr_l0r0.json)).

### 2.2 Per-expert bit widths

`assignment_1214_2600bpw_v7.json` (schema `trellismx.rate-assignment.v2`) lists one rate per expert per layer; the
sidecars' `expert_rate_u8` agree (layer 0: 343 / 32 / 8 / 1).

| Rate | Bits per weight | Experts (of 15,360) | Words per 16×16 tile | Stream bytes per expert-rank | Full expert with plain scales |
|---|---:|---:|---:|---:|---:|
| k2 | 2 | 6,533 | 32 | 4,423,680 | 9.51 MiB |
| p25 | 2.5 | 3,438 | 40 | 5,529,600 | 11.61 MiB |
| k3 | 3 | 3,281 | 48 | 6,635,520 | 13.72 MiB |
| k4 | 4 | 2,108 | 64 | 8,847,360 | 17.94 MiB |
| EXL3 (today) | 3 | 15,360 | 48 | 6,635,520 + svh/suh | 12.70 MiB (`SLOT_BYTES`) |

- Payload 2.600 bpw; 2.654 bpw with CSF scales; 2.85 bpw with scales expanded to plain UE8M0.
- Rates are layer-dependent: layer 0 is 89 % k2; layers 15 and 19 hold 158 and 172 k4 experts. Streams per rank:
  1.62–2.52 GiB per layer, 82.3 GiB in total.
- Totals for all experts: 180.5 GiB with plain scales (average 12.04 MiB per expert, −5.2 % against EXL3's
  190.5 GiB); ~168 GiB with CSF.

### 2.3 Stream and tile layout: the same as EXL3

| Property | TrellisMX (b12x) | EXL3 as White Whale reads it |
|---|---|---|
| Tile | 16×16 weights, 256 codes, tail-biting ring of `8·bits` u32 words | 16×16, 256 codes, ring of 24 u32 words at 3 bits |
| Decode window | 16 bits ending at code `i` (`_cyclic_states`, `testing/reference/trellis_moe.py:101`) | Same (`native/moe.cu:157`: "Lane l owns stream bits [24*l,24*l+24), preceded by 13 history bits") |
| Bit order | MSB-first per 16-bit word, int16 pairs swapped, i.e. a little-endian u32 view read MSB-first (`trellismx_moe.py` `_unpack_native_tiles`) | The same u32 view (`moe.cu:161–166`) |
| Lane map | `n = lane/4 (+8 for j ≥ 4)`, `k = 2(lane%4) + {0,1,8,9}` (`_tile_position_map`) | The `mma.m16n8k16` B fragment `moe.cu` builds (`b[0..3]`, rows `lane/4`, `+8`) — identical |
| Tile order | `[K16, N16, words]` per projection | `[K/16, N/16, 16·K]` per projection |
| TP slice | Rank `r` owns intermediate channels `[1152r, 1152(r+1))`; resharding cuts N16 / K16 tiles (`trellismx.py` `reshard_tp2_layer`: `tile_start = col_start // 16`) | Full experts, TP2 rank shards cut the same way (`src/moe/tp2.rs` `expert_ranges`) |

Lane geometry, b12x `trellis_ring.py` / test mirror: `b1 = (8·lane + 257)·bits; b0 = b1 − 16`, which is EXL3's
window ending at code `8·lane` modulo the ring.

### 2.4 Value law

Per 16-bit state `s` (`moe/_shared/kernels/npk_state_law.py`, docstring):

```text
w = (s * 0xCBAC1FED) mod 2^32
x = (w & 0x8FFF8FFF) ^ 0x3B603B60        # PTX lop3, immLut 0x6a
h = fp16(x & 0xffff) + fp16(x >> 16)     # add.rn.f16x2
```

- This is EXL3's MCG codebook exactly: White Whale's `decode<true>` (`native/moe.cu:47–57`, used today for the drafter)
  computes the same `h`.
- TrellisMX then quantizes `h` to a small alphabet:

| Alphabet | Rates | Step | Values |
|---|---|---|---|
| E2M1 | k2, p25, k3 | `v = h · nextafter(1.4f, 0)` in FP32, `cvt.rn.satfinite.e2m1x2.f32` | ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} |
| E4M3 | k4 | `v = h + h`, `cvt.rn.satfinite.e4m3x2.f16x2` | E4M3FN, \|v\| ≤ 8 |

- Hybrid selection in the kernels: `str(self.trellis_alphabet) == "hybrid" and int(rate_code_const) != 3` → E2M1
  (`p8/kernels/fc2_k5_funnel.py:1179–1184`; the same in `packed_decode_npk_4rate_to_e4m3x8`).
- The model card says "k3 (3-bit E4M3)". The kernels and the CPU check ([§2.5](#25-cpu-check-against-the-official-weights))
  say E2M1. The kernels win.
- **p25 (2.5 bits):** a pair rate, not EXL3's half-bit law. A tile is a 640-bit ring of 128 five-bit symbols
  (20 u32). State `s_p` is the 16-bit window ending at symbol `p`; weight `2p` decodes `s_p`, weight `2p+1` decodes
  `(s_p · 1664525 + 1013904223) & 0xffff` (`packed_decode_npk_pair_to_e4m3x8`). Lane `l` owns pairs `4l … 4l+3`
  (`trellis128_pair_lane_geom`: `b1 = (4·lane + 129)·5`).

### 2.5 CPU check against the official weights

[`verify_expert.py`](../../benchmarks/results/agents/trellismx-phase1-20261221/verify_expert.py) decodes four layer-0,
rank-0 experts from the sidecar, applies the scales and the inverse boundary of [§2.6](#26-scales-and-the-coupled-boundary),
and compares the resulting gate / up / down matrices with the official MXFP4 experts (fetched by HTTP range from
`model-00003-of-00048`). Median row cosine
([output](../../benchmarks/results/agents/trellismx-phase1-20261221/verify_expert.out)):

| Expert (rate) | E2M1 gate / up / down | E4M3 gate / up / down | Norm ratio E2M1 / E4M3 |
|---|---:|---:|---:|
| 0 (k2) | **0.941 / 0.941 / 0.945** | 0.933 / 0.933 / 0.938 | 0.999 / 1.437 |
| 2 (p25) | **0.970 / 0.970 / 0.973** | 0.962 / 0.963 / 0.966 | 1.008 / 1.453 |
| 35 (k3) | **0.984 / 0.984 / 0.985** | 0.977 / 0.977 / 0.978 | 1.006 / 1.449 |
| 100 (k4) | 0.987 / 0.987 / 0.988 | **0.996 / 0.996 / 0.996** | 0.703 / 1.004 |

- The right alphabet gives a norm ratio of ~1.00 and the higher cosine: E2M1 for k2 / p25 / k3, E4M3 for k4.
- The w13 scale plane is stored **up rows first, then gate rows** (the "gate first" reading gives 0.865 at k2); the
  b12x reference notes the same for GLM ("TrellisMX stores `w13`'s plane in `up-gate` order").
- The cosines are a sanity check of the whole chain (stream, lane map, law, alphabet, pair mix, CSF, scale order,
  boundary, signs), not a bit test. Rank 1 and layers other than 0 were not decoded.

### 2.6 Scales and the coupled boundary

- **Weight value:** `W[n, k] = alphabet_value · 2^(scale[n, k/32] − 127)`; `scale` is UE8M0 per output row and 32
  inputs (`decode_trellis_matrix`, `trellismx_moe.py`). No zero points. An E2M1 or E4M3 value times a power of two is
  exact in BF16.
- **CSF (lossless):** per row a base byte, a 1-bit plane (`base` or `base + 1`), and sorted u32 exception indices
  with their bytes (`rates.py` `decode_row_base_csf_plane`). Expanding to plain UE8M0 costs 0.25 bpw (+7.9 GiB per
  rank).
- **Boundary** (`p8/p8_coupled_scales.py` `coupled_reference`; `testing/reference/trellismx_moe.py`), per token and
  layer; `Hn` = normalized Sylvester Hadamard over blocks of `n`:

| Stage | Operation | Shared by |
|---|---|---|
| Input | `x` BF16 → FP16 → `H512` → `· gate_up_suh` → `H128` (Hyperflare then quantizes to E4M3 with UE8M0 per 32) | All experts of the layer: once per token |
| FC1 | `gate = Wg · x'`, `up = Wu · x'` (FP16 storage in Hyperflare) | Per expert |
| Intermediate | interleave gate / up in 32-channel atoms → `H128` → `· (gate_svh ‖ up_svh)` interleaved → `H128` → `· pre_signs` → even positions gate, odd up → `min(g,10)·σ(g)·clamp(u,±10)` → `· post_signs` → `H128` → `· down_suh` → `H128` | Per expert |
| FC2 | `d = Wd · a` | Per expert |
| Output | `H128` → `· down_svh` → route-weighted sum → `H512` | Linear: once per token after the top-k sum |

- EXL3 instead has a per-expert, per-projection `suh` / `svh` pair with `H128` on both sides of every matrix
  (`native/moe.cu` `rotate_input` / `rotate_output`). TrellisMX moves the hidden-side transform out of the experts
  (computed once per token) and adds a gate / up coupling inside them.

### 2.7 Hyperflare's activation numerics

- Hyperflare's MoE is W(E2M1/E4M3)A8: FC1 and FC2 inputs are quantized to E4M3 with UE8M0 per 32
  (`quantize_e4m3_ue8m0_k32`) and multiplied with block-scaled FP8 MMA (`mxfp8_mma_m16n8k32_f32_e2m1`).
- FC1 / FC2 outputs are stored as FP16 before the next boundary; the final output is BF16.
- White Whale can use the same weights with BF16 activations (more precise) or match Hyperflare's MXFP8 activations
  (faster prompt path, [§4.2](#42-minimum-viable-path-and-competitive-path)). Both are "identical weights".

### 2.8 Reuse verdict

| Part | EXL3 (White Whale today) | TrellisMX | Reuse |
|---|---|---|---|
| Stream, window, lane map, tile order | 3 bits | 2 / 3 / 4 bits, same law | **Parameterise** `project_tile_at`'s `24`-word geometry by bits |
| State → value | MUL1 (backbone), MCG (drafter) | MCG + E2M1 / E4M3 quantizer | **Extend** `decode<true>` with a 3–6 instruction tail (`cvt` on sm_120) |
| 2.5-bit pair rate | none | 5-bit symbols, LCG pair mix | **New** lane geometry and decode |
| Block scales | none | UE8M0 per row × 32 inputs | **New**: scale fetch per K32 and BF16 MMA instead of FP16 (FP16 can underflow) |
| Rotations | per-projection suh / svh, H128 | per-layer H512 / H128 outside, coupled H128 inside | **New** boundary kernels (EXL3's epilogues do not fit) |
| Mixed rates in one launch | fixed K | four rates per layer | **New** job grouping by rate (one launch per rate, or a warp-uniform rate code as b12x does) |
| Prompt (S8B) kernels | Diffbot recipe `dof_gemm.cu`, int8 MMA, K = 3, MUL1 (`native/recipe_prefill.cu:24,92`) | E2M1 / E4M3 with K32 scales | **New** kernel family; the recipe kernel is EXL3-only |
| CPU experts | recipe `cpuexp` (AVX-512, MUL1) | none | Not ported (off in production) |

## 3. Non-expert tensors

| Group | TrellisMX carrier source | Format | White Whale today (EXL3 pack) | Mapping |
|---|---|---|---|---|
| Attention `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`; shared experts `w1/w2/w3` | `model-1214-nonexpert` (QAD) | F8_E4M3 + F8_E8M0 **[1, 32]** blocks (`wq_a.scale [1280, 160]`) | FP8 + E8M0 [32, 32] (`[40, 160]`); modes 2 / 4 (`src/runtime.rs` `linear_dev`, check at l.4119) | New scale shape: mode 2 (expand to BF16 at load) works after an `unpack` index fix; mode 4 via the existing `PerRowScale` template (`native/mxfp8.cuh:55,68`) |
| Indexer `wq_b` | nonexpert | FP8 + E8M0 [32, 32] (`[128, 40]` for `[4096, 1280]`) | Same | Unchanged |
| Compressor, indexer `wk` / `weights_proj` / `k_norm`, norms, router `ffn.gate.weight` | nonexpert (QAD) | BF16 | BF16 | Unchanged (new values) |
| `hc_*` (mHC), `attn_sink`, gate `bias` / `bias_vl` | nonexpert (QAD) | F32 | F32 | Unchanged |
| `embed.weight`, `head.weight` | base shards 2, 43 | BF16 | BF16, byte-identical files | Unchanged |
| `norm.weight` (final) | QAD delta | BF16 | BF16 | Delta overlay |
| Engram `k_weight`, `q_weight` (layers 1, 14) | QAD delta | BF16 `[4, 5120]` | BF16 | Delta overlay |
| Engram `wkv` | QAD delta | FP8 + E8M0 **[1, 32]** (`[25600, 192]`) | FP8 [32, 32] (`[800, 192]`) | New scale shape, as attention |
| Engram tables `embed.weight` / `.scale` | base shards 47 / 48 (or the gb202 core) | F8_E4M3 `[384006168, 256]` + F8_E8M0 `[…, 8]`; 98.3 GB + 3.1 GB per table; unchanged by QAD | int4 `U8 [rows, 128]` + F16 `[rows, 8]`, 103 GiB (`src/engram.rs:30` `ROW_BYTES = 144`) | New row format: 256 + 8 bytes in two planes; `native/engram.cu` unpack, `engram_early.rs` gather, page hints |
| Vision blocks | nonexpert | BF16 | BF16 | Unchanged |
| Vision patch embed, norm, aligner, image tokens | base shards 1, 2 | BF16 | BF16, byte-identical files | Unchanged |
| MTP / DSpark drafter (3 layers, 128 experts top-3, Markov and confidence heads) | base shards 44–46 | Experts MXFP4 (`I8 [2304, 2560]` + E8M0 per 32); dense FP8 [32, 32]; heads BF16 | Experts re-quantized to EXL3 MCG 3-bit by Diffbot; `drafter-code-k7` overlay in production | See [§4.1](#41-changes) (drafter row) |

- "MTP 7" on the card is Hyperflare's `--mtp-draft-tokens 7`; White Whale's production drafter also proposes up to 7.
- The QAD changed 1,144 non-expert tensors and the 9 delta tensors; the Engram tables, embed, head, vision and the
  drafter are the base model's.

## 4. What must change in White Whale

### 4.1 Changes

Estimates in agent-days; risk L / M / H.

| Area | Change | Days | Risk |
|---|---|---:|---|
| Pack identity and format | `src/pack.rs`: `PackFormat {Exl3, TrellisMx}`, detection, a TrellisMX identity (base revision, `rate_assignment_sha256`, sidecar schema) and fingerprint (config, index, the 80 sidecar headers with their per-tensor SHA-256, delta and nonexpert headers); `/metrics` `model_pack.format` | 1.5 | L |
| Loader | `src/weights.rs`: per-layer-rank sidecars, rate / slot tables, CSF expansion, delta overlay by name, `F8_E8M0` [1, 32] scales; optional per-tensor SHA-256 verify (tool, not boot) | 2.5 | L |
| Expert storage | Full slot = rank 0 ‖ rank 1 halves (gate / up tiles cannot be concatenated along N) + plain scales + intermediate scales; slot sizes per rate. MVP: exact-size arena for the hot-pinned set (static at boot) and max-size (k4) dynamic slots; later per-rate size classes. `SLOT_BYTES` users: `src/moe.rs:55,1450,1903`, `adaptive_cap.rs:155`, `load_cold_plan`, `draft_pinned.rs`, `dispatch.rs:497`, `tp2.rs` | 4 | M |
| Cold plan, host pinned, balance | Format-tagged plans; a size-aware hot set (heat per byte; k2 experts are half a k4's size); stats run on TrellisMX routing (QAD changed the routers) | 1.5 + stats | L |
| Decode expert kernels | `native/tmx_moe.cu`: `project_tile_at` parameterised by rate (k2 / k3 / k4 geometry, p25 pair path), MCG + alphabet tail, K32 scale, BF16 MMA, one launch per rate group; fused gate / up and down variants | 4 | M |
| Boundary kernels | Input (`H512 · suh · H128`, once per token per layer), intermediate (coupled, per expert, replaces the SwiGLU epilogue), output (`H128 · svh`, `H512` after the peer collect) | 3 | M |
| Prompt kernels | MVP: the decode kernel on 16-row jobs (correct, slow). Competitive: a grouped kernel decoding tiles into shared memory once per expert and block-scaled FP8 MMA (`mma … kind::mxf8f6f4.block_scale`, MXFP8 activations as Hyperflare) on the full-slot and TP2 rank-shard paths | 1 + 10 | H |
| Dense [1, 32] | Mode 2 index fix (MVP), then mode 4 with `PerRowScale` in single, grouped (`native/dense_grouped.cu`) and peer paths (`runtime.rs:4837,4928`) | 0.5 + 1.5 | L |
| Engram | MXFP8 rows (two planes) in the CPU gather, `native/engram.cu`, `engram_early.rs`; optional gb202 head map | 2.5 | M |
| Drafter | MVP: load EXL3-format `mtp.*` from a second directory (`WW_DRAFTER_DIR`, the EXL3 pack's or its `drafter-code-k7`); the drafter only affects speed, greedy outputs stay the target's. Then the published MXFP4 drafter experts (E2M1 nibble × UE8M0, BF16 MMA; simpler than trellis) | 1 + 2.5 | L |
| TP2 layout | None: TP2 rank `r` = sidecar rank `r`; White Whale's rank shards cut the same tiles | 0 | L |
| CPU experts | Refuse `WW_CPU_EXPERTS=1` with TrellisMX (off in production) | 0.2 | L |
| Prefix tier | Format tag and TrellisMX fingerprint in `namespace_with` (`src/prefix.rs:345–403`), `PROMPT_PATH_EPOCH` row, partition test | 0.5 | L |
| Harness | Per-format identity references (`turn_ttft.py:74` `GREEDY_REF`, `verify_rows.sh:28`, `warm_bracket.py`, `lib.sh`) chosen from `/metrics` `model_pack.format`; record the TrellisMX references once | 1 | L |
| Tests | Bit-exact decode (CPU tool vs CUDA), layer reference, pack detection, plan format checks, a TrellisMX GPU test target in `tools/test_gpu.sh` | 3 | L |
| Docs and config | [§4.3](#43-dual-format-design), last table | 2 | L |

### 4.2 Minimum viable path and competitive path

- **Correct end-to-end serve (phases 2–3):** source loader, CSF expanded, dense mode 2, BF16-activation decode kernels
  and boundaries, prompt chunks through the decode kernel, Engram MXFP8, EXL3 drafter from a second directory,
  max-size dynamic slots. Expected: correct and slower than the EXL3 pack on prompts (BF16 MMA, re-decode per 16 rows).
- **Competitive (phases 4–5):** grouped FP8 block-scaled prompt kernels; dense mode 4; per-rate slot classes and a
  size-aware hot set; the published MXFP4 drafter; optionally CSF decode inside the kernels (−7.9 GiB per rank host
  and VRAM against plain scales, ~6 % more resident experts).
- Upside to expect: the full expert set is 5.2 % smaller with plain scales (~12 % with CSF), so ~5–12 % more experts
  stay resident in the same 65 GiB per GPU; decode reads ~3–9 % fewer weight bytes
  ([arithmetic](../../benchmarks/reports/hyperflare-comparison-20261221.md#what-the-bit-width-explains)). Estimates,
  not measurements.

### 4.3 Dual-format design

Requirement (user, 2026-12-21): one engine and image serve the Diffbot EXL3 pack (default, unchanged behaviour,
bit-identical outputs) and TrellisMX, chosen at boot.

**Selection.**

- `WW_PACK_FORMAT=auto|exl3|trellismx`, default `auto`, boot-only (weights load once).
- `auto` detects at `WW_MODEL_DIR`:
  - EXL3: `config.json` `quantization_config.quant_method == "exl3"` (today's `pack::identify` check);
  - TrellisMX: `trellismx_tp2/` with 80 sidecars of schema `trellismx-p8-coupled-per-expert-rank.v2`, and an index
    naming `model-1214-nonexpert.safetensors`.
- Neither, both, or an explicit value that disagrees with the detection: refuse to boot. `auto` keeps every existing
  deployment working with no new variable; the explicit value lets a harness assert what it tests.

**Abstraction.**

- `src/pack.rs` returns `PackIdentity {format, name, base, fingerprint}`; everything format-specific reads it.
- `Weights` (tensor lookup by name) stays format-neutral. Routed experts go behind an `ExpertFormat` enum with two
  implementations:
  - `Exl3`: today's code, moved as is;
  - `TrellisMx`: new code.
- Dispatch sits at a few boundaries only: slot size and layout, upload, the expert launch, the prompt expert path,
  plan loading, CPU experts. An `enum` match, not a trait object, so the EXL3 arm inlines as today.
- Kernels per format live in separate files: `native/moe.cu`, `recipe_prefill.cu` and `cpuexp.cu` stay EXL3-only and
  unedited; `native/tmx_*.cu` are new.

**How the EXL3 path stays untouched.**

- No edits to the EXL3 kernels or their launch code; `SLOT_BYTES` and `RANK_SLOT_BYTES` keep their values and become
  the `Exl3` arm of a per-format size function.
- Identity: the existing references (`61da3309f2d4` planning, `warm_bracket.py`'s fixtures) and the EXL3 GPU tests
  stay as they are and gate every merge of this work.
- Speed: every phase merge gets an EXL3 guard bracket on a held engine (cold 60k / 196k and C1 / C6 decode, two
  samples, inside ±2 %).
- Risk: the expert-cache refactor (variable slot sizes) is the one shared hot path; the guard bracket covers it.

**Per-format plans.** Plans gain `"format"` and `"pack_fingerprint"` fields; the engine refuses a plan of the other
format. EXL3 plans keep their paths (`plans/cold-planning-1214.json`); TrellisMX plans go under `plans/trellismx/`. With
`WW_COLD_PLAN` unset the profile's default is resolved per detected format.

**Prefix tier.** `namespace_with` mixes the format tag and the TrellisMX fingerprint, so a snapshot stored under one
pack never restores into the other (the EXL3 namespace stays byte-identical, so today's stored tiers stay valid). Test:
`the_pack_format_partitions_the_tier`, beside the existing `the_pack_fingerprint_partitions_the_tier`.

**Harness.** One identity reference per format and fixture; the drivers read `/metrics` `model_pack.format` and pick
the matching reference; a missing reference fails the gate instead of skipping it.

**Docs, config and deployment impact.**

| Place | Change |
|---|---|
| `tools/configuration.toml` → `CONFIGURATION.md` | `WW_PACK_FORMAT` (new); `WW_MODEL_DIR` text (two formats); `WW_DRAFTER_DIR` (new); `WW_COLD_PLAN`, `WW_PLANS_DIR` per format; `WW_RECIPE_DIR`, `WW_CPUEXP_DIR` marked EXL3-only |
| README requirements | Model row: EXL3 309 GiB or TrellisMX ~386 GB (source + base shards); disk row |
| `docs/setup.md` | Download and carrier steps per format |
| `docs/pack-migration.md`, `docs/engine.md` | Per-format sections; engine.md's "3-bit EXL3 trellises" lead becomes per format |
| `compose.yml`, `deploy/compose.published.yml` | Mount `WW_MODEL_DIR` at a format-neutral container path (today `/mnt/models/dsv41-flash-1214-exl3`); the published image runs either directory with the same image |
| Workstation template | A second rotation entry with `WW_MODEL_DIR` pointing at the TrellisMX directory, named only in [workstation.md](../workstation.md) |
| `THIRD_PARTY_NOTICES.md` | TrellisMX model (MIT); b12x reference port (Apache-2.0) |
| BENCHMARKS.md | A like-for-like section (TrellisMX on both engines) after phase 6 |

**Extra cost of dual support** over a TrellisMX-only port: ~6 agent-days (format abstraction keeping the EXL3 code
generation unchanged, per-format plans, references and tests, docs) and ~4 GPU hours (EXL3 guard brackets at four
phase merges).

## 5. Correctness verification

| Level | Reference | Test | Tolerance |
|---|---|---|---|
| 0, format (done, CPU) | Official 1214 MXFP4 experts | [`verify_expert.py`](../../benchmarks/results/agents/trellismx-phase1-20261221/verify_expert.py) on 4 experts | Sanity only (§2.5) |
| 1, decode bits (CPU and GPU) | A numpy port of b12x's `npk_decode_states_reference`, `_cyclic_states`, `_tile_position_map`, CSF decode | `tools/check_trellismx.py`: all 65,536 states per alphabet; real tiles of each rate from `layer-000-rank-{0,1}` as fixtures; the CUDA decoder's BF16 values against it | Bit-exact |
| 2, weights | The sidecar's `sha256_<tensor>` metadata | Loader verify tool over all 80 sidecars | Exact |
| 3, one MoE layer | `trellismx_moe.py` algorithm ported to numpy, FP32, `quantize=False` | GPU test: random and captured hidden states through one layer, both ranks | Relative L2 ≤ 1e-3 (BF16 activations); with MXFP8 activations against `quantize=True`, ≤ 2e-3 (E4M3 tie flips) |
| 4, model vs Hyperflare | Hyperflare's own server, teacher-forced prompt logprobs (top 20, FP32 raw logits; `docs/api.md` "Prompt log probabilities") | Same prompts on both engines; White Whale needs a test-only top-20 dump (it ignores `logprobs`) | KLD and top-1 agreement at or below the cross-engine floor the card reports for two unmodified engines (~0.06–0.08), and below White Whale EXL3 against Hyperflare |
| 5, model quality | GSM8K-200, HumanEval-164, needles, llm-inference-bench | As in the Hyperflare session | Within the item noise of Hyperflare's numbers |

- **Hyperflare greedy is unavailable:** its core fixes sampling at T = 1
  ([BENCHMARKS.md](../../BENCHMARKS.md#white-whale-vs-hyperflare)). Whether this core exports prompt logprobs is
  unknown until a GPU check (unknown 1 below). Without it, levels 3 and 5 are the references.
- Bit equality with Hyperflare is not a goal: FP16 storage of FC1 / FC2 outputs, its activation quantizer and reduction
  orders differ by design.

## 6. Verdict and plan

### 6.1 Why

The Hyperflare comparison ([report](../../benchmarks/reports/hyperflare-comparison-20261221.md)) mixes 2.65- and 3-bit
weights. Serving TrellisMX on White Whale separates engine speed from bit width.

### 6.2 Verdict: GO

- The format is fully specified by Apache-2.0 sources and the sidecar metadata, and the CPU decode reproduces the
  official weights at every rate.
- The stream and state law are EXL3's, so the decode kernels extend existing code.
- The hard part (competitive prompt kernels with block-scaled FP8 MMA) is optional for a correct serve.

### 6.3 Phases

| Phase | Content | Agent-days | GPU time | Exit gate |
|---|---|---:|---:|---|
| 2 | Downloads, carrier, format detection, identity, loader, CSF, delta, dense mode 2 fix, Engram MXFP8 (CPU side), `check_trellismx.py` and fixtures, dual-format scaffolding with EXL3 unchanged | 9 | 0 h (CPU) | Level 1–2 tests pass; EXL3 `cargo test` and docs checks unchanged |
| 3 | Decode kernels, boundaries, slot storage (arena + max slots), Engram GPU path, EXL3 drafter from `WW_DRAFTER_DIR`, prompt via decode kernel, GPU tests | 13 | ~8 h | Level 3 passes; coherent greedy output; GSM8K-200 sanity; EXL3 identity and guard bracket unchanged |
| 4 | Grouped prompt kernels (block-scaled FP8 or BF16), TP2 rank-shard path, dense mode 4 | 14 | ~12 h | Level 3 on the prompt path; cold 60k / 196k / 505k at or near the EXL3 pack |
| 5 | Published MXFP4 drafter, per-rate slot classes, size-aware hot / cold plans from a stats run, optional inline CSF, tuning | 9 | ~10 h | Decode at or above the EXL3 pack; drafter acceptance recorded |
| 6 | Identity references, level 4–5 checks, full comparison (TrellisMX on White Whale and Hyperflare, EXL3 control; two runs each), records | 5 | ~12 h | Report, BENCHMARKS.md like-for-like section |
| Total | | **50** + 2 slack = ~52 | **~42 h** | |

- Correct end-to-end serve after phase 3: ~22 agent-days, ~8 GPU hours.
- Dual support is included (+6 days, +4 GPU hours against a TrellisMX-only port).

### 6.4 Unknowns

1. Whether the gb202 core exports prompt logprobs over Hyperflare's API (decides the level-4 reference; 30 min GPU).
2. Whether White Whale's `sm_120f` build accepts `mma … kind::mxf8f6f4.block_scale` (else `sm_120a` objects for the
   prompt kernels); a compile test in phase 4.
3. VRAM balance: dense [1, 32] scales (mode 2 expands ~7 GiB of FP8 to BF16), max-size dynamic slots, residency with
   variable sizes.
4. Drafter acceptance on the QAD target, with the EXL3 drafter and with the published MXFP4 one.
5. Engram MXFP8 on NVMe: 264 bytes per row against 144; the 4 KiB page read count is the same, the page-cache
   footprint is larger (unmeasured).
6. Rank 1 and layers 1–39 were not decoded on the CPU; phase 2's verify tool covers them.
7. The model card's k3 = E4M3 claim contradicts the kernels; settled by §2.5 unless a later sidecar revision changes
   `alphabet`.
