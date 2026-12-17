<!-- status: promoted
date: 2026-12-16
conclusion: Design for image input (vision) in White Whale: the pack's 32-layer ViT and aligner run on the layer-0 device from host-pinned weights, image spans carry id 129264 and select the VL routing bias and the Engram mask, the prefix key mixes an image digest; inputs and limits match what the vLLM stack accepts (image only, data and http(s) URLs, 999 images per prompt, Pillow's RGBA-on-white). Built by Opus subagents in four phases; the designer reviews each. Validated 2026-12-17 on white-whale:4aa2c23 and promoted for v1.3.0: encoder at the BF16 noise floor, model-path GPU tests pass, the same answers as the vLLM stack on the shared live checks, decode flat at ~4k (benchmarks/reports/vision-20261217.md).
link: ../../benchmarks/reports/vision-20261217.md
-->
# Design note: image input (vision) for DeepSeek V4.1 Flash (2026-12-16)

What the engine must do to accept images on its three API wires and run them through the model's own vision
encoder, and how the work is split into reviewable implementation phases. Read this before touching anything under
`src/vision/`, the image paths of `src/chat.rs` and `src/api.rs`, or the routing, Engram and prefix-key changes below.

## 1. Today

| Fact | Where |
|---|---|
| The engine is text-only: every `image`, `image_url` and `input_image` block becomes the text `[image omitted: text-only server]` | `src/chat.rs` `substitute`, `responses_text` |
| The 1214 pack ships the vision tower unquantized: 266 `vision.*`, `aligner.*`, `image_*` tensors, all BF16, 926 MiB (safetensors headers, read 2026-12-16) | `/mnt/models/dsv41-flash-1214-exl3/model.safetensors.index.json` |
| Every MoE layer also ships `ffn.gate.bias_vl` (the routing bias for image tokens); the engine uploads only `ffn.gate.bias` | `src/moe.rs`, `src/moe/tp2.rs` |
| LiteLLM marks the White Whale routes `supports_vision: false`; the vLLM routes `true` | `~/llm/lite-llm/litellm_config.yaml` |
| The reference implementation of the whole image path is in the pack | `inference/image_processor.py`, `inference/vision.py`, `inference/model.py`, `encoding/encoding.py` |

## 2. What the reference does

The pack's reference code is the specification. Every rule below names its source.

| Step | Rule | Source |
|---|---|---|
| Content blocks | `image_url` (OpenAI) and `image` (Anthropic, `source.data` base64 or `source.url`) blocks, also nested in `tool_result` content, become one placeholder `<｜deepseek_image｜>` each, in prompt order; the literal placeholder string inside any text field is an error | `encoding.py` `_process_image_blocks`, `_validate_no_image_sp_tokens` |
| Placeholder | The placeholder is a control token, id 129264 (`image_token_id` in `config.json`); the test fixture renders it as `\n\n<｜deepseek_image｜>\n\n` between the neighbouring text blocks (the usual `\n\n` block join) | `encoding/tests/test_output_5.txt` |
| Resize plan | `patch_size` 14, `downsample_ratio` 3, `max_image_tokens` 1024, `min_pixels` 295936 (544²), `max_wh_ratio` null. Images under `min_pixels` are scaled up; sizes round up to the patch; `safe_resize` shrinks until `n_llm_h × (n_llm_w + 1) + 2 ≤ 1024` | `image_processor.py` `plan_image_grid`, `safe_resize`, `solve_resize_ratio` |
| Pixels | `convert("RGB")`, `ImageOps.pad` to the planned size with grey `(127,127,127)` (bicubic, centred), then `(x/255 − 0.5)/0.5` in BF16, cut into `n_vit_h × n_vit_w` patches of `3×14×14` | `image_processor.py` `load_image` |
| Token span | `[IMAGE_START] + ([IMAGE] × n_llm_w + [IMAGE_NEW_LINE]) × n_llm_h + [IMAGE_END]`; every position carries id 129264; the type decides the embedding | `image_processor.py` module docstring, `image_token_types` |
| ViT | Patch embed (linear 588→1024 with bias), 32 pre-norm blocks (RMSNorm eps 1e-6 in F32; QKV linear with bias; 2-D RoPE on q and k, theta 10000, rope dim 32; full bidirectional SDPA, 16 heads of 64; output linear with bias; SwiGLU MLP 1024→2×2816→1024 without bias), final RMSNorm | `vision.py` |
| Aligner | Pad the `n_vit_h × n_vit_w × 1024` map to multiples of 3, unfold 3×3 blocks (9216 features per LLM token, reading order), linear 9216→5120 + GELU + linear 5120→5120, both with bias | `vision.py` `Aligner` |
| Merge | IMAGE positions take the aligner rows in order; START, END and NEW_LINE take the learned vectors `image_start`, `image_end`, `image_newline` (BF16 [5120]) | `model.py` `merge_image_embeddings` |
| Routing | For rows inside an image span the gate adds `bias_vl` instead of `bias` to the scores before top-k; the weights still come from the raw scores | `model.py` `Gate.forward` |
| Engram | Image tokens are DEAD in the n-gram hash: a window that reaches one is padded from that lookback on; the Engram gate of an image row is 0 (the row passes through untouched) | `engram.py` `NgramHashState.forward`, `model.py` `Engram.forward` |
| Drafter | The DSpark MTP path embeds the raw ids: image positions get the embedding of id 129264, nothing else | `model.py` `forward_spec` |
| Chunking | The reference asserts that image spans lie in the first prefill chunk; the engine must not (its chunks are 12288 tokens and a span may straddle one) | `model.py` `Model.forward` |

## 2b. Parity with the vLLM stack

The target is what the comparison stack ([theogravity/deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000),
vLLM `0.31.1rc1.dev376+g5555a2d8f`, `vllm/models/deepseek_v41/nvidia/vl_model.py`, read inside the image on 2026-12-16)
accepts with its compose flags (no `--limit-mm-per-prompt`, `--allowed-local-media-path` or `--allowed-media-domains`).

| Feature | vLLM stack | White Whale (this design) |
|---|---|---|
| Modalities | Image only (`get_placeholder_str` rejects every other modality); no video, audio or precomputed embeddings (`_parse_and_validate_image_input` takes patches only) | Image only |
| Images per prompt | 999 (vLLM's default for an unset modality limit) | `WW_IMAGE_MAX_PER_REQUEST` default 999; the context window is the real bound |
| Sources | `data:` URLs; `http(s)` fetched from any domain, redirects followed, `VLLM_IMAGE_FETCH_TIMEOUT` 5 s, bytes cached per URL; `file://` refused without `--allowed-local-media-path` | `data:` URLs; `http(s)` fetched by default (`WW_IMAGE_URL_FETCH` 1, `WW_IMAGE_URL_DOMAINS` empty = any, `WW_IMAGE_FETCH_TIMEOUT_S` 5, redirects followed); `file://` only under `WW_IMAGE_LOCAL_PATH` (unset = refused) |
| Content parts | OpenAI `image_url` (object or string, `detail` ignored); Responses `input_image` (`image_url`, `detail` defaulted to `auto`; no `file_id`); Anthropic `image` blocks arrive through LiteLLM as data URLs | The same, plus native Anthropic `image` blocks (`source.type` `base64` or `url`), nested `tool_result` content |
| Decoded size | `VLLM_MAX_IMAGE_PIXELS` 178,956,970; no raw-byte cap | `WW_IMAGE_MAX_PIXELS` default 178,956,970; `WW_IMAGE_MAX_MIB` default 0 (off) |
| Transparency | Pillow `RGBA` is composited on white (`rgba_to_rgb`), then `convert("RGB")`; the pack's reference drops alpha instead | Composite on white: the stack's behaviour wins where the two differ |
| Formats | Everything Pillow opens (PNG, JPEG, GIF, WebP, BMP, TIFF, ICO, AVIF, …) | The `image` crate's decoders: PNG, JPEG, GIF (first frame), WebP, BMP, ICO, TIFF, TGA, PNM, QOI, DDS, HDR, OpenEXR, farbfeld; AVIF and the exotic Pillow plugins are not supported and return 400 |
| Prefix caching of images | Multimodal items hashed by content (`MultiModalHasher`) | Image digest in the prefix key (§3) |
| Turning vision off | `--limit-mm-per-prompt '{"image":0}'` stubs the tower | `WW_VISION=0` |

## 3. Decisions

| Decision | Choice | Why |
|---|---|---|
| Image mask | A row is an image row exactly when its id is 129264. Ordinary text can never produce that id: the `plain` tokenizer has no added vocabulary, and the literal placeholder in any text field is a 400 | One source of truth for routing, Engram and merge; no parallel type array to keep in step |
| Where the encoder runs | On the device of layer 0 of the chunk being embedded (`lane_start`), on the lane's stream, before the token-embedding gather | The merged rows are needed exactly there; TP2 layer staging moves `h` to the peer at layer 20 as today |
| Encoder weights | Pinned in host RAM at boot (926 MiB), streamed per block to a double-buffered device staging area (two blocks, about 58 MiB) | Zero resident VRAM: decode headroom is tuned to the MiB (`WW_MOE_HEADROOM_MIB` 1536) and the expert cache is symmetric across ranks, so a resident copy on one rank would cost both ranks a GiB of slots. Estimate: 926 MiB over pinned PCIe 5 ≈ 20–40 ms per image, overlapped with the block before it |
| Attention scratch | Online-softmax (flash-style) kernel, head dim 64, bidirectional, BF16 in, F32 accumulate; no n² score matrix for n > 2048 | Up to 9216 patches per image: a materialised score matrix is 340 MiB per head |
| GEMMs | cuBLAS through the runtime's dense context (`ds_gemm` family), BF16 weights, F32 accumulate | Already linked; the ViT is dense |
| Straddling chunks | The encoder runs when the first chunk that computes a row of the span starts; the aligner output (≤ 10 MiB per image) stays on the host in the session until the span's last row is computed; a span whose rows are all restored from the prefix tier is never encoded | Lazy and chunk-agnostic; restores stay free |
| Merge kernel | One scatter per chunk: IMAGE rows from the aligner output, START/END/NEW_LINE rows from the three learned vectors, written to all four hyper-connection copies in the chunk's `h` layout (F32 or `WW_H_BF16`) | Mirrors `ds_hc_broadcast` |
| Routing bias | Prompt-chunk gate paths (GPU router, host router, TP2 shards) take a per-row image mask and pick `bias_vl` for masked rows; decode paths are unchanged (a sampled 129264 is treated as text) | The reference's `torch.where`; decode never sees an image row in practice |
| Engram | `gather_at`: an id 129264 at any lookback pads that lookback and every later one (sticky, like a position before 0 today); `EngramRows::apply`: rows whose own id is 129264 get gate 0 | Matches `NgramHashState` DEAD and the gate mask |
| Prefix key | `keys_at` mixes `b"image v1"`, `VISION_EPOCH` (u32, 1), the SHA-256 of the raw image bytes and the grid `(n_llm_h, n_llm_w)` into the running hash when the cursor reaches a span start | Two different images with the same grid have the same ids; the digest separates them. `PROMPT_PATH_EPOCH` stays 2: text-only keys do not change |
| Drafter and lookup | Unchanged: the drafter embeds id 129264 at image rows (the reference does the same); prompt lookup may propose it and verification rejects or accepts it like any id | Fidelity to the reference, no new path |
| Token count | `/v1/messages/count_tokens` and the context-overflow check count the expanded span (grid from the image header only; no full decode) | Clients budget by the same number the prompt uses |
| Remote URLs | `http(s)` image URLs are fetched by default, as the vLLM stack does (5 s timeout, redirects followed, pixel cap applied); `WW_IMAGE_URL_DOMAINS` restricts hosts, `WW_IMAGE_URL_FETCH=0` refuses them; `file://` only under `WW_IMAGE_LOCAL_PATH`; `WW_IMAGE_URL_INSECURE_TLS=1` accepts invalid or mismatched certificates (off by default, logged at boot) | Parity with the stack (§2b); the two switches are the equivalents of vLLM's `--allowed-media-domains` and `--allowed-local-media-path`; the TLS switch is for self-signed internal hosts (user request 2026-12-16) |
| Limits | `WW_IMAGE_MAX_PER_REQUEST` 999, `WW_IMAGE_MAX_PIXELS` 178,956,970, `WW_IMAGE_MAX_MIB` 0 (off) | vLLM's defaults (§2b); operators can tighten |
| Token budget per image | `WW_IMAGE_MAX_TOKENS` default 1024 (the pack's `vision_max_n_token`; range 16–4096) and `WW_IMAGE_MIN_PIXELS` default 295,936 (544²) replace the constants in the grid plan (user request 2026-12-16). Caveats documented with the settings: the model was trained at 1024 tokens, so quality above it must be measured; ViT attention is quadratic in patches (1024 tokens ≈ 8.6k patches, 4096 ≈ 35k). The grid is already in the prefix key, so a change invalidates image spans only | More effective resolution for dense screenshots when measured to help; vLLM has no equivalent switch |
| Formats and alpha | The `image` crate's decoders (list in §2b); bytes are sniffed, `media_type` is advisory; images with an alpha channel are composited on white before the reference pipeline | Parity with Pillow's common formats and vLLM's `rgba_to_rgb` |
| Switch | `WW_VISION` (default `1`); `0` keeps today's text placeholder and skips the weight pin | Portability: a host without the RAM or without the vision tensors can still serve text |
| Roles | Image blocks are accepted in user, tool-result and assistant history messages alike, each as one placeholder in prompt order | The reference encoder processes every message's blocks the same way (`process_image_messages`) |

## 4. Components

Each unit has one purpose and a narrow interface. New code lives in `src/vision/` and `native/vision.cu`.

| Unit | Does | Interface | Depends on |
|---|---|---|---|
| `src/vision/plan.rs` | The grid math: `plan(width, height) -> ImagePlan { best_w, best_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w }`, `ImagePlan::tokens()`, `ImagePlan::types() -> impl Iterator<Item = SlotType>` | Pure functions; constants from §2 | nothing |
| `src/vision/decode.rs` | Bytes → `Preprocessed { patches: Vec<bf16> (n_vit × 588), plan, digest }`: sniff, decode, alpha on white, RGB, pad (bicubic, grey), normalise, patchify; header-only `dimensions(bytes)` for counting | `image` crate | `plan.rs` |
| `src/vision/intake.rs` | `ImageRecord` from a content block (base64 data, data URL, `http(s)` fetch with the domain list and timeout, `file://` under the allowed path, limits); `ImageSpan { start, len, plan, digest, source: Arc<ImageSource> }`, where `ImageSource` holds the bytes and decodes lazily (`preprocessed()`, `prefetch()`) | serde_json values, `reqwest` (rustls) | `decode.rs` |
| `src/vision/encoder.rs` | `Encoder::pin(weights) -> Encoder` (host-pinned BF16 tensors, shape-checked); `encode(rt, &Preprocessed) -> Dev` (n_llm_h × n_llm_w rows × 5120, BF16); streaming of blocks; scratch within the cap | runtime dense context, upload stream | `native/vision.cu` |
| `native/vision.cu` | Kernels: patch-embed layout, RMSNorm (1024, F32 math), 2-D RoPE, bidirectional online-softmax attention, SwiGLU gate, GELU, 3×3 unfold with zero pad, `ds_vision_merge` (scatter rows + delimiters into the four `h` copies, F32 and BF16 layouts) | CUDA, cuBLAS | — |
| `src/chat.rs` | `Prompt::image()` pushes the control placeholder (`\n\n` joins as for text blocks); `render*` collect `Vec<Value>` image blocks in prompt order across the three wires, including `tool_result` content and assistant history; reject the literal placeholder in text | existing `Prompt` | — |
| `src/api.rs` `prepare` | Decode and plan the images (off the async executor, rayon), expand each 129264 into its span, apply the limits, count mode uses header dimensions only, overflow accounting | `vision::intake` | `chat.rs` |
| `src/model.rs` `Session` | Carries `images: Vec<ImageSpan>` and per-span `encoded: Option<HostRows>`; `ForwardItem` exposes the spans that intersect the chunk | — | — |
| `src/prompt_lanes_forward.rs` `lane_start`, `src/batch.rs` single-chunk path | After `residual::embed`: `vision::merge(rt, h, chunk_pos, rows, spans)` (encode if needed, scatter the sub-range); phase ledger entry `VISION` | `encoder.rs` | — |
| `src/moe.rs`, `src/moe/tp2.rs` prompt gate paths | Per-row mask → `bias_vl`; `bias_vl` uploaded through `vector_ptr` like `bias` | mask from the chunk's ids | — |
| `src/engram.rs` | Sticky DEAD padding in `gather_at`; row gate mask in `apply` | ids | — |
| `src/prefix.rs` `keys_at` | Digest mixing at span starts | spans | — |
| `src/api/metrics` | `/metrics` `vision { images, image_tokens, encode_ms, failures, url_refused }` and `requests[].images`, `requests[].image_tokens` | — | — |
| Registry and docs | `src/env_registry.rs`, `tools/configuration.toml` → `CONFIGURATION.md`; `API.md` "Images"; `CHANGELOG.md`; README feature line; `THIRD_PARTY_NOTICES.md` rows for the `image` and `reqwest` crates | — | — |

## 5. Data flow

1. `prepare` renders the prompt. Each image block becomes one control placeholder and one `ImageRecord`, in order; a
   text block containing the literal placeholder fails with 400.
2. Each image's bytes are loaded, its header gives the grid (`plan`), its SHA-256 the digest; pixels are not decoded
   yet. The expanded id stream replaces each single 129264 by `plan.tokens()` copies. The spans (start, len, plan,
   digest, lazy source) ride with the request into the session.
3. The prefix lookup hashes ids as today and mixes each span's digest at its start; restored rows need no encoding.
   Admission starts the pixel decode (`prefetch`, rayon) only for spans the restore does not cover: a cached follow-up
   turn with images in its history costs a base64 decode, a header parse and a hash per image, nothing more (amended
   2026-12-16 after review; the first draft decoded every image in `prepare`).
4. A prompt chunk starts (`lane_start`): the token gather runs; for every span intersecting the chunk, the encoder runs
   once (first intersection) and the merge scatters the chunk's sub-range of rows and delimiters into `h`.
5. Layers run as today, with two differences on image rows: the gate adds `bias_vl`, and the Engram gate is 0; text
   rows whose n-gram window reaches an image row hash with padding from that lookback.
6. Decode is unchanged. Usage counts the expanded prompt; the Anthropic wire reports restored image rows as
   `cache_read_input_tokens` like any other prefix.

## 6. Budget (estimates until measured)

| Item | Size or time | Note |
|---|---|---|
| Host RAM | +926 MiB pinned (weights) + the raw bytes of each in-flight image + ≤ 20 MiB per decoded image (patches) + ≤ 10 MiB per span awaiting its last chunk | Recorded in `/metrics` `vision` |
| Device, transient | Two staged blocks ≈ 58 MiB; activations ≤ 9216 × 1024 × 2 B ≈ 18 MiB each, a few at once; aligner weights streamed (90 + 50 MiB, one at a time); attention scratch bounded by the kernel (no n² matrix) | Cap: 512 MiB peak during an encode; verified by a GPU test that samples `cudaMemGetInfo` |
| Compute | ≈ 20 TFLOP for a 1024-token image (estimate): roughly 100–200 ms on one RTX PRO 6000 Blackwell | Measured in the GPU session and recorded in the ledger |
| Prompt tokens | 184 (a 544² image) to 1026 per image | From §2 |

## 7. Errors

Clients resend the whole conversation every turn, so a per-image failure must not fail the request: the image is
replaced by text and the failure is relayed (user requirement, 2026-12-16; vLLM rejects the request each time
instead). Request-level failures stay 400s. OpenAI and Responses bodies carry a machine-readable `code` and the
block's path in `param` (`messages[3].content[1]`, `input[2].content[0]`); the Anthropic body has no code field, so
the code and path are appended to the message. vLLM answers 422 for a failed fetch; the engine keeps 400.

| Condition | Default (`WW_IMAGE_ON_ERROR=placeholder`) | `code` |
|---|---|---|
| Undecodable bytes, unsupported or unrecognised format, empty image | Substituted, warned | `invalid_image_format` |
| Over `WW_IMAGE_MAX_PIXELS` or `WW_IMAGE_MAX_MIB` (header, content length or read cap) | Substituted, warned | `image_too_large` |
| URL refused by policy (`WW_IMAGE_URL_FETCH=0`, host outside `WW_IMAGE_URL_DOMAINS` on any redirect hop, `file://` outside `WW_IMAGE_LOCAL_PATH`), unsupported source (Responses `file_id`, non-base64 data URL, unknown scheme), fetch failure (DNS, TLS, timeout, non-2xx, oversize response) | Substituted, warned | `invalid_image_url` |
| More than `WW_IMAGE_MAX_PER_REQUEST` images | 400 | `too_many_images` |
| Literal `<｜deepseek_image｜>` in a text field (the reference's rule) | 400 | `invalid_image_placeholder` |
| Expanded spans overflow the window | 400 | `context_length_exceeded` (existing path) |
| `WW_VISION=0` | 200: images become the text placeholder as today; `/metrics` `vision.enabled` false | — |
| Encoder failure at run time (CUDA error) | 500 `api_error`, the existing chunk-failure path | — |

Substitution and relay:

| Part | Detail |
|---|---|
| Prompt text | `[image could not be processed: <code>: <reason>]` in the block's place, ordinary text, no span; the reason is deterministic for the same input and settings, so the prefix cache stays stable across turns |
| Header | `X-White-Whale-Image-Warnings: <n>` on every response of the request (known before streaming starts) |
| Body | Non-streaming: top-level `warnings: [{code, param, message}]` on all three wires (SDKs ignore unknown top-level fields) |
| Stream | One SSE comment line per warning before the first event (`: white-whale warning ...`); SSE parsers ignore comments |
| Log and metrics | One log line per failed image; `/metrics` `vision.failures`, `vision.substituted` |
| `WW_IMAGE_ON_ERROR=reject` | Every per-image failure is a 400 with its code and param (vLLM-like) |

## 8. Tests and validation

Reference goldens come from the pack's own Python, run on the CPU inside the vLLM image
(`dsv41-flash-1214-exl3-3bpw-sm120` has torch and Pillow; the host has neither). The generator is
`tools/gen_vision_goldens.py`, run with `python -I` and the pack mounted read-only, writing to `tests/fixtures/vision/`.

| Level | What | How | Runs |
|---|---|---|---|
| Grid math | `plan` for a table of (width, height) pairs: tiny, square, very wide, very tall, 4K, odd sizes | Golden table from the reference's pure functions | CPU unit tests |
| Preprocessing | Patches for the pack's `carrots.jpeg` and `corn.jpeg` plus synthetic PNGs (alpha, palette, 1×1, 10000×10), a WebP and a GIF | Goldens from vLLM's pipeline (`rgba_to_rgb` + the pack's `load_image`) as BF16; tolerance recorded on the first run (bicubic implementations differ in rounding) | CPU unit tests |
| Rendering | Image blocks on the three wires (`image_url` object and string, `input_image`, Anthropic `image` base64 and url), nested in `tool_result`, two images interleaved with text (the pack's `test_input_5.json`), rejections, URL policy with a local test server | Segments and ids equal the reference encoder's (added to `tests/fixtures/encoding/`) | CPU unit tests, `tests/test_api_conformance.py` |
| Encoder kernels | Aligner output for the reference patches of each test image | Per-row cosine ≥ 0.999 and max abs error recorded vs the reference BF16 output; scratch peak under the cap | `#[ignore]` GPU tests (`tools/test_gpu.sh vision`) |
| Routing, Engram, keys | Mask derivation, sticky padding, gate zeroing, digest mixing | Unit tests on synthetic ids; a GPU test compares one image prompt's first-layer routes to the reference's | CPU + GPU |
| End to end | The recipe's `bench/test-image.py` (the four checks the vLLM stack passes: code word and shapes, solid colour, same image again, two images), the pack's two-image prompt, a screenshot with text, a chart, an image inside a tool result, an `http(s)` image, two sessions with images at once; the same prompts on the vLLM stack | `test-image.py` 4/4 like the stack; the rest judged on content against the vLLM answers | GPU session |
| No regression | Text-only goldens byte-identical; decode matrix C1 and C6 at 4k within the noise band; prefix hit rate unchanged on the text benchmarks; `WW_VISION=0` renders today's placeholder | GPU session + CPU suite |

## 9. Phases

Each phase is one Opus subagent task on its own branch off `feature/vision`, merged after review. The
designer reviews against this note; a phase is done when its acceptance column holds and the CPU suite passes.

| Phase | Scope | Files | Acceptance | Needs |
|---|---|---|---|---|
| V1 intake | `plan.rs`, `decode.rs`, `intake.rs`; `chat.rs` placeholder and collection; `prepare` expansion, limits, count; registry entries; goldens generator for grid and patches; conformance tests | `src/vision/{plan,decode,intake}.rs`, `src/chat.rs`, `src/api.rs`, `src/env_registry.rs`, `tools/configuration.toml`, `tools/gen_vision_goldens.py`, `tests/` | Grid and patch goldens pass; the two-image fixture renders the reference's segments and ids; text-only goldens unchanged | — |
| V2 encoder | `encoder.rs` and `native/vision.cu` (pinning, streaming, kernels, merge kernel); GPU tests vs goldens | `src/vision/encoder.rs`, `native/vision.cu`, `build.rs` unit list, `src/model.rs` tests | Aligner output within tolerance on every test image; scratch peak under the cap; a synthetic merge test round-trips rows and delimiters in both `h` layouts | V1 goldens (patches) |
| V3 model path | Session spans, `lane_start` and single-chunk merge, straddling, gate `bias_vl`, Engram mask, prefix digests, metrics | `src/model.rs`, `src/batch.rs`, `src/prompt_lanes_forward.rs`, `src/moe.rs`, `src/moe/tp2.rs`, `src/engram.rs`, `src/prefix.rs`, metrics | Unit tests for mask, padding, keys; a GPU test runs the two-image prompt end to end and the routes of layer 3 for image rows match the reference | V1, V2 |
| V3.5 security review | An adversarial review of the whole image path by a separate Opus agent: malformed and hostile files (decompression bombs, truncated streams, huge headers, EXIF/ICC/metadata abuse, polyglots) against the decoder and its limits; URL fetch (SSRF: redirects, DNS rebinding, link-local and metadata hosts, `file://` traversal and symlinks, response-size and slow-loris); resource exhaustion (999 images, concurrency, pinned and device memory, timeouts); prompt-level abuse (placeholder spelling, span/id invariants, count/overflow consistency); unsafe code and FFI bounds in the encoder and merge. Findings fixed before V4; the note records them | `src/vision/`, `native/vision.cu`, `src/chat.rs`, `src/api.rs` | No High or Medium finding open; each Low either fixed or recorded with a reason | V3 |
| V4 ship | `API.md` "Images", `CONFIGURATION.md`, README feature line, `CHANGELOG.md`, notices; GPU validation session (§8 end to end, no-regression); LiteLLM `supports_vision` for the White Whale routes in `~/llm`; release | docs, `~/llm/models.yaml` | Docs checks pass; the session report is in `benchmarks/reports/`; the ledger and this note's status are updated | V3 |

Review checkpoints: after V1 (rendering equals the reference before any GPU work), after V2 (numerics), after V3
(the only phase that touches the production prompt path), and the session report before release. V1 and V2 can run
at the same time: they share only the `Preprocessed` type, fixed in V1's first commit.

## 10. Out of scope

| Item | Why not now |
|---|---|
| Resident encoder weights on a rank | Costs expert-cache slots on both ranks; revisit if streaming shows in the step-time ledger |
| Video, documents, files, image output | Not in the model's reference path |
| Encoder on a third GPU | GPU 0 is the desktop card; the portability rule keeps two inference GPUs |
| Formats beyond the `image` crate (AVIF, PSD, …) | Add a decoder when a client sends one |
| vLLM's per-URL byte cache | Clients send base64; a fetch is already bounded by the timeout |

## 11. Corrections

Appended after the [security review](vision-security-review-2026-12-16.md) (V3.5); the sections above keep their
original text.

| Date | Section | Correction |
|---|---|---|
| 2026-12-17 | §2b "Sources", "Decoded size" (review L1) | This vLLM build caps every remote media download at 256 MiB (`VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`, enforced while streaming) and retries a fetch up to 3 times with timeouts 5, 20 and 80 s; "no raw-byte cap" was wrong. The engine now matches the cap (`WW_IMAGE_MAX_MIB` default 256 MiB, for fetched bodies, base64, data URLs and local files) and makes one attempt per image within `WW_IMAGE_FETCH_TIMEOUT_S` (5 s for the whole fetch: connect, redirects, headers, body) |
| 2026-12-17 | §3 "Limits", §5 step 2 (review F1, F2) | `WW_IMAGE_MAX_MIB` default 256, not 0. A request's images load all at once (up to 32 together) on the server's runtime, outside the request slots, within `WW_IMAGE_INTAKE_TIMEOUT_S` (default 30 s; an image not done by then is `invalid_image_url`); `count_tokens` takes the same path |
| 2026-12-17 | §5 step 3 (review F3) | The pixel decodes run on their own pool (`WW_IMAGE_DECODE_THREADS`, default 4), not on rayon's global pool. The inference thread never waits on a decode: a session whose next chunk meets a span still decoding sits that step out and keeps its slot |
| 2026-12-17 | §5 step 1 (review F4) | An image stands in the normalised text as a marker of Unicode noncharacters (U+FDD0, index, U+FDD1), not as the placeholder spelling; request text holding either code point is refused, and only image blocks inside content lists skip the refusal |
| 2026-12-17 | §3 "Prefix key" (review F5) | The key record also mixes the pixel plan (`best_w`, `best_h`, `n_vit_h`, `n_vit_w`) after the grid; `PROMPT_PATH_EPOCH` stays 2 |
| 2026-12-17 | §3 "Image mask", §7 placeholder row (review L6) | The placeholder spelling is refused in client-written text only; in assistant content, reasoning and tool calls (where a sampled id 129264 puts it) it is ordinary text, never an image. The reference refuses it there too |
| 2026-12-17 | §7 (review L2) | An image whose header is valid but whose pixels do not decode fails its first request mid-prefill (`invalid_image_format`, class `image`); its digest is then recorded (1024 digests, process-wide), and later requests with the same bytes substitute or refuse it at intake per `WW_IMAGE_ON_ERROR` |
| 2026-12-17 | §6 "Prompt tokens" | An image takes at most 1024 positions at the defaults, delimiters included (`n_llm_h × (n_llm_w + 1) + 2 ≤ 1024`); the reference grid table (`tests/fixtures/vision/grid.json`, 65 sizes) spans 184–1024. "1026" was wrong |
| 2026-12-17 | §8, §9 V4 (validation) | Validated in [session vision](../../benchmarks/reports/vision-20261217.md) on `white-whale:4aa2c23`: encoder within 1.5x the reference's BF16 noise on every golden, model-path GPU tests 9/9, `test-image.py` 4/4 and the same answers as the vLLM stack on the shared live checks, decode ~4k C1 / C6 −0.7 / −0.5 %. Not run from §8: two image sessions at once, the first-token time |
| 2026-12-17 | §9 V4 (release) | Release image `white-whale:c39f589` (branch head, V4 included) re-validated (GPU 9/9, recipe 4/4, live 9/9) and promoted to `white-whale:latest`; production runs it ([report, Release image](../../benchmarks/reports/vision-20261217.md#release-image-added-0240)). |
| 2026-12-17 | §7 intro | For a refused connection (`http://` to a closed port) this vLLM build answered 500 `InternalServerError` after 5.0 s, not 422 ([report, Failure path](../../benchmarks/reports/vision-20261217.md#failure-path)) |
