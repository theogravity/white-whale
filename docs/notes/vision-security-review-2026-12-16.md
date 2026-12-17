<!-- status: record
conclusion: Adversarial security review (V3.5) of the image-input path on feature/vision 49bc7db6, CPU only. 2 High, 2 Medium, 1 Low confirmed with failing reproducers: F1 the URL fetch has no total deadline (reqwest's blocking timeout is per read) and no default size cap (vLLM stops at 256 MiB), so a hostile server can grow memory without bound; F2 fetches run 8 at a time inside a request slot shared by all requests (8 slow requests answer every other client 429); F3 pixel decodes share rayon's global pool with the engine's per-step work and the inference thread waits on them; F4 a message object typed "image" carries the placeholder spelling past the refusal and panics the request worker; F5 the prefix key's grid does not pin the pixel plan. Decoders, file://, redirects, the domain list, the tokenizer path, prefix keys across users and the kernels' bounds: no defect.
link: vision-design-2026-12-16.md
-->
# Security review of the image-input path (2026-12-16)

Adversarial review V3.5 of the [vision design](vision-design-2026-12-16.md#9-phases), for whoever fixes the
findings before V4. It compares every limit with the vLLM stack's defaults (the baseline): weaker than vLLM is a
finding, hardening beyond vLLM is a recommendation.

| Item | Value |
|---|---|
| Revision | `feature/vision` `49bc7db6`, reviewed on branch `review/vision-security` |
| Scope | `src/vision/*`, `src/chat.rs` image paths, `src/api.rs` `prepare`, `src/model_vision.rs`, `src/prefix.rs` `KeyIds`, `native/vision.cu`, `native/engram.cu` `apply_masked` |
| Baseline | vLLM `0.31.1rc1.dev376+g5555a2d8f` in image `dsv41-flash-1214-exl3-3bpw-sm120`: `vllm/connections.py`, `vllm/multimodal/media/{connector,image}.py`, `vllm/renderers/chat_utils.py`, `vllm/envs.py`, read with `docker run --entrypoint cat` (no GPU, no server) |
| Method | Code reading; reproducers as Rust tests (loopback `TcpListener` only, no docker, no GPU); 20,000 mutated fixture inputs through the decoder under `catch_unwind` |
| Tests | `src/vision/security_review_tests.rs`, plus one test each in `src/chat_vision_tests.rs` and `src/api/vision_tests.rs`; every name starts with `security_review_` |
| Run | `env -u SHELLOPTS bash tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill security_review`: 7 reproducers fail, 5 probes pass (2026-12-16) |
| Test build | At `49bc7db6` the test binary did not compile: `src/vision/session_tests.rs` called `ImageSource::new` without its `PlanConfig` argument (merge of `vision/v2` and `vision/v3`). This branch fixes that one test line |

Severity: High = remote crash, memory corruption, SSRF beyond vLLM, cache cross-talk, secret exposure, or a denial
of every client. Medium = per-request or cross-session degradation beyond vLLM, a reachable panic, wrong results.
Low = hardening, hygiene, gaps vLLM shares.

## Findings

| Id | Severity | Component | Claim | Reproducer | vLLM | Fix |
|---|---|---|---|---|---|---|
| F1 | High | `intake.rs` `fetch` | The body read has no total deadline and, by default, no size cap: a hostile server streams or drips forever | `security_review_f1_fetch_timeout_covers_the_whole_body`, `security_review_f1_default_policy_caps_remote_downloads_like_vllm` | Total timeout per attempt (aiohttp); 256 MiB cap by default | Deadline for the whole read; default cap 256 MiB |
| F2 | High | `api.rs` `prepare`, `intake.rs` `intake` | Fetches run 8 at a time while the request holds one of `max(WW_MAX_LIVE, 8)` shared slots; intake time grows with the image count | `security_review_f2_intake_time_does_not_scale_with_the_image_count` | All images of a prompt in one `asyncio.gather`, no shared slot | Fetch all images at once (bounded) under one request deadline, outside the slot |
| F3 | Medium | `intake.rs` `ImageSource::prefetch`, `model_vision.rs` | Decodes run on rayon's global pool, which the engine's per-step work shares; the inference thread waits on an unfinished decode | `security_review_f3_image_decodes_do_not_starve_the_engine_pool` | Decodes in the API server process (8 loader threads); the GPU loop never waits on one | Own bounded decode pool; never block the inference thread on a decode |
| F4 | Medium | `chat.rs` `reject_placeholder_text`, `Prompt::content` | An object typed `image`/`image_url`/`input_image` is skipped whole, message objects included: the placeholder spelling reaches the marker parser and panics the worker | `security_review_f4_a_typed_message_cannot_smuggle_the_placeholder`, `security_review_f4_smuggled_placeholder_is_a_400_not_a_worker_panic` | 400 expected from the reference encoder's `_validate_no_image_sp_tokens` (not run) | Skip only image *blocks* in content lists; parse markers without `expect` |
| F5 | Low | `prefix.rs` `hash_image` | The key mixes `(n_llm_h, n_llm_w)`, which does not pin the resized pixels: two grid settings share a key | `security_review_f5_the_key_grid_pins_the_pixel_plan` | No equivalent setting (no token-budget switch) | Mix `best_w`, `best_h` (or the `PlanConfig`) into the key |
| L1 | Low | design note §2b | §2b says vLLM has "no raw-byte cap"; this vLLM build caps remote downloads at 256 MiB (`VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`) and retries a fetch up to 3 times (timeouts 5, 20, 80 s) | analysis only | — | Correct §2b with a dated note |
| L2 | Low | `model_vision.rs` `encode_chunk_images` | A header-valid image whose body is broken passes intake and fails the request mid-prefill as an engine error (500 on a JSON reply), never substituted | analysis only (lazy-decode test in `intake_tests.rs` shows the late failure) | 400 at intake | Decode at intake when the span is not restored, or substitute on failure |
| L3 | Low | `api.rs` `image_line`, `request_errors::line` | Error text carries attacker strings: reqwest errors with the full URL, a data URL's whole header; `\r` is not escaped in the log line | analysis only | Echoes URLs in errors too | Truncate every echoed URL or header; escape `\r` |
| L4 | Low | `intake.rs` `read_local` | `canonicalize`, then `read` by path: a directory inside the root swapped for a symbolic link in between escapes the root; the whole file is read into memory | analysis only | `resolve()` then open: the same race | `openat2` with `RESOLVE_BENEATH`, read through the opened descriptor |
| L5 | Low | `intake.rs` `prefetch` | `rayon::spawn` without a panic handler aborts the process on a panic; none was found | probe `security_review_probe_mutated_inputs_never_panic` | A decode error fails the request | `catch_unwind` around the decode |
| L6 | Low | sampling, `chat.rs` | A sampled id 129264 detokenizes to the placeholder spelling; the re-sent history is then refused with 400 every turn | analysis only | Same validation in the reference encoder | Ban id 129264 in sampling |

### F1: the fetch has no total deadline and no default size cap

- `Policy::fetch_timeout` is documented as "connect, redirects and body together". reqwest's blocking client applies
  it to the request up to the headers, then to each `Read::read` call of the body (`blocking/response.rs`).
- `WW_IMAGE_MAX_MIB` defaults to 0, so `response.read_to_end` grows one `Vec` until the server closes.
- Scenario, time: a server sends the headers, then one byte every 4 s. The fetch never times out; the request's
  worker and slot stay held (F2). The reproducer drips every 250 ms against a 1 s timeout and is still reading
  after 3 s.
- Scenario, memory: a server streams without `Content-Length` at network speed. 999 such images in one request,
  8 at a time, each read to the end: memory grows until the host OOM killer ends the engine. The reproducer reads
  257 MiB whole with the default policy.
- vLLM: `aiohttp` with `timeout=5` is a total timeout per attempt, and `_async_read_response_bytes` stops at
  `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` = 256 MiB while streaming.

### F2: one request's fetches hold a shared slot for minutes

- `post_request_with_id` takes a permit of `encoders` (`max(WW_MAX_LIVE, 8)` permits) and runs `prepare`, fetches
  included, on a blocking worker. Without a permit a request gets 429 "too many pending requests", text-only
  requests and `count_tokens` included.
- `intake` fetches in waves of `FETCH_THREADS` = 8. With correct timeouts a request of 999 slow images holds its
  permit about 125 × 5 s = 625 s (arithmetic); with F1 it holds it without end.
- Scenario: 8 requests whose image URLs point at a slow server deny service to every other client for that long.
  `count_tokens` fetches the same URLs, so the cheap endpoint is as effective.
- The reproducer: 40 images of a server that answers after 1 s took 5.0 s of intake (2026-12-16).
- vLLM: `resolve_items` awaits every image of the prompt in one `asyncio.gather` on the event loop; no global
  permit is held while it waits.

### F3: image decodes stall the engine's step work

- `SessionImages::new` calls `ImageSource::prefetch` for every span not restored: `rayon::spawn` on the global pool.
- The same pool runs per-step engine work: `engram.rs` `gather_at` (`par_iter_mut`), `moe.rs` `upload_slot`, the
  TP2 expert fills. A `par_iter` from the inference thread is injected behind every decode already queued.
- `encode_chunk_images` calls `preprocessed()` on the inference thread; for a decode still running it waits.
- The reproducer (24 pool threads): an 8-piece `par_iter` waited 198 ms behind 96 queued decodes of 32 ms each.
- Estimate at production sizes: ~12.5 ns per pixel from that run gives ~2.2 s per 178,956,970-pixel image; 500
  such images (1024 positions each fit the window) are ~23 s of queued work on 48 threads, during which every
  session's steps wait.
- vLLM decodes in the API server process; the engine core receives processed tensors.

### F4: the placeholder refusal skips typed message objects

- `reject_placeholder_text` `holds` returns false for any object where `is_image` is true, that is any object with
  `"type"` set to `image`, `image_url` or `input_image`. A message object may carry such a field; `normalize` reads
  only `role` and `content`, so its text is rendered.
- With at least one image in the request, `Prompt::content` parses that text for markers:
  - a bare placeholder panics at `expect("an image marker is closed")` (`chat.rs:195`);
  - a non-numeric or out-of-range index panics in `parse().expect` or the slice index;
  - `<placeholder>0<placeholder>` is accepted as a second copy of image 0.
- The panic unwinds the blocking worker (`panic = "unwind"`, so the process survives); the client gets 500
  "tokenizer worker failed" instead of 400 `invalid_image_placeholder`, and each panic prints to the log.
- Only the sender's own request is affected; no other request's images or KV are reachable through the marker
  index (the image list is per request).

## No defect

| Checklist row | Verdict and evidence |
|---|---|
| 1. Decompression bombs | The pixel cap is checked from the decoder's header before any pixel buffer, and `set_limits` refuses a header whose buffer exceeds `max_alloc` (cap × 8 + 64 MiB). Probe `security_review_probe_bombs_are_refused_from_the_header` (GIF logical screen, BMP) |
| 1. Truncated and mutated streams, panics | 20,000 mutations of the ten fixtures (byte flips, truncation): no panic; the committed probe runs 3,000. Truncated bodies are errors (`intake_tests.rs`) |
| 1. Multi-frame, metadata, polyglots, 16-bit, CMYK, palettes, zero area | GIF and TIFF decode the first frame or page only; EXIF orientation errors are ignored as vLLM does; ICC profiles are not applied; the format is sniffed from the magic bytes and trailing data is ignored; zero-area images are errors; 16-bit and palette inputs convert through `to_rgba8`/`into_rgb8` |
| 1. Integer overflow | `w * h` in `u64`; resampler accumulators `i64`; coefficient tables ≤ 16 bytes per input column; `pad` bounds hold because `contain` never exceeds the target |
| 2. Redirect re-check | Each hop is checked against `WW_IMAGE_URL_DOMAINS` (`intake_tests.rs`); redirects to `file:` and `data:` fail (probe `security_review_probe_redirects_to_other_schemes_fail`) |
| 2. URL tricks | Userinfo, a lookalike host, an IPv6 literal, a trailing dot and a fragment are refused by the domain list (probe `security_review_probe_domain_list_tricks_are_refused`) |
| 2. `file://` | `..`, a symbolic link out of the root, `/dev/zero`, a FIFO and a directory are refused (probe `security_review_probe_file_urls_refuse_escapes_and_special_files`); the race is L4 |
| 2. DNS rebinding, https→http downgrade, proxies | Name-based checks and followed downgrades as in vLLM; reqwest reads `HTTP(S)_PROXY`/`NO_PROXY` as aiohttp `trust_env=True` does: parity |
| 2. `WW_IMAGE_URL_INSECURE_TLS` | Off by default, logged at boot, reported in `/metrics` `vision.insecure_tls`; plain `http` unaffected |
| 3. Pinned and device memory | Encoder scratch is bounded by the plan (`MAX_PATCHES`, `scratch_estimate`); pinned weights are a fixed region checked tensor by tensor |
| 3. Base64, hashing | Bounded by the 32 MiB body limit; one SHA-256 per image per turn |
| 3. Decode memory | Peak per image at the cap ≈ 2.7 GB for 16-bit RGBA (estimate: decoder buffer, RGBA8, RGB). vLLM keeps every decoded image of a request in memory, so one request is not worse than vLLM; the concurrency is F3 |
| 4. Tokenizer path | The base vocabulary ends at id 127,999; `plain` and the fast tokenizer drop the added vocabulary; `expand` refuses a placeholder count that differs from the image count |
| 4. Count vs prompt, overflow | Both plan from the same header and policy; the window check runs after expansion; substituted images count as their text |
| 4. `WW_VISION=0` | Image blocks become the text placeholder; no spans, no fetch |
| 5. Kernels and FFI | Sizes pass through `try_into`; `merge` checks `count ≤ 65535`, the stream layout and the aligner rows against the plan; kernel indices use `size_t`; a staging copy waits on an event recorded after the slot's last use; `apply_masked` gets a mask window checked equal to the batch |
| 5. Plan vs patches mismatch | `validate()` checks the patch count; `Encoder::merge` refuses aligner rows that do not match the span's plan |
| 6. Cross-user KV | Keys mix the digest at each span start; `shared_boundary` compares images; own-output reuse and idle replays skip prompts with images |
| 6. Warnings content | Messages name `WW_*` settings and the client's own URL or path; a canonical path appears only for an unreadable file inside the allowed root. vLLM's messages name its flags and the allowed root |
| 7. Logs and counters | One line per failed image, bounded by the request body; counters are `u64`; image failures have their own class |

## Recommendations beyond vLLM

| Recommendation | Why |
|---|---|
| Refuse loopback, link-local (169.254.0.0/16, fe80::/10), metadata and private addresses for `http(s)` images by default, checked on the connected address of every hop; an opt-in for internal hosts | vLLM fetches any address; `compose.yml` runs the engine with host networking, beside every local service of the host |
| A request-wide intake deadline and a per-request byte budget | Bounds the slot time and memory of a request whatever its image count |
| Decode concurrency cap and `max_image_width`/`max_image_height` in `Limits` | Bounds the transient decode memory (~2.7 GB per image) below rayon's thread count |
| Cache fetched bytes by URL for a short time | A resent history refetches every image each turn |
| Ban id 129264 in decode sampling (L6) | Keeps conversations re-sendable |

## Resolution (2026-12-17)

Fixed on branch `fix/vision-security` (from `a8bef015`), one commit per finding. All 7 reproducers and the 5 probes
pass; `tools/test_all.sh` passes.

| Id | Commit | Fix | Test |
|---|---|---|---|
| F1 | `80e3b84a` | One deadline for the whole fetch (async reqwest under `tokio::time::timeout_at`, body read chunk by chunk); `WW_IMAGE_MAX_MIB` default 256 (0 = off), applied to fetched bodies (from `Content-Length` when sent, else while streaming), base64 and data URLs (from the encoded length) | `security_review_f1_*`; `the_byte_cap_defaults_to_vllms_and_covers_inline_data` |
| F2 | `bf7473cc` | The handler renders the request (slot), loads the images on the runtime without a slot, then tokenizes (slot, waited for, not 429). All of a request's images at once, 32 together; `WW_IMAGE_INTAKE_TIMEOUT_S` (default 30) ends the intake, unfinished images are `invalid_image_url`. `count_tokens` takes the same path | `security_review_f2_*`; `the_intake_budget_ends_every_unfinished_image`, `slow_images_hold_no_request_slot` |
| F3 | `7f86f7a2` | Decodes on `vision::decode_pool` (`WW_IMAGE_DECODE_THREADS`, default 4, boot-only), never rayon's global pool. Before each step the scheduler leaves out a session whose next chunk meets a span still decoding (`BatchEngine::images_waiting`); `prefill_run` returns an empty step rather than wait, and the encode reads the decode without blocking | `security_review_f3_*`; `a_session_waiting_on_an_image_decode_sits_out_while_others_step`, `decoded_for_starts_the_decode_and_never_waits` |
| F4 | `e3a745f5` | The refusal skips only image blocks inside content lists; the marker is U+FDD0 index U+FDD1 (refused in request text), so the placeholder spelling can no longer address an image; the parser has no `expect` (a malformed marker is a 400 `invalid_image_placeholder`) | `security_review_f4_*`; `security_review_f4_marker_code_points_are_refused_and_malformed_markers_never_panic` |
| F5 | `a90ff3f0` | `hash_image` mixes `best_w`, `best_h`, `n_vit_h`, `n_vit_w` after the grid; no epoch bump (image keys only) | `security_review_f5_*` (changed: it asserted the two plans equal, which no fix can make true; it now compares the key records); `image_spans_mix_their_digest_into_the_keys_and_text_keys_stay_the_same` expected bytes |
| L1 | `2a29abde` | Design note §11: vLLM's 256 MiB cap and 3 retries (5, 20, 80 s); the engine matches the cap with one attempt | analysis only |
| L2 | `1e08b824` | A failed lazy decode is recorded by digest (1024, process-wide); intake (counting too) fails the same bytes with the recorded code, substituted or refused per `WW_IMAGE_ON_ERROR`. The first request fails as before (`invalid_image_format`, class `image`) | `a_body_broken_image_fails_at_intake_after_its_first_decode`, `the_failed_decode_record_is_bounded` |
| L3 | `b61eafd1` | Client strings in image errors cut at 120 characters (URLs, data-URL heads, source types, hosts, paths); reqwest errors without the URL; `request_errors::line` escapes `\r` | `image_errors_echo_at_most_120_characters_of_client_text`, `line_carries_id_phase_class_and_text` |
| L4 | `d215267e` | Path check, then `open` (`O_NONBLOCK`, `O_NOCTTY`), then the opened descriptor is checked (path via `/proc/self/fd`, regular file, size against `WW_IMAGE_MAX_MIB`) and read through | `local_images_are_checked_through_the_opened_descriptor`; the `file://` probe |
| L5 | `413bcd29` | The decode runs under `catch_unwind`: a panic is that image's `invalid_image_format`; the decode pool's workers catch panics too. The mutation probe stays | `a_decoder_panic_is_an_image_error`; `security_review_probe_mutated_inputs_never_panic` |
| L6 | `a7060b5c` | Not a sampling ban: the placeholder spelling in model-written text (assistant content, reasoning, tool calls) is ordinary text, not a 400; client text keeps the reference's refusal. A logit mask would touch every selection path (argmax, sampling, TP2 split selection, both drafters, the spec-verify kernels, the CPU path) and the captured decode graph, and could not be identity-gated or timed on this CPU-only branch | `literal_placeholder_text_is_refused_with_vision_on` |
