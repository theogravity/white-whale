<!-- status: record
conclusion: Ship checklist for image input (phase V4): the exact diffs for the workstation's model-cli template (the 14 image settings at the engine defaults, a commented-out file:// volume) and models.yaml (supports_vision true for the three White Whale LiteLLM routes), then the release steps: image build, live GPU validation, report, records, tag. Not applied by the V4 agent; the reviewer applies and runs them.
link: vision-design-2026-12-16.md
-->
# Image input: ship checklist (2026-12-17)

The steps after phase V4 of the [vision design](vision-design-2026-12-16.md#9-phases), for the reviewer who validates
and releases image input. The repo side is done on `vision/v4-ship`; the workstation side (`~/llm`) and the release
are below, in order.

## 1. Workstation diffs (`~/llm`, not applied)

Apply from `~/llm` with `git apply -p1` (both checked with `git apply --check` on 2026-12-17). The template carries the
same defaults as the engine's `compose.yml`; overrides go in `~/llm/models/.env`.

### 1a. `model-cli/templates/models/white-whale.yml`

```diff
--- a/model-cli/templates/models/white-whale.yml
+++ b/model-cli/templates/models/white-whale.yml
@@ -30,6 +30,22 @@
       # decode 160-163 -> 182 tok/s, thinking tokens per task 22.8k -> 10.8k). Per-request opt-out: think_style
       # "none" (OpenAI/Responses) or thinking.style "none" (Anthropic). none = the engine default (vanilla prompts).
       WW_THINK_STYLE: $${WW_THINK_STYLE:-none}
+      # Image input (engine API.md "Images", CONFIGURATION.md "Image input (vision)"): the engine defaults, the
+      # vLLM stack's limits; override in models/.env. WW_IMAGE_LOCAL_PATH needs the commented-out volume below.
+      WW_VISION: $${WW_VISION:-1}
+      WW_IMAGE_MAX_TOKENS: $${WW_IMAGE_MAX_TOKENS:-1024}
+      WW_IMAGE_MIN_PIXELS: $${WW_IMAGE_MIN_PIXELS:-295936}
+      WW_IMAGE_MAX_PIXELS: $${WW_IMAGE_MAX_PIXELS:-178956970}
+      WW_IMAGE_MAX_MIB: $${WW_IMAGE_MAX_MIB:-256}
+      WW_IMAGE_MAX_PER_REQUEST: $${WW_IMAGE_MAX_PER_REQUEST:-999}
+      WW_IMAGE_URL_FETCH: $${WW_IMAGE_URL_FETCH:-1}
+      WW_IMAGE_URL_DOMAINS: $${WW_IMAGE_URL_DOMAINS:-}
+      WW_IMAGE_FETCH_TIMEOUT_S: $${WW_IMAGE_FETCH_TIMEOUT_S:-5}
+      WW_IMAGE_INTAKE_TIMEOUT_S: $${WW_IMAGE_INTAKE_TIMEOUT_S:-30}
+      WW_IMAGE_URL_INSECURE_TLS: $${WW_IMAGE_URL_INSECURE_TLS:-0}
+      WW_IMAGE_LOCAL_PATH: $${WW_IMAGE_LOCAL_PATH:-}
+      WW_IMAGE_ON_ERROR: $${WW_IMAGE_ON_ERROR:-placeholder}
+      WW_IMAGE_DECODE_THREADS: $${WW_IMAGE_DECODE_THREADS:-4}
       WW_MAX_SEQS: "6"
       WW_MIXED_PREFILL_TURNS: "1"
       WW_MAX_LIVE_SEQS: "32"
@@ -225,6 +241,8 @@
       - $${WW_CUDA_DIR:-/usr/local/cuda}:/usr/local/cuda:ro
       - $${WW_MODEL_DIR:-/mnt/models/dsv41-flash-1214-exl3}:/mnt/models/dsv41-flash-1214-exl3:ro
       - $${WW_PLANS_DIR:-${HOME}/llm/white-whale/plans}:/plans:ro
+      # file:// images: mount a host directory and set WW_IMAGE_LOCAL_PATH=/images in models/.env.
+      # - $${WW_HOST_IMAGE_DIR:-${HOME}/images}:/images:ro
     runtime: nvidia
     command: >-
       serve --model-dir /mnt/models/dsv41-flash-1214-exl3 --host 0.0.0.0 --port $${WW_PORT:-8001}
```

### 1b. `models.yaml` (the White Whale entry)

LiteLLM's three White Whale routes (`anthropic/`, `deepseek/`, `openai/`) come from this one entry, so one line turns
`supports_vision` on for all of them.

```diff
--- a/models.yaml
+++ b/models.yaml
@@ -69,6 +69,6 @@
       supports_reasoning: true
       prefix: "anthropic/"
       mode: chat
-      supports_vision: false
+      supports_vision: true
       supports_function_calling: true
       supports_pdf_input: false
```

### 1c. Apply

| Step | Command |
|---|---|
| Generate the model file and the LiteLLM config | `cd ~/llm/model-cli && go run . sync` |
| Check the routes | `grep -n -A12 'Flash (Rust TP2)\|Flash Rust' ~/llm/lite-llm/litellm_config.yaml`: `supports_vision: true` on all three |
| Restart LiteLLM (config read at start only) | `cd ~/llm/lite-llm && docker compose up -d --force-recreate litellm` |
| Roll the engine with the new image (section 2) | `model-cli stop && model-cli switch white-whale` |

## 2. Release

| # | Step | Done when |
|---|---|---|
| 1 | Merge `vision/v4-ship` into `feature/vision`; run `env -u SHELLOPTS bash tools/test_all.sh` | All steps pass |
| 2 | Build the image: `env -u SHELLOPTS bash tools/ww_build.sh deploy/build-image.sh host white-whale:<sha>` | `white-whale:<sha>` exists; `latest` not moved |
| 3 | GPU tests: `env -u SHELLOPTS bash tools/test_gpu.sh cuda_vision` (encoder goldens, scratch cap, large grids, two-image prompt, straddling spans, restored spans, text prompt unchanged) | All pass |
| 4 | Live session on that image: the design note's §8 end-to-end row (`bench/test-image.py` 4/4, the pack's two-image prompt, a screenshot, a chart, an image in a tool result, an `http(s)` image, two image sessions at once, the same prompts on the vLLM stack) and the no-regression row (text identity references, decode C1 / C6 at 4k in the noise band, prefix hit rate) | Report `benchmarks/reports/vision-20261217.md` written |
| 5 | Through LiteLLM after section 1: one image request per route, and Claude Code with a pasted image | Answers describe the image; `/metrics` `vision.images` grows |
| 6 | Records: ledger entry and open items; the design note's status (`open` to `promoted`); FINDINGS Phase K2 pending line; CHANGELOG `v1.3.0` lead line (workstation tag, date, validation) and its table row; the CHANGELOG `Measured:` line as a link; `python3 tools/gen_notes_index.py` | Docs checks pass |
| 7 | Promote: `LATEST=1 deploy/build-image.sh promote white-whale:<sha>` (the session-tested image, never a rebuild), then section 1c | Production serves images; `/health` 200 |
| 8 | Merge to `main`, full Python suite, push, check CI; tag `v1.3.0` (the release workflow publishes `ghcr.io/theogravity/white-whale:1.3.0` and the GitHub Release from the CHANGELOG section) | Release published |

Versioning: the release version comes from the tag; `Cargo.toml` stays at `0.1.0` (no release has bumped it).
