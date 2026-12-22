# TrellisMX phase 1 evidence (2026-12-21)

Raw evidence for [the TrellisMX support note](../../../../docs/notes/trellismx-support-2026-12-21.md). CPU only; the
scripts ran from `/tmp/tmx/scripts` in a venv with `numpy`, `protobuf`, `grpcio-tools` and `zstandard`, with
`helios/proto/*.proto` (NVIDIA/hyperflare-inference `305cd673`) compiled into `/tmp/tmx/gen`.

| File | What |
|---|---|
| `verify_expert.py` → `verify_expert.out` | Layer-0 experts 0 / 2 / 35 / 100 decoded from `layer-000-rank-0.safetensors` against the official MXFP4 weights (median row cosine gate / up / down, norm ratio) for both alphabets and both w13 scale orders |
| `manifest.py`, `m1.py` → `manifest_ranks.out` | The gb202 core's signed manifest: deployments, ranks, allocations, initializers, named weight views |
| `extents.py`, `cmp_ext.py` → `cmp_ext.out` | The gb202 expert extent directory and the extents against the sidecar streams |
| `m4.py` → `engram_tables.out`, `m5.py`, `cmp_engram.py`, `cmp_engram4.py` → `cmp_engram4.out` | The gb202 Engram tables against official shard 47 (HTTP ranges) |
| `remote_hdr.py`, `remote_hdr2.py`, `hdr_*.json` | Safetensors headers read over HTTP ranges (sidecars of layers 0 and 20, the QAD delta, the non-expert file) |
