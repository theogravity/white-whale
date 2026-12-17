#!/usr/bin/env python3
"""Reference goldens for the vision encoder (ViT + aligner): docs/notes/vision-design-2026-12-16.md §8.

CPU only. Runs the pack's own `inference/vision.py` in BF16 (its norms and rotary in F32) on deterministic
synthetic patch grids and one real image, and writes what the GPU tests in `src/vision/encoder_tests.rs` compare
against. Run inside the vLLM image (torch, safetensors and Pillow; the host has none of them), never with `--gpus`:

    docker run --rm --entrypoint python3 --cpuset-cpus 12-23,36-47 --memory 24g \\
      -v /mnt/models/dsv41-flash-1214-exl3:/pack:ro -v $PWD/tools:/tools:ro \\
      -v $PWD/tests/fixtures/vision:/out dsv41-flash-1214-exl3-3bpw-sm120 \\
      -I /tools/gen_vision_encoder_goldens.py --pack /pack --out /out

Output under `<out>/encoder/`:
- `<case>.json`: the grid, the input (synthetic: the generator's seed and the SHA-256 of its BF16 patches, which the
  Rust generator `synthetic_patches` must reproduce; stored: the patch file), the output file and its SHA-256, and
  for the small cases the ViT output file. `output.noise` (and `vit.noise`) is the reference's own BF16 noise floor:
  `mean_abs`, `mean_cos`, `min_cos` of the BF16 run against the same modules in F32 (all rows), which the GPU test
  scales into its bounds (a per-row cosine of 0.999 is out of reach for a 32-block BF16 tower).
- `<case>.out.bin`: aligner output, `n_llm_h * n_llm_w` rows x 5120, BF16 little-endian (with `output.row_stride`
  s > 1: only rows 0, s, 2s, ...).
- `<case>.vit.bin` (small cases): final-normed ViT output, `n_vit_h * n_vit_w` rows x 1024, BF16.
- `<case>.patches.bin` (the real image only): its patches, BF16.
- `delimiters.bin`: `image_start`, `image_end`, `image_newline`, 3 x 5120 BF16 (the merge test needs no pack).
- `rope.json`: sampled `get_vision_cos_sin` values for the Rust table generator's unit test.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import types

import torch

# (case name, n_vit_h, n_vit_w, seed, store the ViT output too, stored output row stride)
# grid_92x91 is near the 1024-token limit (31 x 31 aligner rows, a 994-position span; both grid edges padded):
# only every 4th output row is stored, to keep the fixtures small.
SYNTHETIC = [
    ("grid_2x3", 2, 3, 1, True, 1),
    ("grid_8x8", 8, 8, 2, True, 1),
    ("grid_11x17", 11, 17, 3, True, 1),
    ("grid_39x39", 39, 39, 4, False, 1),
    ("grid_73x72", 73, 72, 5, False, 1),
    ("grid_92x91", 92, 91, 6, False, 4),
]
PATCH = 14


def synthetic_pixels(n_vit_h, n_vit_w, seed):
    """Integer RGB pixels [h][w][c] from a 32-bit LCG: a gradient, a checkerboard and 6 bits of noise.

    Mirrored exactly by `synthetic_patches` in src/vision/encoder_tests.rs (integer math only)."""
    h, w = n_vit_h * PATCH, n_vit_w * PATCH
    state = (seed * 2654435761 + 1) & 0xFFFFFFFF
    out = bytearray(h * w * 3)
    i = 0
    for y in range(h):
        for x in range(w):
            for c in range(3):
                state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
                noise = (state >> 24) & 63
                board = 64 if ((x // 37) + (y // 23)) % 2 else 0
                out[i] = (x * 3 + y * 5 + c * 85 + board + noise) % 256
                i += 1
    return torch.frombuffer(out, dtype=torch.uint8).reshape(h, w, 3)


def patches_from_pixels(pixels, n_vit_h, n_vit_w):
    """The reference `load_image` normalisation and patch reshape, from an [h][w][3] uint8 tensor."""
    x = pixels.to(torch.float32).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    p = PATCH
    return x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)


def bf16_bytes(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().astype("<i2").tobytes()


def noise(bf16_rows, f32_rows):
    """BF16 rows against F32 rows: mean absolute error, mean and minimum per-row cosine."""
    a, b = bf16_rows.float(), f32_rows.float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    return {"mean_abs": (a - b).abs().mean().item(), "mean_cos": cos.mean().item(), "min_cos": cos.min().item()}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_tensors(pack):
    from safetensors import safe_open

    with open(os.path.join(pack, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    names = [n for n in weight_map if n.startswith(("vision.", "aligner.", "image_"))]
    by_shard = {}
    for n in names:
        by_shard.setdefault(weight_map[n], []).append(n)
    tensors = {}
    for shard, shard_names in sorted(by_shard.items()):
        with safe_open(os.path.join(pack, shard), framework="pt", device="cpu") as f:
            for n in shard_names:
                tensors[n] = f.get_tensor(n)
    return tensors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma-separated case names (default: all)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    out_dir = os.path.join(args.out, "encoder")
    os.makedirs(out_dir, exist_ok=True)

    config = json.load(open(os.path.join(args.pack, "inference", "config.json")))
    margs = types.SimpleNamespace(
        dim=config["dim"],
        vision_dim=config["vision_dim"],
        vision_n_heads=config["vision_n_heads"],
        vision_n_layers=config["vision_n_layers"],
        vision_inter_dim=config["vision_inter_dim"],
        vision_patch_size=config["vision_patch_size"],
        vision_rope_theta=float(config.get("vision_rope_theta", 10000.0)),
        vision_downsample_ratio=config["vision_downsample_ratio"],
        vision_max_n_token=config["vision_max_n_token"],
        vision_min_pixels=config["vision_min_pixels"],
        vision_max_wh_ratio=config["vision_max_wh_ratio"],
    )
    vision = load_module(os.path.join(args.pack, "inference", "vision.py"), "vision")
    image_processor = load_module(os.path.join(args.pack, "inference", "image_processor.py"), "image_processor")

    tensors = load_tensors(args.pack)
    # The reference builds the model under a BF16 default dtype (generate.py); RMSNorm keeps its F32 weight.
    torch.set_default_dtype(torch.bfloat16)
    vit = vision.ViT(margs).eval()
    aligner = vision.Aligner(margs).eval()
    torch.set_default_dtype(torch.float32)
    vit.load_state_dict({k[len("vision."):]: v for k, v in tensors.items() if k.startswith("vision.")}, strict=True)
    aligner.load_state_dict({k[len("aligner."):]: v for k, v in tensors.items() if k.startswith("aligner.")}, strict=True)
    # The same modules in F32 (weights converted exactly from BF16): the noise floor of the BF16 reference.
    vit32 = vision.ViT(margs).eval()
    aligner32 = vision.Aligner(margs).eval()
    vit32.load_state_dict({k[len("vision."):]: v.float() for k, v in tensors.items() if k.startswith("vision.")}, strict=True)
    aligner32.load_state_dict(
        {k[len("aligner."):]: v.float() for k, v in tensors.items() if k.startswith("aligner.")}, strict=True
    )

    with open(os.path.join(out_dir, "delimiters.bin"), "wb") as f:
        for name in ("image_start", "image_end", "image_newline"):
            f.write(bf16_bytes(tensors[name]))

    # Rotary samples: get_vision_cos_sin(11, 17, 32, theta) at a few (position, index) pairs.
    rope_dim = margs.vision_dim // margs.vision_n_heads // 2
    cos, sin = vision.get_vision_cos_sin(11, 17, rope_dim, margs.vision_rope_theta)
    samples = []
    for pos in (0, 1, 16, 17, 100, 186):
        for j in (0, 1, 7, 15, 16, 17, 31):
            samples.append({"pos": pos, "j": j, "cos": cos[pos, 0, j].item(), "sin": sin[pos, 0, j].item()})
    json.dump({"n_h": 11, "n_w": 17, "dim": rope_dim, "theta": margs.vision_rope_theta, "samples": samples},
              open(os.path.join(out_dir, "rope.json"), "w"), indent=1)

    cases = []
    for name, n_vit_h, n_vit_w, seed, keep_vit, stride in SYNTHETIC:
        patches = patches_from_pixels(synthetic_pixels(n_vit_h, n_vit_w, seed), n_vit_h, n_vit_w)
        cases.append((name, patches, n_vit_h, n_vit_w, {"kind": "synthetic", "seed": seed}, keep_vit, stride))
    # One real photograph: the pack's corn.jpeg scaled to 544 x 544 (a 39 x 39 grid), through the reference load_image.
    from PIL import Image

    with Image.open(os.path.join(args.pack, "inference", "examples", "images", "corn.jpeg")) as im:
        buf = io.BytesIO()
        im.convert("RGB").resize((544, 544), Image.BICUBIC).save(buf, format="PNG")
    patches, n_vit_h, n_vit_w, _, _ = image_processor.load_image({"data": buf.getvalue()}, margs)
    cases.append(("corn_544", patches, n_vit_h, n_vit_w, {"kind": "stored", "file": "corn_544.patches.bin"}, False, 1))

    only = set(args.only.split(",")) if args.only else None
    for name, patches, n_vit_h, n_vit_w, source, keep_vit, stride in cases:
        if only and name not in only:
            continue
        started = time.time()
        flat = patches.reshape(n_vit_h * n_vit_w, -1).to(torch.bfloat16)
        patch_bytes = bf16_bytes(flat)
        with torch.inference_mode():
            vit_out = vit(flat, n_vit_h, n_vit_w)
            out = aligner(vit_out, n_vit_h, n_vit_w)
            vit32_out = vit32(flat.float(), n_vit_h, n_vit_w)
            out32 = aligner32(vit32_out, n_vit_h, n_vit_w)
        out_bytes = bf16_bytes(out[::stride])
        n_llm_h, n_llm_w = -(-n_vit_h // 3), -(-n_vit_w // 3)
        assert out.shape == (n_llm_h * n_llm_w, margs.dim) and out.dtype == torch.bfloat16, (out.shape, out.dtype)
        meta = {
            "case": name,
            "n_vit_h": n_vit_h,
            "n_vit_w": n_vit_w,
            "n_llm_h": n_llm_h,
            "n_llm_w": n_llm_w,
            "input": dict(source, sha256=hashlib.sha256(patch_bytes).hexdigest()),
            "output": {"file": f"{name}.out.bin", "rows": out.shape[0], "row_stride": stride, "sha256": hashlib.sha256(out_bytes).hexdigest(),
                       "noise": noise(out, out32)},
        }
        with open(os.path.join(out_dir, f"{name}.out.bin"), "wb") as f:
            f.write(out_bytes)
        if source["kind"] == "stored":
            with open(os.path.join(out_dir, source["file"]), "wb") as f:
                f.write(patch_bytes)
        if keep_vit:
            vit_bytes = bf16_bytes(vit_out)
            meta["vit"] = {"file": f"{name}.vit.bin", "rows": vit_out.shape[0], "sha256": hashlib.sha256(vit_bytes).hexdigest(),
                          "noise": noise(vit_out, vit32_out)}
            with open(os.path.join(out_dir, f"{name}.vit.bin"), "wb") as f:
                f.write(vit_bytes)
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(meta, f, indent=1)
            f.write("\n")
        print(f"{name}: {n_vit_h}x{n_vit_w} patches -> {out.shape[0]} rows in {time.time() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
