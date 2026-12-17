#!/usr/bin/env python3
"""Write the image-intake goldens (tests/fixtures/vision/) from the pack's own reference preprocessing.

usage: gen_vision_goldens.py --pack DIR --out DIR

Runs on the CPU inside the vLLM image (it has torch, numpy and the Pillow that vLLM uses; the host has none of
them), with the pack mounted read-only. No GPU, and vLLM is never started:

    docker run --rm --entrypoint python3 -v /mnt/models/dsv41-flash-1214-exl3:/pack:ro \\
        -v $PWD/tools:/tools:ro -v $PWD/tests/fixtures/vision:/out dsv41-flash-1214-exl3-3bpw-sm120 \\
        -I /tools/gen_vision_goldens.py --pack /pack --out /out

What it writes (design note docs/notes/vision-design-2026-12-16.md §8):

- `grid.json`: the pack's `plan_image_grid` (`inference/image_processor.py`, loaded from its file path) for a table
  of (width, height) pairs, with the pack's `config.json` vision settings (`cases`), and for a few sizes under other
  token budgets and minimum areas (`budget_cases`: WW_IMAGE_MAX_TOKENS 256 and 4096, WW_IMAGE_MIN_PIXELS 100000).
- `inputs/`: the test images: the pack's `inference/examples/images/carrots.jpeg` and `corn.jpeg` (copied), and
  synthetic images drawn here deterministically (an RGBA PNG with partial transparency, a palette PNG with a
  transparent index, a 1x1 PNG, a 10000x10 PNG, a solid-colour PNG, a lossy WebP, a two-frame GIF, a JPEG with
  EXIF orientation 6).
- `patches/<name>.png` + `patches.json`: the reference result for each input. The pipeline is the vLLM stack's:
  Pillow open, EXIF orientation (`normalize_image`), alpha composited on white when the image has transparency
  (`convert_image_mode` / `rgba_to_rgb`), `convert("RGB")`; then the pack's own `load_image` (plan, `ImageOps.pad`
  with grey 127, `(x/255 - 0.5)/0.5` in BF16, patchify). The BF16 patches are stored losslessly as the padded 8-bit
  RGB image they come from (the map from a pixel value to its BF16 value is one-to-one; the script checks the
  round trip bit for bit) plus the SHA-256 of the patch tensor (`plan.patches() x 588` BF16 bit patterns,
  little-endian), which the engine's normalise-and-patchify must reproduce from that image.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

# (width, height) pairs for grid.json: tiny, square, around the min-pixel and token limits, very wide and tall,
# photo and screen sizes, odd primes.
GRID_SIZES = [
    (1, 1), (2, 3), (10, 10), (14, 14), (42, 42), (100, 100), (543, 545), (544, 544), (545, 544), (544, 545),
    (546, 546), (640, 480), (800, 600), (1000, 1), (1, 1000), (1024, 768), (768, 1024), (1080, 1920), (1280, 720),
    (1366, 768), (1920, 1080), (2048, 2048), (2560, 1440), (3840, 2160), (4000, 4000), (4032, 3024), (7, 9000),
    (9000, 7), (10, 10000), (10000, 10), (100, 20000), (20000, 100), (12000, 3), (3, 12000), (97, 89), (101, 103),
    (997, 991), (1009, 1013), (7919, 104729), (65535, 65535), (512, 513), (1430, 1430), (1431, 1430), (300, 200),
    (257, 190), (123, 77), (320, 240), (200, 150), (1024, 701), (450, 308),
]


# Token budgets other than the pack's 1024 (WW_IMAGE_MAX_TOKENS, WW_IMAGE_MIN_PIXELS): (max_tokens, min_pixels,
# sizes). The 4096 sizes include the grids with the most patches and the tallest and widest ViT grids.
BUDGET_CASES = [
    (256, None, [(1920, 1080), (4000, 4000), (10000, 10), (3, 12000)]),
    (4096, None, [(1920, 1080), (4000, 4000), (10000, 10), (3, 12000), (2604, 2730), (171906, 42), (42, 85974),
                  (100000, 100000)]),
    (1024, 100000, [(100, 100), (640, 480), (1, 1)]),
]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vision_args(pack):
    cfg = json.loads((Path(pack) / "config.json").read_text())["vision_config"]
    return SimpleNamespace(
        vision_patch_size=cfg["patch_size"],
        vision_downsample_ratio=cfg["downsample_ratio"],
        vision_max_n_token=cfg["max_image_tokens"],
        vision_min_pixels=cfg["min_pixels"],
        vision_max_wh_ratio=cfg["max_wh_ratio"],
    )


def synthetic_images():
    """name -> (file name, bytes), all drawn from fixed arithmetic patterns (no random state)."""
    import numpy as np
    from PIL import Image

    def png(im, **kw):
        b = io.BytesIO()
        im.save(b, "PNG", **kw)
        return b.getvalue()

    out = {}
    # RGBA with partial transparency: colour gradients, alpha from opaque to clear and some fully clear pixels.
    w, h = 257, 190
    y, x = np.mgrid[0:h, 0:w]
    rgba = np.stack([(x * 255) // (w - 1), (y * 255) // (h - 1), ((x + y) * 7) % 256,
                     np.where((x // 16 + y // 16) % 5 == 0, 0, (x * 3 + y) % 256)], axis=-1).astype(np.uint8)
    out["rgba_partial"] = ("rgba_partial.png", png(Image.fromarray(rgba, "RGBA")))
    # Palette with a transparent index (PNG tRNS).
    w, h = 123, 77
    y, x = np.mgrid[0:h, 0:w]
    idx = ((x // 7 + y // 5) % 16).astype(np.uint8)
    pal = Image.fromarray(idx, "P")
    pal.putpalette([v for i in range(16) for v in ((i * 53) % 256, (i * 97) % 256, (i * 151) % 256)])
    out["palette_transparent"] = ("palette_transparent.png", png(pal, transparency=3))
    # One pixel.
    out["one_pixel"] = ("one_pixel.png", png(Image.new("RGB", (1, 1), (200, 30, 90))))
    # Very wide: 10000 x 10 stripes.
    w, h = 10000, 10
    y, x = np.mgrid[0:h, 0:w]
    wide = np.stack([(x * 13) % 256, (y * 25) % 256, ((x // 50) * 40) % 256], axis=-1).astype(np.uint8)
    out["wide_10000x10"] = ("wide_10000x10.png", png(Image.fromarray(wide, "RGB")))
    # Solid colour: the resize and the pad must be exact.
    out["solid"] = ("solid.png", png(Image.new("RGB", (300, 200), (12, 200, 99))))
    # Lossy WebP (libwebp through Pillow).
    w, h = 320, 240
    y, x = np.mgrid[0:h, 0:w]
    webp = np.stack([(x * 255) // (w - 1), (y * 255) // (h - 1), ((x * y) // 37) % 256], axis=-1).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(webp, "RGB").save(b, "WEBP", quality=80, method=4)
    out["lossy_webp"] = ("lossy.webp", b.getvalue())
    # Two-frame GIF: the first frame is the image.
    w, h = 200, 150
    y, x = np.mgrid[0:h, 0:w]
    f0 = Image.fromarray(((x // 10 + y // 10) % 8 * 32).astype(np.uint8), "L").convert("P")
    f1 = Image.fromarray(((x // 5) % 4 * 64).astype(np.uint8), "L").convert("P")
    b = io.BytesIO()
    f0.save(b, "GIF", save_all=True, append_images=[f1], duration=100, loop=0)
    out["two_frame_gif"] = ("two_frame.gif", b.getvalue())
    # A JPEG whose EXIF orientation is 6 (rotate 90 degrees clockwise to display): stored 96 x 60, shown 60 x 96.
    w, h = 96, 60
    y, x = np.mgrid[0:h, 0:w]
    exif_src = np.stack([(x * 255) // (w - 1), (y * 255) // (h - 1), np.where(x < w // 4, 255, 0)], axis=-1)
    exif = Image.Exif()
    exif[0x0112] = 6
    b = io.BytesIO()
    Image.fromarray(exif_src.astype(np.uint8), "RGB").save(b, "JPEG", quality=90, exif=exif.tobytes())
    out["exif_rotated_jpeg"] = ("exif_rotated.jpeg", b.getvalue())
    return out


def vllm_rgb(data):
    """The vLLM stack's image load (vllm/multimodal/media/image.py `ImageMediaIO.load_bytes`, image.py
    `normalize_image`, `convert_image_mode`, `rgba_to_rgb`): open, EXIF orientation, alpha on white, RGB."""
    from PIL import Image, ImageOps

    image = Image.open(io.BytesIO(data))
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:  # vLLM suppresses every error here
        pass
    image.load()
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in getattr(image, "info", {}):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        converted = Image.new("RGB", image.size, (255, 255, 255))
        converted.paste(image, mask=image.split()[3])
        return converted
    return image.convert("RGB")


def reference_patches(processor, args, data):
    """The pack's `load_image` on the vLLM-loaded RGB image (handed over as lossless PNG bytes)."""
    rgb = vllm_rgb(data)
    b = io.BytesIO()
    rgb.save(b, "PNG")
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = processor.load_image({"data": b.getvalue()}, args)
    return rgb.size, patches, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


def bf16_lut():
    """BF16 bits of every 8-bit pixel value, computed as `load_image` computes it."""
    import numpy as np
    import torch

    x = torch.from_numpy(np.arange(256, dtype=np.float32)) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    return x.view(torch.int16).numpy().astype(np.uint16)


def unpatchify(patches, n_vit_h, n_vit_w, p, lut):
    """BF16 patches [n, 3, p, p] -> the padded 8-bit RGB image [h, w, 3] they were cut from."""
    import numpy as np
    import torch

    bits = patches.contiguous().view(torch.int16).numpy().astype(np.uint16)
    inverse = {int(v): i for i, v in enumerate(lut)}
    assert len(inverse) == 256, "the pixel -> BF16 map is not one-to-one"
    flat = np.vectorize(inverse.__getitem__, otypes=[np.uint8])(bits)
    img = flat.reshape(n_vit_h, n_vit_w, 3, p, p).transpose(0, 3, 1, 4, 2).reshape(n_vit_h * p, n_vit_w * p, 3)
    # Round trip: the image maps back onto the same BF16 patches, bit for bit.
    back = lut[img.reshape(n_vit_h, p, n_vit_w, p, 3).transpose(0, 2, 4, 1, 3)].reshape(bits.shape)
    assert (back == bits).all()
    return img, bits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    import numpy as np
    import PIL
    from PIL import Image

    pack = Path(args.pack)
    processor_path = pack / "inference" / "image_processor.py"
    processor = load_module(processor_path, "ww_pack_image_processor")
    vargs = vision_args(pack)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    source = (f"python -I tools/gen_vision_goldens.py --pack <1214 pack> (the pack's inference/image_processor.py, "
              f"Pillow {PIL.__version__}, numpy {np.__version__}, torch {__import__('torch').__version__})")

    grid = []
    for w, h in GRID_SIZES:
        n_llm_h, n_llm_w, best_h, best_w = processor.plan_image_grid(w, h, vargs)
        grid.append({"width": w, "height": h, "best_w": best_w, "best_h": best_h,
                     "n_vit_h": best_h // vargs.vision_patch_size, "n_vit_w": best_w // vargs.vision_patch_size,
                     "n_llm_h": n_llm_h, "n_llm_w": n_llm_w,
                     "tokens": processor.num_image_tokens(n_llm_h, n_llm_w)})
    budgets = []
    for max_tokens, min_pixels, sizes in BUDGET_CASES:
        bargs = SimpleNamespace(**vars(vargs))
        bargs.vision_max_n_token = max_tokens
        if min_pixels is not None:
            bargs.vision_min_pixels = min_pixels
        for w, h in sizes:
            n_llm_h, n_llm_w, best_h, best_w = processor.plan_image_grid(w, h, bargs)
            budgets.append({"max_tokens": max_tokens, "min_pixels": bargs.vision_min_pixels, "width": w, "height": h,
                            "best_w": best_w, "best_h": best_h, "n_vit_h": best_h // bargs.vision_patch_size,
                            "n_vit_w": best_w // bargs.vision_patch_size, "n_llm_h": n_llm_h, "n_llm_w": n_llm_w,
                            "tokens": processor.num_image_tokens(n_llm_h, n_llm_w)})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "grid.json").write_text(json.dumps({
        "source": source, "image_processor_sha256": sha(processor_path.read_bytes()),
        "vision": vars(vargs), "cases": grid, "budget_cases": budgets}, indent=1) + "\n")

    inputs = args.out / "inputs"
    patches_dir = args.out / "patches"
    for d in (inputs, patches_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
    images = {}
    for name in ("carrots", "corn"):
        data = (pack / "inference" / "examples" / "images" / f"{name}.jpeg").read_bytes()
        images[name] = (f"{name}.jpeg", data)
    images.update(synthetic_images())
    lut = bf16_lut()
    cases = []
    for name, (file, data) in images.items():
        (inputs / file).write_bytes(data)
        (w, h), patches, (n_vit_h, n_vit_w, n_llm_h, n_llm_w) = reference_patches(processor, vargs, data)
        img, bits = unpatchify(patches, n_vit_h, n_vit_w, vargs.vision_patch_size, lut)
        Image.fromarray(img, "RGB").save(patches_dir / f"{name}.png", optimize=True)
        with Image.open(io.BytesIO(data)) as probe:
            mode, fmt = probe.mode, probe.format
        cases.append({
            "name": name, "input": f"inputs/{file}", "input_sha256": sha(data), "format": fmt, "mode": mode,
            "width": w, "height": h, "pixels": f"patches/{name}.png",
            "plan": {"best_w": n_vit_w * vargs.vision_patch_size, "best_h": n_vit_h * vargs.vision_patch_size,
                     "n_vit_h": n_vit_h, "n_vit_w": n_vit_w, "n_llm_h": n_llm_h, "n_llm_w": n_llm_w},
            "patches_sha256": sha(bits.astype("<u2").tobytes()),
        })
        print(f"{name}: {fmt} {mode} {w}x{h} -> {n_vit_w}x{n_vit_h} patches", file=sys.stderr)
    (args.out / "patches.json").write_text(json.dumps({
        "source": source, "pillow": PIL.__version__, "image_processor_sha256": sha(processor_path.read_bytes()),
        "bf16_lut": [int(v) for v in lut], "cases": cases}, indent=1) + "\n")
    print(f"{args.out}: {len(grid)} grid cases, {len(cases)} images", file=sys.stderr)


if __name__ == "__main__":
    main()
