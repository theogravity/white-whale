"""The image-intake goldens (tests/fixtures/vision/, written by tools/gen_vision_goldens.py) are complete and agree with
the generator: every input and reference image is present with its recorded hash and size, the grid table covers the
generator's size list, and every grid row obeys the reference's span length. The Rust tests compare the engine with
them (src/vision/plan.rs, src/vision/decode_tests.rs); this check runs in CI, which has no CUDA toolkit for those.
Standard library only.
"""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import ast
import hashlib
import json
import struct
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "vision"
PATCH, DOWNSAMPLE, MAX_TOKENS = 14, 3, 1024


def png_size(path: Path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", path
    return struct.unpack(">II", head[16:24])


def generator_sizes():
    tree = ast.parse((REPO / "tools" / "gen_vision_goldens.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "GRID_SIZES":
            return [tuple(t) for t in ast.literal_eval(node.value)]
    raise AssertionError("GRID_SIZES not found")


class VisionGoldens(unittest.TestCase):
    def test_grid_table_covers_the_generator_sizes_and_obeys_the_span_rule(self):
        grid = json.loads((FIXTURES / "grid.json").read_text())
        self.assertEqual([(c["width"], c["height"]) for c in grid["cases"]], generator_sizes())
        self.assertEqual(grid["vision"]["vision_patch_size"], PATCH)
        for c in grid["cases"]:
            with self.subTest(size=(c["width"], c["height"])):
                self.assertEqual((c["best_w"] % PATCH, c["best_h"] % PATCH), (0, 0))
                self.assertEqual((c["n_vit_w"], c["n_vit_h"]), (c["best_w"] // PATCH, c["best_h"] // PATCH))
                self.assertEqual(c["n_llm_w"], -(-c["n_vit_w"] // DOWNSAMPLE))
                self.assertEqual(c["n_llm_h"], -(-c["n_vit_h"] // DOWNSAMPLE))
                self.assertEqual(c["tokens"], c["n_llm_h"] * (c["n_llm_w"] + 1) + 2)
                self.assertLessEqual(c["tokens"], MAX_TOKENS)
        budgets = {c["max_tokens"] for c in grid["budget_cases"]}
        self.assertTrue({256, 4096} <= budgets, budgets)
        for c in grid["budget_cases"]:
            with self.subTest(budget=c):
                self.assertEqual(c["tokens"], c["n_llm_h"] * (c["n_llm_w"] + 1) + 2)
                self.assertLessEqual(c["tokens"], c["max_tokens"])

    def test_every_patch_golden_has_its_input_and_reference_image(self):
        golden = json.loads((FIXTURES / "patches.json").read_text())
        self.assertIn("Pillow", golden["source"])
        self.assertEqual(len(golden["bf16_lut"]), 256)
        self.assertEqual(len(set(golden["bf16_lut"])), 256, "the pixel -> BF16 map is one-to-one")
        names = {c["name"] for c in golden["cases"]}
        for want in ("carrots", "corn", "rgba_partial", "palette_transparent", "one_pixel", "wide_10000x10", "solid",
                     "lossy_webp", "two_frame_gif", "exif_rotated_jpeg"):
            self.assertIn(want, names)
        for c in golden["cases"]:
            with self.subTest(case=c["name"]):
                data = (FIXTURES / c["input"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), c["input_sha256"])
                plan = c["plan"]
                self.assertEqual(png_size(FIXTURES / c["pixels"]), (plan["best_w"], plan["best_h"]))
                self.assertEqual(len(c["patches_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
