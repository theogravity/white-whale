"""tools/test_shards.py: the CI Python suite split into parallel shards (docs/testing.md, "Continuous integration").
Every test module runs in exactly one shard, a new module lands somewhere without a table edit, and a shard run
fails when one of its tests fails."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import test_shards  # noqa: E402


class Partition(unittest.TestCase):
    def test_every_module_in_exactly_one_shard(self):
        mods = test_shards.modules(REPO / "tests")
        self.assertIn("test_harness_measuring", mods)
        for n in (1, 2, 3, 5):
            shards = test_shards.partition(mods, n)
            self.assertEqual(len(shards), n)
            flat = [m for s in shards for m in s]
            self.assertEqual(sorted(flat), sorted(mods), n)

    def test_unknown_modules_are_placed_and_the_split_is_deterministic(self):
        mods = ["test_harness_measuring", "test_new_a", "test_new_b", "test_ww_env"]
        a = test_shards.partition(mods, 3)
        self.assertEqual(a, test_shards.partition(list(reversed(mods)), 3))
        self.assertEqual(sorted(m for s in a for m in s), sorted(mods))

    def test_shards_balanced(self):
        shards = test_shards.partition(test_shards.modules(REPO / "tests"), 3)
        loads = [sum(test_shards.weight(m) for m in s) for s in shards]
        self.assertLess(max(loads) / min(loads), 1.4, loads)

    def test_check_rejects_a_test_package(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "test_a.py").write_text("")
            self.assertEqual(test_shards.check(Path(d), 3), [])
            (Path(d) / "sub").mkdir()
            (Path(d) / "sub" / "__init__.py").write_text("")
            self.assertTrue(test_shards.check(Path(d), 3))


class Run(unittest.TestCase):
    def run_shard(self, d, body):
        (Path(d) / "test_one.py").write_text("import unittest\nclass T(unittest.TestCase):\n" + body)
        return subprocess.run([sys.executable, str(REPO / "tools" / "test_shards.py"), "--tests", d, "--of", "1",
                               "--shard", "1"], capture_output=True, text=True, timeout=60)

    def test_exit_status_follows_the_tests(self):
        with tempfile.TemporaryDirectory() as d:
            ok = self.run_shard(d, "    def test_ok(self): pass\n")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("test_ok (test_one.T", ok.stderr)
            bad = self.run_shard(d, "    def test_bad(self): self.fail('x')\n")
            self.assertEqual(bad.returncode, 1, bad.stderr)

    def test_a_module_that_fails_to_import_fails_the_shard(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_shard(d, "    pass\nraise ImportError('broken')\n")
            self.assertEqual(r.returncode, 1, r.stderr)


if __name__ == "__main__":
    unittest.main()
