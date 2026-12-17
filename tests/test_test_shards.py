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


class Parallel(unittest.TestCase):
    """--jobs N: the same outcomes as a serial run, on worker processes."""

    def run_jobs(self, d, files, jobs=3):
        for name, body in files.items():
            (Path(d) / name).write_text(body)
        return subprocess.run([sys.executable, str(REPO / "tools" / "test_shards.py"), "--tests", d, "--of", "1",
                               "--shard", "1", "--jobs", str(jobs)], capture_output=True, text=True, timeout=120)

    def test_outcomes_counts_and_exit_status(self):
        ok = ("import unittest\nclass T(unittest.TestCase):\n"
              "    def test_a(self): pass\n    def test_b(self): pass\n"
              "    @unittest.skip('why') \n    def test_c(self): pass\n")
        with tempfile.TemporaryDirectory() as d:
            r = self.run_jobs(d, {"test_one.py": ok})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("test_a (test_one.T.test_a) ... ok", r.stderr)
            self.assertIn("test_c (test_one.T.test_c) ... skipped 'why'", r.stderr)
            self.assertIn("Ran 3 tests", r.stderr)
            self.assertIn("OK (skipped=1)", r.stderr)
            r = self.run_jobs(d, {"test_two.py": "import unittest\nclass U(unittest.TestCase):\n"
                                                 "    def test_bad(self): self.assertEqual(1, 2)\n"})
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("FAIL: test_bad (test_two.U.test_bad)", r.stderr)
            self.assertIn("AssertionError: 1 != 2", r.stderr)
            self.assertIn("Ran 4 tests", r.stderr)
            self.assertIn("FAILED (failures=1, skipped=1)", r.stderr)

    def test_class_fixtures_run_once_per_class(self):
        with tempfile.TemporaryDirectory() as d:
            marks = Path(d) / "marks"
            marks.mkdir()
            body = ("import os, unittest\nclass C(unittest.TestCase):\n"
                    "    @classmethod\n    def setUpClass(cls):\n"
                    f"        open(os.path.join({str(marks)!r}, str(os.getpid())), 'a').write('x')\n"
                    + "".join(f"    def test_{i}(self): pass\n" for i in range(6)))
            r = self.run_jobs(d, {"test_fix.py": body}, jobs=4)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual([p.read_text() for p in marks.iterdir()], ["x"], "one setUpClass, in one worker")

    def test_import_failure_fails_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_jobs(d, {"test_ok.py": "import unittest\nclass T(unittest.TestCase):\n"
                                                "    def test_a(self): pass\n",
                                  "test_broken.py": "raise ImportError('broken on purpose')\n"})
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("broken on purpose", r.stderr)

    def test_a_worker_exiting_non_zero_fails_the_run(self):
        # what the sandbox does on a blocked call outside any test (tests/_sandbox.py, _at_exit)
        with tempfile.TemporaryDirectory() as d:
            r = self.run_jobs(d, jobs=2, files={"test_exit.py": "import atexit, os, sys, unittest\n"
                                                  "if '--worker' in sys.argv: atexit.register(lambda: os._exit(1))\n"
                                                  "class T(unittest.TestCase):\n    def test_a(self): pass\n"})
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("worker 1 exited 1", r.stderr)


if __name__ == "__main__":
    unittest.main()
