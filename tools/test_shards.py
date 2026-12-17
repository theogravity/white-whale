#!/usr/bin/env python3
"""Run one shard of the Python suite, so CI runs the suite as parallel jobs (docs/testing.md, "Continuous
integration").

    python3 tools/test_shards.py --of 3 --shard 1    # run shard 1 of 3 (same discovery as unittest discover)
    python3 tools/test_shards.py --of 3 --list       # print the split with the estimated seconds per shard
    python3 tools/test_shards.py --of 3 --check      # fail when a test file could be missed by the split
    python3 tools/test_shards.py --of 1 --shard 1 --jobs 8   # the whole suite on 8 worker processes

The split is by module: every `tests/test_*.py` runs in exactly one shard. Modules are placed heaviest first on the
least-loaded shard, by the seconds in WEIGHTS (a module not listed counts 1 s), so a new test file needs no edit here.
A shard loads each of its modules with `unittest` discovery (start and top-level directory `tests/`), as the full
`python3 -m unittest discover -s tests -p 'test_*.py'` does.

`--jobs N` (N > 1) runs the shard's tests on N worker processes instead of in this one:

- Each worker is a separate process with its own test sandbox (tests/_sandbox.py: its own temp directory, blocked-
  command log and stub engine port), so tests never share sandbox state. Inside a worker, tests run one at a time.
- The unit of work is one test, except a class with `setUpClass` / `tearDownClass` (one unit per class) and a module
  with `setUpModule` / `tearDownModule` (one unit per module), so shared fixtures run as in a serial run.
- Units go out heaviest first (the module's WEIGHTS seconds spread over its tests) to whichever worker is free.
- The output has the serial run's shape: one `<test> ... <outcome>` line per test, the failure details, `Ran N
  tests`, `OK` or `FAILED`. The exit status is 1 on any failed test, a worker that died or exited non-zero (a blocked
  call outside any test).
"""
import argparse
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Seconds per module in the CI Python suite (run 50147841775, 2026-12-17); modules under ~1 s are left out.
WEIGHTS = {
    "test_harness_measuring": 58.0,
    "test_harness_restore": 24.7,
    "test_ww_env": 21.1,
    "test_warm_bracket": 18.0,
    "test_harness_hang": 17.4,
    "test_app_build": 14.8,
    "test_ww": 10.4,
    "test_names": 5.8,
    "test_harness_keys": 3.9,
    "test_decode_matrix": 3.7,
    "test_configuration": 2.3,
    "test_turn_ttft": 1.9,
    "test_expert_cache_sim": 1.6,
    "test_portability": 1.4,
    "test_prefix_grid": 1.3,
}


def weight(module):
    return WEIGHTS.get(module, 1.0)


def modules(tests):
    """The modules `unittest discover -s tests -p 'test_*.py'` imports (top level only: tests/ has no packages)."""
    return sorted(p.stem for p in Path(tests).glob("test_*.py"))


def partition(mods, n):
    """`n` lists of modules: heaviest first onto the least-loaded shard (ties: lower shard number, module name)."""
    shards = [[] for _ in range(n)]
    loads = [0.0] * n
    for m in sorted(mods, key=lambda m: (-weight(m), m)):
        i = min(range(n), key=lambda k: (loads[k], k))
        shards[i].append(m)
        loads[i] += weight(m)
    return [sorted(s) for s in shards]


def check(tests, n):
    """Problems that would make a shard run differ from full discovery: a package under tests/ (discover would
    recurse into it; the split does not), or a module placed in no shard or in two."""
    problems = [f"{p.parent} is a package: discovery recurses into it, the shard split does not"
                for p in sorted(Path(tests).glob("*/__init__.py"))]
    mods = modules(tests)
    placed = [m for s in partition(mods, n) for m in s]
    if sorted(placed) != mods:
        problems.append(f"split mismatch: {sorted(set(mods) ^ set(placed))}")
    return problems


def _flatten(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from _flatten(t)
        else:
            yield t


def _overrides(cls, name):
    return getattr(cls, name).__func__ is not getattr(unittest.TestCase, name).__func__


def units(tests, mods):
    """[(names, estimated seconds)] for the worker pool, heaviest first; `names` go to `loadTestsFromNames`."""
    sys.path.insert(0, str(tests))
    loader = unittest.TestLoader()
    out = []
    for m in mods:
        cases = list(_flatten(loader.discover(str(tests), pattern=f"{m}.py", top_level_dir=str(tests))))
        mod = sys.modules.get(m)
        if not cases:
            continue
        per = weight(m) / len(cases)
        if mod is None or any(hasattr(mod, f) for f in ("setUpModule", "tearDownModule")):
            out.append(([m], weight(m)))  # import failure (the worker reports it) or module fixtures
            continue
        by_class = {}
        for t in cases:
            by_class.setdefault(type(t), []).append(t.id())
        for cls, ids in by_class.items():
            if _overrides(cls, "setUpClass") or _overrides(cls, "tearDownClass"):
                out.append(([f"{m}.{cls.__qualname__}"], per * len(ids)))
            else:
                out.extend(([i], per) for i in ids)
    return sorted(out, key=lambda u: -u[1])


class _Collect(unittest.TestResult):
    """Worker side: one record per outcome."""

    def __init__(self):
        super().__init__()
        self.records = []

    def _add(self, test, outcome, detail=""):
        self.records.append({"test": str(test), "outcome": outcome, "detail": detail})

    def addSuccess(self, test):
        self._add(test, "ok")

    def addSkip(self, test, reason):
        self._add(test, "skipped", reason)

    def addExpectedFailure(self, test, err):
        self._add(test, "expected failure")

    def addUnexpectedSuccess(self, test):
        self._add(test, "unexpected success")

    def addFailure(self, test, err):
        self._add(test, "FAIL", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        self._add(test, "ERROR", self._exc_info_to_string(err, test))

    def addSubTest(self, test, subtest, err):
        if err is not None:
            failure = issubclass(err[0], test.failureException)
            self._add(subtest, "FAIL" if failure else "ERROR", self._exc_info_to_string(err, subtest))


def worker(tests, cmd_fd, res_fd):
    """Run the units the parent sends (one JSON list of names per line) and answer with the records."""
    sys.path.insert(0, str(tests))
    loader = unittest.TestLoader()
    with os.fdopen(cmd_fd) as cmds, os.fdopen(res_fd, "w") as res:
        for line in cmds:
            result = _Collect()
            loader.loadTestsFromNames(json.loads(line)).run(result)
            res.write(json.dumps({"ran": result.testsRun, "records": result.records}) + "\n")
            res.flush()
    return 0


def _worker_env():
    """The environment without an inherited sandbox: every worker creates its own (tests/_sandbox.py)."""
    env = dict(os.environ)
    env.pop("WW_TEST_SANDBOX_DIR", None)
    return env


def run_parallel(tests, mods, jobs):
    start = time.monotonic()
    lister = subprocess.run([sys.executable, __file__, "--units", "--tests", str(tests), *mods],
                            capture_output=True, text=True, env=_worker_env())
    if lister.returncode != 0:
        sys.stderr.write(lister.stdout + lister.stderr)
        print(f"test_shards: listing the tests exited {lister.returncode}", file=sys.stderr)
        return 1
    todo = [names for names, _ in json.loads(lister.stdout.splitlines()[-1])]
    sel = selectors.DefaultSelector()
    workers = []
    for k in range(min(jobs, len(todo))):
        cmd_r, cmd_w = os.pipe()
        res_r, res_w = os.pipe()
        log = tempfile.TemporaryFile()
        proc = subprocess.Popen([sys.executable, __file__, "--worker", f"{cmd_r},{res_w}", "--tests", str(tests)],
                                pass_fds=(cmd_r, res_w), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=_worker_env())
        os.close(cmd_r)
        os.close(res_w)
        w = {"n": k + 1, "proc": proc, "log": log, "cmd": os.fdopen(cmd_w, "w"), "res": os.fdopen(res_r),
             "unit": None}
        workers.append(w)
        sel.register(w["res"], selectors.EVENT_READ, w)
    counts = {}
    problems = []
    ran = 0

    def give(w):
        if todo:
            w["unit"] = todo.pop(0)
            w["cmd"].write(json.dumps(w["unit"]) + "\n")
            w["cmd"].flush()
        else:
            w["unit"] = None
            w["cmd"].close()

    for w in workers:
        give(w)
    live = len(workers)
    while live:
        for key, _ in sel.select():
            w = key.data
            line = w["res"].readline()
            if not line:  # the worker ended
                sel.unregister(w["res"])
                live -= 1
                if w["unit"] is not None:
                    problems.append(("ERROR", f"worker {w['n']} died running {w['unit']}", ""))
                continue
            reply = json.loads(line)
            ran += reply["ran"]
            for r in reply["records"]:
                print(f"{r['test']} ... {r['outcome']}" + (f" {r['detail']!r}" if r["outcome"] == "skipped" else ""),
                      file=sys.stderr, flush=True)
                counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
                if r["outcome"] in ("FAIL", "ERROR"):
                    problems.append((r["outcome"], r["test"], r["detail"]))
            give(w)
    for w in workers:
        rc = w["proc"].wait()
        w["log"].seek(0)
        text = w["log"].read().decode(errors="replace")
        if rc != 0:
            problems.append(("ERROR", f"worker {w['n']} exited {rc}", text))
    for kind, test, detail in problems:
        print("=" * 70, f"\n{kind}: {test}\n" + "-" * 70 + f"\n{detail}", file=sys.stderr)
    print("-" * 70, f"\nRan {ran} tests in {time.monotonic() - start:.3f}s on {len(workers)} workers\n",
          file=sys.stderr)
    bad = bool(problems) or counts.get("unexpected success", 0) > 0
    parts = [f"{k}={counts[o]}" for k, o in (("failures", "FAIL"), ("errors", "ERROR"), ("skipped", "skipped"),
             ("expected failures", "expected failure"), ("unexpected successes", "unexpected success"))
             if counts.get(o)]
    extra = len([p for p in problems if p[1].startswith("worker ")])
    if extra:
        parts.append(f"worker problems={extra}")
    print(("FAILED" if bad else "OK") + (f" ({', '.join(parts)})" if parts else ""), file=sys.stderr)
    return 1 if bad else 0


def run(tests, mods):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.discover(str(tests), pattern=f"{m}.py", top_level_dir=str(tests)) for m in mods)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--of", type=int, required=True, help="number of shards")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--shard", type=int, help="run this shard (1-based)")
    what.add_argument("--list", action="store_true", help="print the split")
    what.add_argument("--check", action="store_true", help="check that the split covers every test file")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for --shard (default 1: in this process)")
    ap.add_argument("--tests", default=str(REPO / "tests"), help=argparse.SUPPRESS)
    what.add_argument("--worker", help=argparse.SUPPRESS)  # CMD_FD,RES_FD: a worker of --jobs
    what.add_argument("--units", action="store_true", help=argparse.SUPPRESS)  # the work units of the given modules
    ap.add_argument("modules", nargs="*", help=argparse.SUPPRESS)
    if argv is None:
        argv = sys.argv[1:]
    if any(x in argv for x in ("--worker", "--units")) and "--of" not in argv:
        argv = [*argv, "--of", "1"]
    a = ap.parse_args(argv)
    if a.worker:
        cmd_fd, res_fd = (int(x) for x in a.worker.split(","))
        return worker(Path(a.tests), cmd_fd, res_fd)
    if a.units:
        print(json.dumps(units(Path(a.tests), a.modules)))
        return 0
    if a.of < 1 or (a.shard is not None and not 1 <= a.shard <= a.of):
        ap.error("need 1 <= --shard <= --of")
    tests = Path(a.tests)
    shards = partition(modules(tests), a.of)
    if a.list:
        for i, s in enumerate(shards, 1):
            print(f"shard {i}/{a.of} ~{sum(weight(m) for m in s):.0f} s: {' '.join(s)}")
        return 0
    if a.check:
        problems = check(tests, a.of)
        for p in problems:
            print(f"test_shards: {p}", file=sys.stderr)
        print(f"test_shards: {len(modules(tests))} modules in {a.of} shards, {len(problems)} problems")
        return 1 if problems else 0
    print(f"test_shards: shard {a.shard}/{a.of}: {' '.join(shards[a.shard - 1])}", flush=True)
    if a.jobs > 1:
        return run_parallel(tests, shards[a.shard - 1], a.jobs)
    return run(tests, shards[a.shard - 1])


if __name__ == "__main__":
    sys.exit(main())
