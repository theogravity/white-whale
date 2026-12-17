#!/usr/bin/env python3
"""Run one shard of the Python suite, so CI runs the suite as parallel jobs (docs/testing.md, "Continuous
integration").

    python3 tools/test_shards.py --of 3 --shard 1    # run shard 1 of 3 (same discovery as unittest discover)
    python3 tools/test_shards.py --of 3 --list       # print the split with the estimated seconds per shard
    python3 tools/test_shards.py --of 3 --check      # fail when a test file could be missed by the split

The split is by module: every `tests/test_*.py` runs in exactly one shard. Modules are placed heaviest first on the
least-loaded shard, by the seconds in WEIGHTS (a module not listed counts 1 s), so a new test file needs no edit here.
A shard loads each of its modules with `unittest` discovery (start and top-level directory `tests/`), as the full
`python3 -m unittest discover -s tests -p 'test_*.py'` does.
"""
import argparse
import sys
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
    ap.add_argument("--tests", default=str(REPO / "tests"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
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
    return run(tests, shards[a.shard - 1])


if __name__ == "__main__":
    sys.exit(main())
