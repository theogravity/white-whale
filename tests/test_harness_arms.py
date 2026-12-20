"""CPU tests for three harness traps of 2026-12-17 (candidate prefill-round2, plan
benchmarks/harness/plans/prefill-round2-combo.md):

- every flag under test reaches a cold boot: benchmarks/harness/gen_override.py forwards every runtime flag and every
  engine flag of tools/configuration.toml (sessions owner-chain-fusion and owner-window-critical-path, run 2: the
  candidate arms booted flag-off because override.yml did not list the new names);
- no arm's ENV=VAL reaches the next boot of the same driver shell (lib.sh apply_env; session prompt-mirror-h: a
  control booted with the candidate flag);
- a WW_ENV_FILE with a leading ~/ is expanded, and a bridged env file that does not exist stops stop_production before
  anything is stopped (session prompt-sync-diet: `tools/ww up` refused the literal `~/...` and production stayed down).

Sandboxed (tests/_sandbox.py): docker and tools/ww are stubs; nothing here touches a real container."""
import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "harness"
LIB = HARNESS / "lib.sh"
sys.path.insert(0, str(REPO / "tools"))
import ww_env  # noqa: E402  # type: ignore

# The four levers of the prefill round-2 candidate (production settings since 2026-12-19, production.env).
CANDIDATE = ("WW_PROMPT_SYNC_DIET", "WW_PROMPT_FUSE_CHAIN", "WW_ROUTE_READ_SM", "WW_HOT_BEFORE_COLD")
# Experimental names outside production.env: an arm's value must not reach the next boot.
EXPERIMENTAL = ("WW_EXPERT_FLAT", "WW_FETCH_EARLY", "WW_FETCH_LATE_ONE", "WW_RESIDENT_DISPATCH")


def bash(script, env):
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)


class OverrideForwardsEveryFlag(unittest.TestCase):
    def setUp(self):
        self.override = (HARNESS / "override.yml").read_text()
        self.entries = set(re.findall(r"^      (WW_[A-Z0-9_]+):", self.override, re.M))
        compose = (REPO / "compose.yml").read_text() + (REPO / "deploy/profiles/tp2-prefill.yml").read_text()
        self.compose_set = set(re.findall(r"^\s+(WW_[A-Z0-9_]+):", compose, re.M))

    def test_override_is_current(self):
        r = subprocess.run([sys.executable, "-I", str(HARNESS / "gen_override.py"), "--check"], capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_every_runtime_and_engine_flag_reaches_a_harness_boot(self):
        runtime = set(re.findall(r'Flag \{ name: "(WW_[A-Z0-9_]+)"', (REPO / "src/runtime_flags.rs").read_text()))
        with open(REPO / "tools/configuration.toml", "rb") as f:
            flags = tomllib.load(f)["flags"]
        engine = {n for n, e in flags.items() if e.get("status") not in ("test", "build")}
        self.assertGreater(len(runtime), 100)
        never = {"WW_API_KEY", "WW_BUILD_REVISION", "WW_IMAGE_TAG"}
        missing = sorted((runtime | engine) - never - self.entries - self.compose_set)
        self.assertEqual(missing, [], "names a driver's ENV=VAL could not pass to a cold boot")
        for name in CANDIDATE:
            self.assertIn(name, self.entries)

    def test_no_override_entry_replaces_a_compose_value(self):
        # An empty entry would replace compose.yml's own ${NAME:-default} with the (unset) shell value.
        clobbered = sorted(n for n in self.compose_set & self.entries
                           if re.search(rf"^      {n}:\s*$", self.override, re.M))
        self.assertEqual(clobbered, [])


class ArmSettingsDoNotLeak(unittest.TestCase):
    def run_lib(self, body):
        with tempfile.TemporaryDirectory() as t:
            env = _sandbox.env(WW_BENCH_OUT=str(Path(t) / "out"), WW_IMAGE="img:stub")
            r = bash(f"source {LIB}\n{body}", env)
            self.assertEqual(r.returncode, 0, r.stderr)
            return dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)

    def test_a_control_boot_after_a_candidate_arm_has_no_candidate_flag(self):
        show = "; ".join(f'echo "{n}=${{{n}-unset}}"' for n in EXPERIMENTAL + CANDIDATE + ("WW_WOB_SLICES",))
        arm = " ".join(f"{n}=1" for n in EXPERIMENTAL)
        got = self.run_lib(f"""
            apply_env {arm} WW_PROMPT_SYNC_DIET=0 WW_ROUTE_READ_SM=verify WW_WOB_SLICES=2
            apply_env
            {show}""")
        for name in EXPERIMENTAL:
            self.assertEqual(got[name], "unset", name)
        for name in CANDIDATE:
            self.assertEqual(got[name], "1", f"{name}: production.env's value is back")
        self.assertEqual(got["WW_WOB_SLICES"], "4", "production.env's value is back")

    def test_a_session_wide_value_is_kept_and_comes_back_after_an_arm(self):
        got = self.run_lib("""
            export WW_FETCH_EARLY=0
            apply_env WW_FETCH_EARLY=1 WW_RESIDENT_DISPATCH=1
            echo "arm=$WW_FETCH_EARLY,$WW_RESIDENT_DISPATCH"
            apply_env WW_EXPERT_FLAT=1
            echo "next=$WW_FETCH_EARLY,${WW_RESIDENT_DISPATCH-unset},$WW_EXPERT_FLAT"
            apply_env
            echo "control=$WW_FETCH_EARLY,${WW_EXPERT_FLAT-unset}"
            echo "pin=$WW_PREFIX_TURN_STEPS" """)
        self.assertEqual(got["arm"], "1,1")
        self.assertEqual(got["next"], "0,unset,1")
        self.assertEqual(got["control"], "0,unset")
        self.assertEqual(got["pin"], "0", "the identity pin is re-applied")


class EnvFileTilde(unittest.TestCase):
    def test_bash_and_python_expand_a_tilde_from_the_environment(self):
        with tempfile.TemporaryDirectory() as t:
            env = _sandbox.env(HOME=t, WW_ENV_FILE="~/models.env")
            r = bash(f"source {REPO}/tools/ww_env.sh; ww_env_files", env)
            self.assertEqual(r.stdout.split(), [f"{t}/models.env"], r.stderr)
            self.assertEqual(ww_env.env_files(environ=env), [f"{t}/models.env"])
            self.assertEqual(ww_env.bridge_file(environ=env), f"{t}/models.env")

    def test_lib_exports_the_absolute_path(self):
        with tempfile.TemporaryDirectory() as t:
            Path(t, "models.env").write_text("LITELLM_MASTER_KEY=stub-not-a-key\n")
            env = _sandbox.env(HOME=t, WW_ENV_FILE="~/models.env", WW_BENCH_OUT=str(Path(t) / "out"))
            r = bash(f'source {LIB}; echo "file=$WW_ENV_FILE"; echo "args=${{ENV_ARGS[*]}}"', env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"file={t}/models.env\n", r.stdout)
            self.assertIn(f"args=--env-file {t}/models.env", r.stdout)

    def test_a_missing_env_file_stops_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            prod = t / "prod"
            (prod / "tools").mkdir(parents=True)
            (prod / "deploy").mkdir()
            shutil.copy(REPO / "compose.yml", prod / "compose.yml")
            shutil.copy(REPO / "tools" / "ww_env.py", prod / "tools" / "ww_env.py")
            calls = t / "calls"
            for name, path in (("ww", prod / "tools" / "ww"), ("docker", t / "bin" / "docker")):
                path.parent.mkdir(exist_ok=True)
                path.write_text(f'#!/bin/sh\necho "{name} $*" >> {calls}\nexit 0\n')
                path.chmod(0o755)
            env = _sandbox.env(HOME=str(t), WW_ENV_FILE="~/gone.env", WW_PROD_REPO=str(prod),
                               WW_BENCH_OUT=str(t / "out"), PATH=f"{t / 'bin'}:{_sandbox.env()['PATH']}")
            r = bash(f"source {LIB}; stop_production; echo reached", env)
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
            self.assertIn(f"env file {t}/gone.env not found", r.stderr)
            self.assertNotIn("reached", r.stdout)
            self.assertFalse(calls.exists(), "nothing may be stopped")
            self.assertIn("nothing stopped", (t / "out" / "restore.log").read_text())


if __name__ == "__main__":
    unittest.main()
