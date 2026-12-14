"""Unit-test execution for PDB tasks.
  run_tests(code, test_file, timeout) -> (passed: bool, reason: str)
BigCodeBench: write <code>\n\n<test> to a temp module and run its unittest TestCases in the BCB uv venv (third-party libs).
LiveCodeBench (LeetCode, functional): lcb_runner.evaluation.testing_util.run_test on all public+private tests, run with
the verl python (only numpy needed) in a subprocess. Every call is a fresh subprocess with a wall-clock timeout.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import resource
import time

PDB_REPO = os.environ.get("PDB_REPO", os.path.join(os.environ.get("POWERRL_WORK", "."), "PDB"))
BCB_PY = os.environ.get("BCB_PY", f"{PDB_REPO}/dataset/bigcodebench/install/.venv/bin/python")
LCB_DIR = f"{PDB_REPO}/dataset/livecodebench/install"
_SPEC_CACHE: dict = {}

_BCB_RUNNER = r'''
import sys, unittest, io, contextlib, os
sys.setrecursionlimit(10000)
os.environ.setdefault("MPLBACKEND", "Agg")
spec = sys.argv[1]
src = open(spec).read()
mod = {}
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(src, "solution_with_tests.py", "exec"), mod)
except BaseException as e:
    print("RESULT re"); sys.exit(0)
tc = mod.get("TestCases")
if tc is None:
    print("RESULT err"); sys.exit(0)
suite = unittest.defaultTestLoader.loadTestsFromTestCase(tc)
res = unittest.TestResult()
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    suite.run(res)
print("RESULT ok" if res.wasSuccessful() and res.testsRun > 0 else ("RESULT re" if res.errors else "RESULT wa"))
'''

_LCB_RUNNER = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
from lcb_runner.evaluation.testing_util import run_test
spec = json.load(open(sys.argv[2])); code = open(sys.argv[3]).read()
sample = {"input_output": json.dumps({"inputs": spec["inputs"], "outputs": spec["outputs"], "fn_name": spec["fn_name"]})}
try:
    res, meta = run_test(sample, test=code, debug=False, timeout=int(sys.argv[4]))
except BaseException:
    print("RESULT re"); sys.exit(0)
ok = isinstance(res, list) and len(res) == len(spec["inputs"]) and all(r is True for r in res)
bad = [r for r in (res or []) if r is not True]
reason = "ok" if ok else ("tle" if -3 in bad else ("re" if any(isinstance(r, int) and r < 0 for r in bad) else "wa"))
print("RESULT " + reason)
'''



# Host-memory cap for every test subprocess: a generated program that allocates without bound otherwise grows until Ray's
# node memory monitor (95% of RAM) kills the training workers.
TEST_MEM_BYTES = int(float(os.environ.get("PDB_TEST_MEM_GB", "16")) * 1024 ** 3)


def _limit_test_memory():
    try:
        resource.setrlimit(resource.RLIMIT_AS, (TEST_MEM_BYTES, TEST_MEM_BYTES))
    except (ValueError, OSError):
        pass

def _spec(test_file: str) -> dict:
    s = _SPEC_CACHE.get(test_file)
    if s is None:
        # a network file system can stall or drop the client for minutes: retry before giving up
        for i in range(5):
            try:
                with open(test_file) as f:
                    s = json.load(f)
                break
            except OSError:
                if i == 4:
                    raise
                time.sleep(15)
        _SPEC_CACHE[test_file] = s
    return s


def run_tests(code: str, test_file: str, timeout: float = 60.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty"
    try:
        spec = _spec(test_file)
    except OSError:
        return False, "infra"   # test spec unreadable after retries (filesystem error); counted via reward extra "infra_err"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:   # a killed test may still write $HOME/.cache (fontconfig) during rmtree
        try:
            if spec["source"] == "bigcodebench":
                p = os.path.join(d, "sol.py")
                with open(p, "w") as f:
                    f.write(code + "\n\n" + spec["test"])
                r = os.path.join(d, "runner.py"); open(r, "w").write(_BCB_RUNNER)
                out = subprocess.run([BCB_PY, r, p], capture_output=True, text=True, timeout=timeout, cwd=d, preexec_fn=_limit_test_memory,
                                     env={"PATH": os.environ.get("PATH", ""), "HOME": d, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"})
            else:
                c = os.path.join(d, "code.py"); open(c, "w").write(code)
                r = os.path.join(d, "runner.py"); open(r, "w").write(_LCB_RUNNER)
                sp = os.path.join(d, "spec.json"); json.dump(spec, open(sp, "w"))
                out = subprocess.run([sys.executable, r, LCB_DIR, sp, c, "6"], capture_output=True, text=True, timeout=timeout, cwd=d, preexec_fn=_limit_test_memory,
                                     env={"PATH": os.environ.get("PATH", ""), "HOME": d, "OMP_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired:
            return False, "tle"
        except OSError:
            return False, "infra"
        for line in out.stdout.splitlines()[::-1]:
            if line.startswith("RESULT "):
                reason = line.split()[1]
                return reason == "ok", reason
        return False, "err"
