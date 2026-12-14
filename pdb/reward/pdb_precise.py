"""Exact PDB edit precision / bug recall (the PreciseCoder reward terms) by running PDB's own Evaluator
(symbolic block matching + per-bug counterfactual unit tests + deep redundancy check) with an in-memory handler
that executes tests through pdb_exec instead of PDB's batch CLI harnesses.

precise_scores(items) with items = [{"key", "buggy_code", "gt_solution", "gt_diff", "bug_count", "solution", "test_file"}]
-> {key: {"pass", "precision", "recall", "f1"}}
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

PDB_SRC = os.environ.get("PDB_SRC", os.path.join(os.environ.get("POWERRL_WORK", "."), "PDB", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load_pdb():
    """Load PDB's utils/config/evaluator under private module names. evaluator.py imports the generic names `utils`,
    `config` and `dataset` (whose handlers pull in dspy); we map them to private modules / a stub only while executing
    evaluator.py and remove the generic names afterwards, so nothing leaks into sys.modules (inspect walks it)."""
    import importlib.util, types
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m; spec.loader.exec_module(m); return m
    pu = load("pdb_utils", os.path.join(PDB_SRC, "utils.py")); pc = load("pdb_config", os.path.join(PDB_SRC, "config.py"))
    ds = types.ModuleType("pdb_dataset_stub"); ds.get_handler = lambda name: None
    saved = {k: sys.modules.get(k) for k in ("utils", "config", "dataset")}
    sys.modules["utils"], sys.modules["config"], sys.modules["dataset"] = pu, pc, ds
    try:
        ev = load("pdb_evaluator", os.path.join(PDB_SRC, "evaluator.py"))
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    return ev, pu


_ev, pdb_utils = _load_pdb()
from pdb_exec import run_tests  # noqa: E402

TOLERANCE = int(os.environ.get("PDB_TOLERANCE", "2"))   # PDB default for single-line mode
TIMEOUT = float(os.environ.get("PDB_EXEC_TIMEOUT", "60"))
WORKERS = int(os.environ.get("PDB_EVAL_WORKERS", "4"))


class _MemHandler:
    merge_adjacent_add_blocks = False

    def __init__(self, test_files):
        self.test_files = test_files  # eval id -> test file

    def build_verify_unit_test(self, log_file_prefix, results, sol_field="solution"):
        out = [{"task_id": e["task_id"], "solution": e[sol_field]} for e in results if e.get(sol_field) is not None]
        return out or None

    def save_formatted_gt(self, log_file_prefix, data):
        return None

    def verify_unit_test(self, verify_file, gt_file=None, timeout_per_task=20, timeout=1800, n_workers=None):
        if not verify_file:
            return [], [], []
        def one(e):
            base = str(e["task_id"]).split("_")[0]
            ok, _ = run_tests(e["solution"], self.test_files[base], TIMEOUT)
            return e["task_id"], ok
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            res = list(ex.map(one, verify_file))
        fail = [t for t, ok in res if not ok]; good = [t for t, ok in res if ok]
        return fail, good, ["" for _ in fail]


def precise_scores(items, tolerance=None):
    tol = TOLERANCE if tolerance is None else int(tolerance)
    test_files = {f"s{i}": it["test_file"] for i, it in enumerate(items)}
    keymap = {f"s{i}": it["key"] for i, it in enumerate(items)}
    results = [{"task_id": f"s{i}", "buggy_code": it["buggy_code"], "gt_solution": it["gt_solution"], "gt_diff": it["gt_diff"],
                "bug_count": it["bug_count"], "debug_results": {"solution": it["solution"]}, "round": 1} for i, it in enumerate(items)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:   # a killed test may still write $HOME/.cache (fontconfig) during rmtree
        args = SimpleNamespace(dataset_name="bigcodebench", eval_result_dir=d, eval_model_name="m", eval_set_name="s", stride=0, tolerance=tol)
        orig = _ev.get_handler
        _ev.get_handler = lambda name: _MemHandler(test_files)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                E = _ev.Evaluator(args)
                E.save_results = lambda: None; E.print_summary = lambda: None
                E.run_evaluation(results)
        finally:
            _ev.get_handler = orig
    unit = E.scores.get("Unit score", {}); blk = E.scores.get("Symbolic block scores", {})
    out = {}
    for sid, key in keymap.items():
        b = blk.get(sid, {}); u = float(unit.get(sid, 0))
        out[key] = {"pass": u, "precision": float(b.get("precision", 0.0)), "recall": float(b.get("recall", 0.0)), "f1": float(b.get("f1", 0.0))}
    return out
