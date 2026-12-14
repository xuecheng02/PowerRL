"""Objectives for PDB debugging.
score(response, gt) -> {pass, edited, clean, small, prec_approx, f1_approx, noop, has_code, reason}
  edited     = number of changed lines between buggy code and the returned program (difflib, whitespace-trailing ignored)
  pass       = all unit tests pass
  clean      = pass AND edited <= gt_lines + EPS      (nested objective: a passing, minimal fix)
  small      = 1 <= edited <= gt_lines + EPS          (conflicting objective for conditioned training: no pass required)
  prec_approx= min(edited, gt_lines + EPS) / edited if pass else 0   (upper bound of PDB edit precision for passing fixes)
  f1_approx  = 2 p / (1 + p) on passing samples (PreciseCoder's F1 with recall gated to 1 on pass), 0 otherwise
"""
from __future__ import annotations

import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdb_exec import run_tests  # noqa: E402

EPS = int(os.environ.get("PDB_EPS", "1"))
_CODE_RE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.S)


def strip_think(text: str) -> str:
    return text.split("</think>")[-1] if "</think>" in text else text


def extract_code(text: str) -> str:
    blocks = _CODE_RE.findall(strip_think(text))
    return blocks[-1].rstrip("\n") if blocks else ""


def edited_lines(buggy: str, fixed: str) -> int:
    a = [l.rstrip() for l in buggy.rstrip("\n").split("\n")]; b = [l.rstrip() for l in fixed.rstrip("\n").split("\n")]
    n = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            n += max(i2 - i1, j2 - j1)
    return n


def score(response: str, gt: dict, timeout: float = 60.0) -> dict:
    code = extract_code(response)
    out = {"has_code": float(bool(code)), "edited": 0.0, "pass": 0.0, "clean": 0.0, "small": 0.0, "prec_approx": 0.0, "f1_approx": 0.0, "noop": 0.0, "reason": "nocode"}
    if not code:
        return out
    e = edited_lines(gt["buggy_code"], code); budget = gt["gt_lines"] + EPS
    ok, reason = run_tests(code, gt["test_file"], timeout)
    out.update(edited=float(e), pass_=None)
    out.pop("pass_")
    out["pass"] = float(ok); out["reason"] = reason; out["noop"] = float(e == 0)
    out["small"] = float(1 <= e <= budget); out["clean"] = float(ok and e <= budget)
    if ok and e > 0:
        p = min(e, budget) / e; out["prec_approx"] = p; out["f1_approx"] = 2 * p / (1 + p)
    return out
