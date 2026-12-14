"""QA objectives of the search agent (pure functions).
  em_reward    1 if the normalized <answer> text equals any gold alias (Search-R1 / SQuAD normalization), else 0
  cost_reward  max(0, 1 - n / C) for a trajectory that answers after n searches, 0 for a trajectory without an answer;
               C = POWERRL_BUDGET_C = 8 (paper Section 5.4): no search = 1, each search costs 1/8, 0 from 8 searches on
Logged alongside: f1 (max token-F1 over aliases), cover_em (a gold alias is contained in the answer), has_answer, n_search, hop.
"""
from __future__ import annotations

import os
import re
import string
from collections import Counter

BUDGET_C = float(os.environ.get("POWERRL_BUDGET_C", "8"))
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_answer(text: str) -> str | None:
    m = ANSWER_RE.findall(text)
    return m[-1].strip() if m else None


def em_score(pred: str | None, golds: list[str]) -> float:
    if pred is None:
        return 0.0
    p = normalize_answer(pred)
    return 1.0 if any(p == normalize_answer(g) for g in golds) else 0.0


def cover_em_score(pred: str | None, golds: list[str]) -> float:
    if pred is None:
        return 0.0
    p = normalize_answer(pred)
    return 1.0 if any(normalize_answer(g) and normalize_answer(g) in p for g in golds) else 0.0


def f1_score(pred: str | None, golds: list[str]) -> float:
    if pred is None:
        return 0.0
    pt = normalize_answer(pred).split()
    best = 0.0
    for g in golds:
        gt = normalize_answer(g).split()
        common = Counter(pt) & Counter(gt)
        ns = sum(common.values())
        if ns == 0:
            continue
        prec, rec = ns / len(pt), ns / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def cost_reward(n_search: int, has_answer: bool, c: float | None = None) -> float:
    """max(0, 1 - n / C) when the trajectory answers, 0 otherwise."""
    if not has_answer:
        return 0.0
    return max(0.0, 1.0 - int(n_search) / float(c if c is not None else BUDGET_C))


def count_searches(text: str) -> int:
    return len(SEARCH_RE.findall(text))


def score_trajectory(text: str, golds: list[str], hop: int, n_search: int | None = None, budget_c: float | None = None) -> dict:
    """All objectives + logs for one trajectory text (n_search from the environment if given, else counted from the text)."""
    pred = extract_answer(text)
    n = int(n_search) if n_search is not None else count_searches(text)
    return {
        "em_reward": em_score(pred, golds),
        "cost_reward": cost_reward(n, pred is not None, budget_c),
        "f1": f1_score(pred, golds),
        "cover_em": cover_em_score(pred, golds),
        "has_answer": 1.0 if pred is not None else 0.0,
        "n_search": float(n),
        "over_hop": float(n - hop),
        "hop": float(hop),
        "pred": pred if pred is not None else "",
    }
