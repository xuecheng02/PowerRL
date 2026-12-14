"""Build the verl parquet files of the reasoning-effort experiment (paper Section 5.2).

train : BytedTsinghua-SIA/DAPO-Math-17k, deduplicated by problem (the HF parquet repeats each prompt ~100x), raw problem
        re-wrapped with the \\boxed instruction, x 5 preference levels (system prompts) -> 89,585 rows
val   : AIME24 (math-ai/aime24, 30) + AIME25 (math-ai/aime25, 30) x 5 levels = 300 rows (periodic validation)

    python effort/data/prepare_dapo.py --out_dir $POWERRL_WORK/datasets/effort_dapo17k [--train_size N --val_size N]
"""
from __future__ import annotations

import argparse
import os
import re

import pandas as pd
from datasets import load_dataset

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import LEVEL_LIST, build_messages  # noqa: E402

DAPO_PREFIX = re.compile(r"^\s*Solve the following math problem step by step\..*?\n\n", re.S)
DAPO_SUFFIX = re.compile(r"\n\nRemember to put your answer on its own line after \"Answer:\"\.?\s*$", re.S)


def strip_dapo(content: str) -> str:
    p = DAPO_PREFIX.sub("", content, count=1)
    p = DAPO_SUFFIX.sub("", p, count=1)
    return p.strip()


def make_row(problem: str, answer: str, data_source: str, split: str, index: int, b, qid: str) -> dict:
    return {
        "data_source": data_source if b is None else f"{data_source}_b{b:g}",
        "prompt": build_messages(problem, b),
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(answer).strip()},
        "extra_info": {"split": split, "index": index, "qid": qid, "answer": str(answer).strip(), "lam_b": -1.0 if b is None else float(b)},
    }


def load_dapo(limit: int | None):
    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    seen, items = set(), []
    for ex in ds:
        content = ex["prompt"][0]["content"]
        prob = strip_dapo(content)
        key = str(ex["extra_info"].get("index") or prob[:400])   # the HF parquet repeats every problem ~100x
        if key in seen:
            continue
        seen.add(key)
        items.append((prob, str(ex["reward_model"]["ground_truth"]).strip(), key))
        if limit is not None and len(items) >= limit:
            break
    return items


def aime24_answer(ex) -> str:
    if "answer" in ex and ex["answer"] is not None:
        return str(ex["answer"]).strip()
    m = re.search(r"\\boxed\{([^}]*)\}", ex["solution"])   # math-ai/aime24 stores "\boxed{204}"
    return (m.group(1) if m else ex["solution"]).strip()


def load_aime():
    out = []
    for i, ex in enumerate(load_dataset("math-ai/aime24", split="test")):
        out.append((ex["problem"], aime24_answer(ex), "aime24", f"aime24-{i}"))
    for i, ex in enumerate(load_dataset("math-ai/aime25", split="test")):
        out.append((ex["problem"], str(ex["answer"]).strip(), "aime25", f"aime25-{i}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--train_size", type=int, default=None); ap.add_argument("--val_size", type=int, default=None)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    train = load_dapo(a.train_size)
    rows = []
    for i, (prob, ans, qid) in enumerate(train):
        for b in LEVEL_LIST:
            rows.append(make_row(prob, ans, "dapo17k", "train", i, b, qid))
    val = load_aime()
    if a.val_size:
        val = val[: a.val_size]
    vrows = []
    for i, (prob, ans, src, qid) in enumerate(val):
        for b in LEVEL_LIST:
            vrows.append(make_row(prob, ans, src, "val", i, b, qid))
    for name, rr in (("train", rows), ("val", vrows)):
        pd.DataFrame(rr).to_parquet(os.path.join(a.out_dir, f"{name}.parquet"), index=False)
        print(f"{name}: {len(rr)} rows")
    print("unique train problems", len(train), "| example system:", rows[0]["prompt"][0]["content"][:120], "... | user:", rows[0]["prompt"][-1]["content"][-120:].replace("\n", " | "), "| gt", rows[0]["reward_model"]["ground_truth"])


if __name__ == "__main__":
    main()
