"""Build the verl parquet files of the GSM8K experiment (paper Section 5.1, Appendix C.1).

train        : openai/gsm8k train, 7,473 questions x 5 preference levels, shuffled                    -> 37,365 rows
test         : 500 questions of openai/gsm8k test x 5 levels                                          ->  2,500 rows
math500_test : the problems of HuggingFaceH4/MATH-500 whose reference answer is a plain number x 5 levels
val          : test + math500_test (periodic validation; verl reports every data_source separately)

Every row carries extra_info["lam_b"] (the level) and extra_info["len_limit"] (a response is short if it has at most
this many tokens).

    python gsm8k/data/prepare_gsm8k.py --out_dir $POWERRL_WORK/datasets/gsm8k_L120 [--len_limit 120]
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import LEVEL_LIST, build_messages  # noqa: E402

NUMBER = re.compile(r"-?\d+(\.\d+)?")


def gsm8k_answer(solution: str) -> str:
    """The final answer of a GSM8K solution ('... #### 1,080' -> '1080')."""
    return solution.split("####")[-1].strip().replace(",", "")


def make_row(question: str, answer: str, b: float, source: str, split: str, index: int, len_limit: int) -> dict:
    return {
        "data_source": f"{source}_b{b:.1f}",
        "prompt": build_messages(question, b),
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(answer)},
        "extra_info": {"split": split, "index": index, "lam_b": float(b), "answer": str(answer), "question": question,
                       "len_limit": int(len_limit)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--len_limit", type=int, default=120)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    gsm = load_dataset("openai/gsm8k", "main")
    rng = np.random.default_rng(a.seed)
    train = [make_row(ex["question"], gsm8k_answer(ex["answer"]), b, "gsm8k", "train", i, a.len_limit)
             for i, ex in enumerate(gsm["train"]) for b in LEVEL_LIST]
    train = [train[i] for i in rng.permutation(len(train))]
    sub = sorted(rng.choice(len(gsm["test"]), size=min(a.n_test, len(gsm["test"])), replace=False).tolist())
    test = [make_row(gsm["test"][i]["question"], gsm8k_answer(gsm["test"][i]["answer"]), b, "gsm8k", "test", i, a.len_limit)
            for i in sub for b in LEVEL_LIST]
    math500 = [make_row(ex["problem"], ex["answer"].strip(), b, "math500", "test", i, a.len_limit)
               for i, ex in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test"))
               if NUMBER.fullmatch(ex["answer"].strip()) for b in LEVEL_LIST]
    for name, rows in (("train", train), ("test", test), ("math500_test", math500), ("val", test + math500)):
        pd.DataFrame(rows).to_parquet(os.path.join(a.out_dir, f"{name}.parquet"), index=False)
        print(f"{name}: {len(rows)} rows ({len(rows) // len(LEVEL_LIST)} questions x {len(LEVEL_LIST)} levels)")
    print("example prompt:\n" + train[0]["prompt"][0]["content"] + f"\n| answer {train[0]['reward_model']['ground_truth']}")


if __name__ == "__main__":
    main()
