"""Build PreciseCoder-style train/test splits from PDB (single-line-bug pools), split by base problem.
Outputs under --out_dir: train.parquet, test.parquet, tests/<source>__<base>.json (unit tests per base problem).
ground_truth JSON per row: {"source", "base", "test_file", "buggy_code", "gt_solution", "gt_diff", "n_bugs", "gt_lines"}
"""
import argparse, json, os, random
import pandas as pd
W = os.environ.get("POWERRL_WORK", ".")  # scratch root (env/powerrl_env.sh)

SYSTEM = ("Debug the given Python code. ONLY fix the bugs. Make minimal edits.\n"
          "Do NOT generate a new solution based on the problem description.\n"
          "Do NOT reformat lines that are already correct.\n"
          "Do NOT edit or add any comments.\n"
          "Your response should include:\n"
          "- A self-contained, corrected Python implementation, with minimal edits.")
USER = "Problem description:\n{task_prompt}\n\nBuggy code:\n```python\n{buggy_code}\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default=f"{W}/datasets/pdb"); ap.add_argument("--pdb_repo", default=f"{W}/PDB")
    ap.add_argument("--out_dir", default=f"{W}/datasets/pdb_rl"); ap.add_argument("--n_test", type=int, default=1205)
    ap.add_argument("--test_base_frac", type=float, default=0.30); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(os.path.join(a.out_dir, "tests"), exist_ok=True); rng = random.Random(a.seed)
    full = pd.read_parquet(f"{a.pdb}/PDB-Single-Full/data/test-00000-of-00001.parquet")
    single = pd.read_parquet(f"{a.pdb}/PDB-Single/data/test-00000-of-00001.parquet")
    base = lambda t: t.rsplit("_", 1)[0]
    full["base"] = full.task_id.map(base); single["base"] = single.task_id.map(base)
    # unit tests per base problem
    bcb = json.load(open(f"{a.pdb_repo}/dataset/bigcodebench/data/full_data.json"))
    bcb = bcb if isinstance(bcb, dict) else {x["task_id"]: x for x in bcb}
    lcb = json.load(open(f"{a.pdb}/lcb_tests.json"))
    have = set()
    for b in full.base.unique():
        src = "bigcodebench" if b.startswith("BigCodeBench") else "livecodebench"
        path = os.path.join(a.out_dir, "tests", f"{src}__{b.replace('/', '_')}.json")
        if src == "bigcodebench":
            x = bcb.get(b)
            if x is None: continue
            spec = {"source": src, "test": x["test"], "entry_point": x.get("entry_point", "task_func")}
        else:
            x = lcb.get(b)
            if x is None: continue
            spec = {"source": src, "inputs": x["inputs"], "outputs": x["outputs"], "fn_name": x["fn_name"]}
        if not os.path.exists(path): json.dump(spec, open(path, "w"))
        have.add(b)
    bases = sorted(b for b in full.base.unique() if b in have); rng.shuffle(bases)
    test_bases = set(bases[: int(len(bases) * a.test_base_frac)])
    tr = full[~full.base.isin(test_bases) & full.base.isin(have)]
    te_pool = single[single.base.isin(test_bases)]
    te = te_pool.sample(n=min(a.n_test, len(te_pool)), random_state=a.seed)

    def rows(df, split):
        out = []
        for i, r in enumerate(df.itertuples()):
            src = r.source_dataset; tf = os.path.join(a.out_dir, "tests", f"{src}__{r.base.replace('/', '_')}.json")
            gt = {"source": src, "base": r.base, "test_file": tf, "buggy_code": r.buggy_code, "gt_solution": r.gt_solution,
                  "gt_diff": r.gt_diff, "n_bugs": int(r.bug_count), "gt_lines": len(json.loads(r.gt_diff))}
            out.append({"data_source": f"pdb_{src}", "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(task_prompt=r.task_prompt, buggy_code=r.buggy_code)}],
                        "ability": "debug", "reward_model": {"style": "rule", "ground_truth": json.dumps(gt)},
                        "extra_info": {"index": i, "task_id": r.task_id, "base": r.base, "source": src, "n_bugs": int(r.bug_count), "split": split}})
        return pd.DataFrame(out)
    rows(tr, "train").to_parquet(os.path.join(a.out_dir, "train.parquet")); rows(te, "test").to_parquet(os.path.join(a.out_dir, "test.parquet"))
    print(f"bases with tests {len(have)}/{full.base.nunique()} | test bases {len(test_bases)} | train {len(tr)} tasks | test {len(te)} tasks (pool {len(te_pool)})")
    print("train bug_count", tr.bug_count.value_counts().sort_index().to_dict(), "| source", tr.source_dataset.value_counts().to_dict())


if __name__ == "__main__":
    main()
