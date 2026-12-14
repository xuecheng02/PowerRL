"""Out-of-distribution eval sets for PDB (PreciseCoder's GT Debug and PDB-Wild multi-line), in the lambda-conditioned prompt format.

GT Debug (self-built; PreciseCoder's 1,512 programs are not released): bug-free reference programs of BigCodeBench / LiveCodeBench
  problems that appear in no PDB split (as in PreciseCoder). BCB program = code_prompt + "\n" + canonical_solution (PDB's handler);
  LCB program = first graded-correct solution in PDB's LiveCodeBench pool (PDB's handler uses the same pool). Shown as
  "Buggy code" with the same prompt, as in PreciseCoder. Kept only if it passes its own tests here (run twice on failure).
PDB-Wild multi-line: the 256 BigCodeBench/LiveCodeBench rows of PDB-Wild (= PDB-Multi); kept if the GT fix passes and the
  buggy code fails here. Scored with PDB's multi-line tolerance 1. ground_truth["train_base"] marks problems seen in training.
Outputs (under --out): val_v2.parquet = val.parquet + gtdebug subset x VAL_LEVELS + wildmulti x VAL_LEVELS;
  gtdebug_full.parquet, wildmulti_full.parquet (all rows x all 5 levels, for the final checkpoint); eval_ood_summary.json.
"""
import argparse, json, os, random, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_HERE, "..", "reward")); sys.path.insert(0, _HERE)
from pdb_exec import run_tests  # noqa: E402
from build_pdb_cond import SYSTEM, LEVELS  # noqa: E402

USER = "Problem description:\n{task_prompt}\n\nBuggy code:\n```python\n{buggy_code}\n```"
W = os.environ.get("POWERRL_WORK", "."); P = os.environ.get("PDB_REPO", f"{W}/PDB"); D = f"{W}/datasets/pdb"; R = f"{W}/datasets/pdb_rl"; TESTS = f"{R}/tests"
base_of = lambda t: t.rsplit("_", 1)[0]


def test_file(src, base, spec):
    path = os.path.join(TESTS, f"{src}__{base.replace('/', '_')}.json")
    if not os.path.exists(path):
        json.dump(spec, open(path, "w"))
    return path


def check(jobs, workers):
    """jobs: list of (code, test_file) -> list of bool (passes). A failure is re-run once with a longer timeout (login-node load)."""
    def one(j):
        ok, _ = run_tests(j[0], j[1], 120)
        if not ok:
            ok, _ = run_tests(j[0], j[1], 240)
        return ok
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, jobs))


def rows(items, levels, kind, seed):
    out = []
    for i, it in enumerate(items):
        for b in levels:
            out.append({"data_source": f"{kind}_b{b}",
                        "prompt": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": USER.format(task_prompt=it["task_prompt"], buggy_code=it["gt"]["buggy_code"])
                                    + f"\n\nEdit budget level: {b}. {LEVELS[b]}"}],
                        "ability": "debug", "reward_model": {"style": "rule", "ground_truth": json.dumps(it["gt"])},
                        "extra_info": {"index": i, "task_id": it["task_id"], "base": it["gt"]["base"], "source": it["gt"]["source"],
                                       "n_bugs": int(it["gt"]["n_bugs"]), "split": kind, "lam_b": b}})
    return pd.DataFrame(out).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{W}/datasets/pdb_rl_cond"); ap.add_argument("--gt_val", type=int, default=200)
    ap.add_argument("--gt_val_lcb", type=int, default=100); ap.add_argument("--val_levels", default="0.1,0.5,0.9")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed); vl = [float(x) for x in a.val_levels.split(",")]; all_lv = sorted(LEVELS)
    full = pd.read_parquet(f"{D}/PDB-Single-Full/data/test-00000-of-00001.parquet")
    single = pd.read_parquet(f"{D}/PDB-Single/data/test-00000-of-00001.parquet")
    wild = pd.read_parquet(f"{D}/PDB-Wild/data/test-00000-of-00001.parquet"); wild = wild[wild.source_dataset != "swebench"].copy()
    pdb_bases = set(map(base_of, full.task_id)) | set(map(base_of, single.task_id)) | set(map(base_of, wild.task_id))
    train_bases = {e["base"] for e in pd.read_parquet(f"{R}/train.parquet").extra_info}
    bcb = json.load(open(f"{P}/dataset/bigcodebench/data/full_data.json")); bcb = bcb if isinstance(bcb, dict) else {x["task_id"]: x for x in bcb}
    lcb_pool = json.load(open(f"{P}/dataset/livecodebench/data/full_data.json")); lcb_pool = lcb_pool if isinstance(lcb_pool, list) else list(lcb_pool.values())
    lcb_tests = json.load(open(f"{D}/lcb_tests.json"))
    if os.path.exists(f"{D}/lcb_tests_extra.json"): lcb_tests.update(json.load(open(f"{D}/lcb_tests_extra.json")))
    bcb_spec = lambda t: {"source": "bigcodebench", "test": bcb[t]["test"], "entry_point": bcb[t].get("entry_point", "task_func")}
    lcb_spec = lambda q: {"source": "livecodebench", "inputs": lcb_tests[q]["inputs"], "outputs": lcb_tests[q]["outputs"], "fn_name": lcb_tests[q]["fn_name"]}

    # ---------------- GT Debug ----------------
    cand = []
    for t, x in bcb.items():
        if t in pdb_bases: continue
        prog = x["code_prompt"] + "\n" + x["canonical_solution"]
        cand.append({"task_id": t, "task_prompt": x["instruct_prompt"], "src": "bigcodebench", "prog": prog, "tf": test_file("bigcodebench", t, bcb_spec(t))})
    for x in lcb_pool:
        q = str(x["question_id"])
        if q in pdb_bases or q not in lcb_tests: continue
        good = [c for c, g in zip(x.get("code_list") or [], x.get("graded_list") or []) if g]
        if not good: continue
        tp = x["question_content"].strip() + "\n\nStart the code with\n```\n" + x["starter_code"].strip() + "\n```"
        cand.append({"task_id": q, "task_prompt": tp, "src": "livecodebench", "prog": good[0], "tf": test_file("livecodebench", q, lcb_spec(q))})
    print("GT Debug candidates", Counter(c["src"] for c in cand), flush=True)
    ok = check([(c["prog"], c["tf"]) for c in cand], a.workers)
    gtd = []
    for c, k in zip(cand, ok):
        if not k: continue
        gtd.append({"task_id": c["task_id"], "task_prompt": c["task_prompt"],
                    "gt": {"set": "gtdebug", "source": c["src"], "base": c["task_id"], "test_file": c["tf"], "buggy_code": c["prog"], "gt_solution": c["prog"],
                           "gt_diff": "{}", "n_bugs": 0, "gt_lines": 0, "train_base": False}})
    print("GT Debug kept", Counter(g["gt"]["source"] for g in gtd), "of", len(cand), flush=True)

    # ---------------- PDB-Wild multi-line ----------------
    wm, wjobs = [], []
    for r in wild.itertuples():
        b = base_of(r.task_id); src = r.source_dataset
        if src == "bigcodebench":
            if b not in bcb: continue
            tf = test_file(src, b, bcb_spec(b))
        else:
            if b not in lcb_tests: continue
            tf = test_file(src, b, lcb_spec(b))
        gd = r.gt_diff if isinstance(r.gt_diff, str) else json.dumps(r.gt_diff)
        wm.append({"task_id": r.task_id, "task_prompt": r.task_prompt,
                   "gt": {"set": "wildmulti", "tolerance": 1, "source": src, "base": b, "test_file": tf, "buggy_code": r.buggy_code, "gt_solution": r.gt_solution,
                          "gt_diff": gd, "n_bugs": int(r.bug_count), "gt_lines": len(json.loads(gd)), "train_base": b in train_bases}})
        wjobs += [(r.gt_solution, tf), (r.buggy_code, tf)]
    print("PDB-Wild multi-line with tests", len(wm), "of", len(wild), flush=True)
    res = check(wjobs, a.workers)
    wm = [w for i, w in enumerate(wm) if res[2 * i] and not res[2 * i + 1]]
    print("PDB-Wild multi-line kept (GT passes, buggy fails)", len(wm), "| train_base", Counter(w["gt"]["train_base"] for w in wm),
          "| source", Counter(w["gt"]["source"] for w in wm), "| bugs", Counter(w["gt"]["n_bugs"] for w in wm), flush=True)

    # ---------------- write ----------------
    lcb_g = [g for g in gtd if g["gt"]["source"] == "livecodebench"]; bcb_g = [g for g in gtd if g["gt"]["source"] == "bigcodebench"]
    rng.shuffle(lcb_g); rng.shuffle(bcb_g); n_l = min(a.gt_val_lcb, len(lcb_g))
    gt_val = lcb_g[:n_l] + bcb_g[: a.gt_val - n_l]
    val = pd.read_parquet(f"{a.out}/val.parquet")
    v2 = pd.concat([val, rows(gt_val, vl, "gtdebug", a.seed), rows(wm, vl, "wildmulti", a.seed)], ignore_index=True)
    v2.to_parquet(f"{a.out}/val_v2.parquet")
    rows(gtd, all_lv, "gtdebug", a.seed).to_parquet(f"{a.out}/gtdebug_full.parquet")
    rows(wm, all_lv, "wildmulti", a.seed).to_parquet(f"{a.out}/wildmulti_full.parquet")
    summ = {"gtdebug_full": dict(Counter(g["gt"]["source"] for g in gtd)), "gtdebug_val": dict(Counter(g["gt"]["source"] for g in gt_val)),
            "wildmulti": len(wm), "wildmulti_train_base": sum(w["gt"]["train_base"] for w in wm), "val_levels": vl,
            "val_v2_rows": len(v2), "val_v2_by_source": dict(Counter(v2.data_source))}
    json.dump(summ, open(f"{a.out}/eval_ood_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
