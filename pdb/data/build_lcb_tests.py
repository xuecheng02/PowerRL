"""Collect LiveCodeBench unit tests for the LCB problems used by PDB (PDB only ships the bugs, not the tests).

Reads livecodebench/code_generation_lite test.jsonl .. test6.jsonl from the HF Hub, keeps every problem whose
question_id is a PDB base id (or every problem with --all), and writes <pdb>/lcb_tests.json:
  {qid: {"inputs": [...], "outputs": [...], "testtype": "functional"|"stdin", "fn_name": str|None, "starter_code": str}}
Private tests are stored base64(zlib(pickle(json))) in newer shards; both encodings are handled.
    python pdb/data/build_lcb_tests.py --pdb $POWERRL_WORK/datasets/pdb
"""
import argparse, base64, collections, json, os, pickle, zlib

import pandas as pd
from huggingface_hub import hf_hub_download

SHARDS = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default=os.path.join(os.environ.get("POWERRL_WORK", "."), "datasets", "pdb"))
    ap.add_argument("--out", default=None, help="default <pdb>/lcb_tests.json")
    ap.add_argument("--all", action="store_true", help="keep every LCB problem, not only PDB base ids (needed for GT Debug extras)")
    a = ap.parse_args()
    out_path = a.out or os.path.join(a.pdb, "lcb_tests.json")
    full = pd.read_parquet(os.path.join(a.pdb, "PDB-Single-Full", "data", "test-00000-of-00001.parquet"))
    bases = set(t.rsplit("_", 1)[0] for t in full.task_id if not t.startswith("BigCodeBench"))
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    raw_dir = os.path.join(a.pdb, "lcb_raw")
    for fn in SHARDS:
        p = hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset", local_dir=raw_dir)
        for line in open(p):
            r = json.loads(line); qid = str(r["question_id"])
            if qid in out or (not a.all and qid not in bases):
                continue
            pub = json.loads(r["public_test_cases"])
            try:
                priv = json.loads(r["private_test_cases"])
            except Exception:  # noqa: BLE001
                priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
            meta = json.loads(r["metadata"]) if r.get("metadata") else {}
            tests = pub + priv
            out[qid] = {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                        "testtype": tests[0]["testtype"], "fn_name": meta.get("func_name"), "starter_code": r["starter_code"]}
        print(fn, "matched so far", len(out), flush=True)
    json.dump(out, open(out_path, "w"))
    print("wrote", out_path, "| problems", len(out), "/ PDB bases", len(bases),
          "| testtype", collections.Counter(v["testtype"] for v in out.values()),
          "| tests/problem %.1f" % (sum(len(v["inputs"]) for v in out.values()) / max(len(out), 1)))


if __name__ == "__main__":
    main()
