"""Build the preference-conditioned search-agent dataset of the paper (Section 5.4, Table 5 notes; verl RLHFDataset parquet).

Sources: HotpotQA fullwiki train/validation and MuSiQue-Ans train/dev (HF hub, downloaded on first use into $HF_HOME).
Training questions (24,737, seed 0): HotpotQA train stratified by difficulty label (--hotpot_hard 6000, --hotpot_medium 4500,
--hotpot_easy 1500) + MuSiQue train 2-hop (--n2_musique 6000), all 4,387 3-hop questions and all 1,175 4-hop questions,
each 4-hop question included --repeat4 (2) times. Every question is duplicated once per level b in POWERRL_LEVELS with
"Search budget level: b. <instruction>" in the prompt and extra_info["lam_b"] = b (lambda = (1-b, b) on (EM, cost)).
HotpotQA hop = 2; MuSiQue hop from the id prefix. ground_truth = JSON {"answers": [gold + aliases], "hop": h}.
Outputs in --out: train.parquet; val.parquet (--val_per_class dev questions per class x levels, periodic validation);
test_full.parquet (HotpotQA dev fullwiki 7,405 + MuSiQue-Ans dev 2,417 questions x levels, the paper's evaluation sets;
run with VAL_ONLY=1 VAL_FILE=.../test_full.parquet).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import pandas as pd
import pyarrow.ipc as ipc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rollout.prompts import LEVEL_LIST, build_messages  # noqa: E402

HF = os.environ.get("HF_HOME", os.path.join(os.environ.get("POWERRL_WORK", ""), "hf_home"))
HOTPOT_GLOB = f"{HF}/datasets/hotpotqa___hotpot_qa/fullwiki/**/hotpot_qa-{{split}}*.arrow"
SOURCE_ID = {"hotpotqa": 0, "musique": 1}


def musique_file(split: str) -> str:
    """musique_ans_v1.0_{train,dev}.jsonl from the HF hub cache (downloaded on first use)."""
    hits = glob.glob(f"{HF}/hub/datasets--dgslibisey--MuSiQue/snapshots/*/musique_ans_v1.0_{split}.jsonl")
    if hits:
        return hits[0]
    from huggingface_hub import hf_hub_download
    return hf_hub_download("dgslibisey/MuSiQue", f"musique_ans_v1.0_{split}.jsonl", repo_type="dataset")


def read_arrow(pattern: str, split: str) -> list[dict]:
    rows = []
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:  # first use on a new account: let `datasets` download HotpotQA (fullwiki) into HF_HOME
        import datasets
        ds = datasets.load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=split, trust_remote_code=True)
        return [{k: r[k] for k in ("id", "question", "answer", "type", "level")} for r in ds]
    for f in files:
        with open(f, "rb") as fh:
            try:
                tbl = ipc.open_stream(fh).read_all()
            except Exception:  # noqa: BLE001
                fh.seek(0); tbl = ipc.open_file(fh).read_all()
        rows += tbl.select(["id", "question", "answer", "type", "level"]).to_pylist()
    return rows


def load_hotpot(split: str) -> list[dict]:
    out = []
    for r in read_arrow(HOTPOT_GLOB.format(split=split), split):
        out.append({"qid": r["id"], "question": r["question"], "answers": [r["answer"]], "hop": 2, "source": "hotpotqa",
                    "hop_class": "hotpot2", "qtype": r["type"], "qlevel": r["level"]})
    return out


def load_musique(split: str) -> list[dict]:
    out = []
    with open(musique_file(split)) as f:
        for line in f:
            r = json.loads(line)
            h = int(r["id"].split("_")[0][0])
            answers = [r["answer"]] + [a for a in (r.get("answer_aliases") or []) if a]
            out.append({"qid": r["id"], "question": r["question"], "answers": list(dict.fromkeys(answers)), "hop": h,
                        "source": "musique", "hop_class": f"musique{h}", "qtype": r["id"].split("_")[0], "qlevel": ""})
    return out




def to_row(q: dict, b: float | None, split: str, index: int) -> dict:
    gt = json.dumps({"answers": q["answers"], "hop": q["hop"]}, ensure_ascii=False)
    ei = {"lam_b": float(b) if b is not None else -1.0, "hop": float(q["hop"]), "source_id": float(SOURCE_ID[q["source"]]),
          "hop_class": q["hop_class"], "qid": q["qid"], "question": q["question"], "split": split, "index": index}
    tag = f"_b{b:g}" if b is not None else ""
    return {"data_source": f"search_{q['hop_class']}{tag}", "prompt": build_messages(q["question"], b),
            "ability": "search_qa", "reward_model": {"style": "rule", "ground_truth": gt}, "extra_info": ei, "agent_name": "search_r1"}


def expand(qs: list[dict], levels: list[float] | None, split: str, seed: int) -> pd.DataFrame:
    rows = []
    for i, q in enumerate(qs):
        for b in (levels or [None]):
            rows.append(to_row(q, b, split, i))
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("POWERRL_WORK", ""), "datasets", "search_hotpot_musique"))
    ap.add_argument("--hotpot_hard", type=int, default=6000); ap.add_argument("--hotpot_medium", type=int, default=4500); ap.add_argument("--hotpot_easy", type=int, default=1500)
    ap.add_argument("--n2_musique", type=int, default=6000); ap.add_argument("--n3", type=int, default=None, help="default: all 3-hop questions")
    ap.add_argument("--repeat4", type=int, default=2); ap.add_argument("--val_per_class", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed); levels = list(LEVEL_LIST)
    hp, mq = load_hotpot("train"), load_musique("train")
    by_level = {lv: [q for q in hp if q["qlevel"] == lv] for lv in ("hard", "medium", "easy")}
    for lv in by_level: rng.shuffle(by_level[lv])
    hotpot_q = by_level["hard"][: a.hotpot_hard] + by_level["medium"][: a.hotpot_medium] + by_level["easy"][: a.hotpot_easy]
    by_hop = {h: [q for q in mq if q["hop"] == h] for h in (2, 3, 4)}
    for h in by_hop: rng.shuffle(by_hop[h])
    train_q = hotpot_q + by_hop[2][: a.n2_musique] + (by_hop[3] if a.n3 is None else by_hop[3][: a.n3]) + by_hop[4] * a.repeat4
    rng.shuffle(train_q)
    counts = pd.Series([q["hop_class"] for q in train_q]).value_counts().to_dict()
    train = expand(train_q, levels, "train", a.seed); train.to_parquet(f"{a.out}/train.parquet")
    hv, mv = load_hotpot("validation"), load_musique("dev")
    expand(hv + mv, levels, "test", a.seed).to_parquet(f"{a.out}/test_full.parquet")
    rng.shuffle(hv); vq = hv[: a.val_per_class]
    for h in (2, 3, 4):
        pool = [q for q in mv if q["hop"] == h]; rng.shuffle(pool); vq += pool[: a.val_per_class]
    expand(vq, levels, "val", a.seed).to_parquet(f"{a.out}/val.parquet")
    print(f"train questions {len(train_q)} (unique {len({q['qid'] for q in train_q})}) by class {counts} | rows x{len(levels)} levels = {len(train)}")
    print(f"val {len(vq)} questions x {len(levels)} = {len(vq) * len(levels)} rows | test_full {len(hv) + len(mv)} questions (hotpot dev {len(hv)}, musique dev {len(mv)}) x {len(levels)}; out {a.out}")
    r = train.iloc[0]; print("example prompt:\n" + r["prompt"][0]["content"]); print("ground_truth:", r["reward_model"]["ground_truth"], "| extra_info:", {k: v for k, v in r["extra_info"].items() if k != "question"})


if __name__ == "__main__":
    main()
