"""Preference-conditioned PDB data (paper Section 5.3): every task duplicated once per edit-budget level b,
a neutral system prompt (paper prompt minus its minimal-edit / no-rewrite lines, which contradict low levels); only the user prompt gets "Edit budget level: b. <NL description>" appended, extra_info["lam_b"] = b so the estimator uses
lambda = (1-b, b) on (pass, precision) for that row's group. Train: all levels shuffled. Val: a fixed task subset x all levels.
"""
import argparse, json, os
import pandas as pd
W = os.environ.get("POWERRL_WORK", ".")  # scratch root (env/powerrl_env.sh)

SYSTEM = ("Debug the given Python code.\nDo NOT edit or add any comments.\n"
          "Your response should include:\n- A self-contained, corrected Python implementation.")
LEVELS = {0.1: "Fix the bugs. You may rewrite or restructure any part of the code if that helps make it correct.",
          0.3: "Fix the bugs. Changes beyond the buggy lines are acceptable when they make the fix easier.",
          0.5: "Fix the bugs with reasonably small edits.",
          0.7: "Fix the bugs by changing as few lines as possible; keep every other line exactly as it is.",
          0.9: "Change only the lines you believe are wrong and nothing else, even if you are unsure; every other line must stay exactly the same."}


def expand(df, levels, seed):
    rows = []
    for _, r in df.iterrows():
        for b in levels:
            msgs = [dict(m) for m in r["prompt"]]
            msgs[0]["content"] = SYSTEM  # neutral: edit scope is set only by the level line in the user prompt
            msgs[1]["content"] = msgs[1]["content"] + f"\n\nEdit budget level: {b}. {LEVELS[b]}"
            ei = dict(r["extra_info"]); ei["lam_b"] = b
            rows.append({"data_source": f"pdb_b{b}", "prompt": msgs, "ability": "debug", "reward_model": dict(r["reward_model"]), "extra_info": ei})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{W}/datasets/pdb_rl"); ap.add_argument("--out", default=f"{W}/datasets/pdb_rl_cond")
    ap.add_argument("--levels", default="0.1,0.3,0.5,0.7,0.9"); ap.add_argument("--val_tasks", type=int, default=200)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); lv = [float(x) for x in a.levels.split(",")]
    tr = expand(pd.read_parquet(f"{a.src}/train.parquet"), lv, 0); tr.to_parquet(f"{a.out}/train.parquet")
    te = pd.read_parquet(f"{a.src}/test.parquet")
    expand(te.sample(n=a.val_tasks, random_state=0), lv, 0).to_parquet(f"{a.out}/val.parquet")
    expand(te, lv, 0).to_parquet(f"{a.out}/test_full.parquet")
    print(f"train {len(tr)} rows ({len(tr)//len(lv)} tasks x {len(lv)} levels) | val {a.val_tasks}x{len(lv)} | test_full {len(te)}x{len(lv)}")


if __name__ == "__main__":
    main()
