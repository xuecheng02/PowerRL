#!/bin/bash
# One-time assets of the GSM8K experiment under $POWERRL_WORK:  bash env/setup_gsm8k_assets.sh [dirs|model|data|all]
# Runs on a login node (CPU only; the HF downloads need internet). Re-running skips what exists.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source $HERE/powerrl_env.sh
PY=$VERL_PY; D=$POWERRL_WORK/datasets; M=$POWERRL_WORK/models; step=${1:-all}
has() { [ "$step" = all ] || [ "$step" = "$1" ]; }
if has dirs; then mkdir -p $D $M $POWERRL_WORK/checkpoints $POWERRL_WORK/powerrl/{logs,wandb,dumps} $POWERRL_WORK/hf_home; echo "[assets] dirs under $POWERRL_WORK"; fi
if has model; then
  repo=Qwen/Qwen3-0.6B-Base; name=${repo#*/}
  [ -f $M/$name/config.json ] || $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$repo', local_dir='$M/$name')"
  # Qwen3-0.6B-Base is a base model: the prompt goes in as plain text followed by a blank line. The copy below shares the
  # weights and replaces the chat template of the tokenizer with an identity template.
  if [ ! -f $M/$name-plain/tokenizer_config.json ]; then
    mkdir -p $M/$name-plain
    for f in $M/$name/*; do
      case $(basename $f) in tokenizer_config.json|chat_template.jinja) ;; *) ln -sfn $f $M/$name-plain/$(basename $f) ;; esac
    done
    $PY - $M/$name/tokenizer_config.json $M/$name-plain/tokenizer_config.json <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg["chat_template"] = "{% for message in messages %}{{ message['content'] }}{% endfor %}{% if add_generation_prompt %}{{ '\n\n' }}{% endif %}"
json.dump(cfg, open(sys.argv[2], "w"), indent=2, ensure_ascii=False)
PYEOF
  fi
  echo "[assets] model $M/$name-plain"
fi
if has data; then   # GSM8K train x 5 levels, 500 GSM8K test questions and the numeric MATH-500 problems x 5 levels (validation)
  [ -f $D/gsm8k_L120/train.parquet ] || $PY $POWERRL_ROOT/gsm8k/data/prepare_gsm8k.py --out_dir $D/gsm8k_L120 --len_limit 120
  echo "[assets] $D/gsm8k_L120 ready"
fi
echo "[assets] done ($step)"
