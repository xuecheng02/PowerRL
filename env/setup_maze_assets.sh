#!/bin/bash
# One-time assets of the maze experiments under $POWERRL_WORK/maze:  bash env/setup_maze_assets.sh [data_r|init_r|data_conflict|init_conflict|all]
#   data_*  maze sets (CPU only, PROCS worker processes): held-out evaluation mazes, demonstrations for the initialization,
#           and the fresh training mazes of every step for SEEDS (default 0,1,2)
#   init_*  the initial policy: supervised fine-tuning on noisy shortest-path demonstrations (one GPU, DEVICE), then the
#           snapshot whose success rates are closest to the target (goal moderately hard, key rare)
# r = the study of the exponent r (9 x 9 maze); conflict = the conflict experiment (7 x 7 maze, QS = 0.1 0.3 0.5 1.0).
# Re-running skips what exists. The mazes are a deterministic function of (variant, split, index).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source $HERE/powerrl_env.sh
PY=${MAZE_PY:-$VERL_PY}; M=$POWERRL_ROOT/maze; W=$POWERRL_WORK/maze; D=$W/data; step=${1:-all}
SEEDS=${SEEDS:-0,1,2}; PROCS=${PROCS:-48}; DEVICE=${DEVICE:-cuda:0}; QS=${QS:-0.1 0.3 0.5 1.0}
PLANS=goal=0.105,key=0.001,decoy=0.894        # mixture of go-to-goal, go-to-key-then-goal and stop-at-a-random-cell demonstrations
has() { [ "$step" = all ] || [ "$step" = "$1" ]; }
gen() { $PY $M/make_data.py --root $W --procs $PROCS "$@"; }
train_sets() {   # <variant> <steps> <per_step> [tag]
  for s in ${SEEDS//,/ }; do
    [ -f $D/$1/train_seed$s${4:-}.npz ] || gen --variant $1 --what train --seeds $s --steps $2 --per_step $3 ${4:+--tag $4}
  done
}
if has data_r; then
  [ -f $D/far9/eval.npz ] || gen --variant far9 --what eval --n_eval 512
  [ -f $D/far9/sft.npz ] || gen --variant far9 --what sft
  train_sets far9 10000 128               # 128 mazes x 32 rollouts
  train_sets far9 10000 512 _x512         # 512 mazes x 8 rollouts
  echo "[assets] $D/far9 ready"
fi
if has init_r; then
  [ -f $W/sft/far9/step12000.pt ] || $PY $M/sft.py --root $W --variant far9 --name far9 --plans $PLANS --steps 12000 --device $DEVICE
  $PY $M/select_init.py --root $W --run far9 --variant far9 --target valid=0.75,goal=0.105 --device $DEVICE
fi
if has data_conflict; then
  [ -f $D/base/eval.npz ] || gen --variant base --what eval --n_eval 512
  [ -f $D/base/sft.npz ] || gen --variant base --what sft
  for q in $QS; do
    [ -f $D/conflict$q/eval.npz ] || gen --variant conflict$q --what eval --n_eval 1024
    train_sets conflict$q 2000 256        # 256 mazes x 32 rollouts
  done
  echo "[assets] $D/base and $D/conflict{$QS} ready"
fi
if has init_conflict; then   # the conflict mazes share the prompt format of the base maze and start from its policy
  [ -f $W/sft/base/step12000.pt ] || $PY $M/sft.py --root $W --variant base --name base --plans $PLANS --steps 12000 --device $DEVICE
  $PY $M/select_init.py --root $W --run base --variant base --target valid=0.7,goal=0.1 --device $DEVICE
fi
echo "[assets] done ($step)"
