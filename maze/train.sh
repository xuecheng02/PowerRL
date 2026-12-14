#!/bin/bash
# One RL run of the maze experiments (paper Appendix B.2, settings of Appendix C.5) on one GPU:
#   bash maze/train.sh r_study           # exponent r: 9 x 9 maze, 128 mazes x 32 rollouts, lr 1e-4, 10,000 steps
#   bash maze/train.sh r_study_g8        # the same budget split as 512 mazes x 8 rollouts
#   bash maze/train.sh conflict          # conflicting objectives: 7 x 7 maze, 256 mazes x 32 rollouts, lr 3e-5, 2,000 steps
# Knobs (env): METHOD (powerrl; baselines gdpo, grpo), R (exponent of PowerRL, default 0.5; R=1 is RLOO), SEED (0; the paper
#   uses 0, 1, 2), LAM (weights of goal,key; 0.5,0.5),
#   Q (conflict only: fraction of mazes where no rollout can get both rewards, one of 0.1 0.3 0.5 1.0; default 0.3),
#   DEVICE (cuda:0), STEPS, OUT, WANDB (wandb project; empty = off), EXTRA (further train_rl.py arguments).
# Data and initial policies come from env/setup_maze_assets.sh. A run resumes from its last checkpoint when started again.
set -euo pipefail
EXP=${1:?r_study|r_study_g8|conflict}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source $HERE/../env/powerrl_env.sh
PY=${MAZE_PY:-$VERL_PY}; W=$POWERRL_WORK/maze
METHOD=${METHOD:-powerrl}; R=${R:-0.5}; SEED=${SEED:-0}; LAM=${LAM:-0.5,0.5}; Q=${Q:-0.3}
ARM=r$R; [ $METHOD = powerrl ] || ARM=$METHOD
case $EXP in
  r_study)    ARGS="--variant far9 --G 32 --rollouts 4096 --lr 1e-4 --steps ${STEPS:-10000} --eval_every 100 --full_every 500 --engine tree"; NAME=far9_g32_${ARM}_s$SEED ;;
  r_study_g8) ARGS="--variant far9 --G 8 --rollouts 4096 --lr 1e-4 --steps ${STEPS:-10000} --eval_every 100 --full_every 500 --engine tree --train_tag _x512"; NAME=far9_g8_${ARM}_s$SEED ;;
  conflict)   ARGS="--variant conflict$Q --G 32 --rollouts 8192 --lr 3e-5 --steps ${STEPS:-2000} --eval_every 50 --full_every 500"; NAME=conflict${Q}_lam${LAM}_${ARM}_s$SEED ;;
  *) echo "unknown experiment $EXP (r_study|r_study_g8|conflict)"; exit 2 ;;
esac
OUT=${OUT:-$W/runs/$NAME}; mkdir -p "$OUT"
echo "[maze] $EXP method=$METHOD r=$R lambda=($LAM) seed=$SEED -> $OUT"
exec $PY $HERE/train_rl.py --root $W $ARGS --method $METHOD --r $R --lam $LAM --seed $SEED --device ${DEVICE:-cuda:0} --out "$OUT" --resume \
  ${WANDB:+--wandb $WANDB} ${EXTRA:-}
