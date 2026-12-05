#!/bin/bash
# Phase 1+2: train one world model, then evaluate its uncertainty (coverage, ranking, shift AUROC) on held-out
# data of every source and on Minari simple/expert, in each listed rollout mode.
#SBATCH --job-name=fin-wm
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source slurm/final/common.sh
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${WMGRID:-slurm/final/wm.txt})
IFS='|' read -r NAME TRAIN EXTRA FBS <<< "$LINE"
TRAIN=${TRAIN/SCRATCH/$SCRATCH}
OUT=$WMROOT/$NAME
ENV=${NAME%%_*}
echo "[$NAME] $TRAIN $EXTRA | eval: $FBS"
[ -f "$OUT/model.pt" ] || python -m uwm.train --train "$TRAIN" --out "$OUT" $EXTRA
OOD="minari:mujoco/$ENV/simple-v0 minari:mujoco/$ENV/expert-v0"
[ "$ENV" = antnc ] && OOD="minari:mujoco/ant/simple-v0#27 minari:mujoco/ant/expert-v0#27"
for FB in ${FBS//,/ }; do
  [ -f "$OUT/eval_$FB.json" ] || python -m uwm.evaluate --run "$OUT" --feedback $FB --ood $OOD
done
