#!/bin/bash
# Policies, PACK grid rows per GPU in parallel:
#   GRID=slurm/final/sweep.txt PACK=4 sbatch --array=0-N slurm/final/policy.sbatch
# Rows: NAME|WM|EXTRA|KEY_ENV|KEY_METHOD. With a key, @LAM@ is replaced by the best lambda in $FINAL/best_lambda.txt.
#SBATCH --job-name=fin-pol
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -uo pipefail
source slurm/final/common.sh
export MUJOCO_GL=egl OMP_NUM_THREADS=2
PACK=${PACK:-4}
for k in $(seq 0 $((PACK - 1))); do
  i=$((SLURM_ARRAY_TASK_ID * PACK + k + 1))
  LINE=$(sed -n "${i}p" $GRID); [ -z "$LINE" ] && continue
  IFS='|' read -r NAME WM EXTRA KENV KMETH <<< "$LINE"
  if [ -n "${KMETH:-}" ]; then
    LAM=$(awk -v e="$KENV" -v m="$KMETH" '$1==e && $2==m {print $3}' $FINAL/best_lambda.txt)
    [ -z "$LAM" ] && { echo "[$NAME] no best lambda for $KENV $KMETH, skipped"; continue; }
    NAME=${NAME//@LAM@/$LAM}; EXTRA=${EXTRA//@LAM@/$LAM}
  fi
  OUT=$FINAL/policies/$NAME
  if [ -f "$OUT/result.json" ]; then echo "[$NAME] done already"; continue; fi
  if [ ! -f "$WMROOT/$WM/model.pt" ]; then echo "[$NAME] world model $WM missing, skipped"; continue; fi
  echo "[$NAME] wm=$WM $EXTRA"
  python -m uwm.policy --wm "$WMROOT/$WM" --out "$OUT" $EXTRA > "$OUT.log" 2>&1 &
done
wait
