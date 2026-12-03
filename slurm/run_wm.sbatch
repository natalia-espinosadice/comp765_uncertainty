#!/bin/bash
# Train world models listed in a grid ('NAME|TRAIN_SPEC|EXTRA'), no evaluation:
#   GRID=slurm/grid_mixed_wm.txt sbatch --export=ALL --array=0-8 slurm/run_wm.sbatch
#SBATCH --job-name=uwm-wm
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load python/3.10
source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
cd "$SLURM_SUBMIT_DIR"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${GRID:-slurm/grid_mixed_wm.txt})
IFS='|' read -r NAME TRAIN EXTRA <<< "$LINE"
TRAIN=${TRAIN/SCRATCH/$SCRATCH}        # grids write SCRATCH for the scratch directory
OUT=$SCRATCH/uwm_runs/$NAME
echo "[$NAME] $TRAIN $EXTRA"
[ -f "$OUT/model.pt" ] || python -m uwm.train --train "$TRAIN" --out "$OUT" $EXTRA
