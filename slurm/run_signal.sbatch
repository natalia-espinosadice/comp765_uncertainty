#!/bin/bash
# Which uncertainty signal tracks model error:  sbatch --array=0-23 slurm/run_signal.sbatch
#SBATCH --job-name=uwm-sig
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load python/3.10
source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
export OMP_NUM_THREADS=4
cd "$SLURM_SUBMIT_DIR"
python -m uwm.signal_test --runs ${SIG_RUNS:-$SCRATCH/uwm_policy,$SCRATCH/uwm_policy_bconly} --wm-root $SCRATCH/uwm_runs \
  --out ${SIG_OUT:-$SCRATCH/uwm_signal} --chunk $SLURM_ARRAY_TASK_ID --nchunks ${NCHUNKS:-24}
