#!/bin/bash
# CPU analysis of every trained policy:  sbatch --array=0-23 slurm/run_analysis.sbatch
#SBATCH --job-name=uwm-ana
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
python -m uwm.analyze_policies --runs ${POLICY_ROOT:-$SCRATCH/uwm_policy} --wm-root $SCRATCH/uwm_runs \
  --out ${ANA_OUT:-$SCRATCH/uwm_analysis} --chunk $SLURM_ARRAY_TASK_ID --nchunks ${NCHUNKS:-24}
