#!/bin/bash
# Is the world model accurate at episode starts?  sbatch slurm/run_start_check.sbatch
#SBATCH --job-name=uwm-start
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module load python/3.10
source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
export OMP_NUM_THREADS=4
cd "$SLURM_SUBMIT_DIR"
python -m uwm.start_check --wm-root $SCRATCH/uwm_runs --filter ${SC_FILTER:-_none_s} --out ${SC_OUT:-start_check.csv}
