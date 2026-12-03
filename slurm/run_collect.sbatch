#!/bin/bash
# Replay-buffer data: train PPO online in MuJoCo, keep every transition.  sbatch --array=0-2 slurm/run_collect.sbatch
#SBATCH --job-name=uwm-col
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load python/3.10
source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export OMP_NUM_THREADS=4
cd "$SLURM_SUBMIT_DIR"
ENVS=(halfcheetah hopper walker2d); ENV=${ENVS[$SLURM_ARRAY_TASK_ID]}
[ -f $SCRATCH/replay/${ENV}_replay.npz ] || python -m uwm.collect_ppo --env $ENV --steps 1000000 --out $SCRATCH/replay/${ENV}_replay.npz
