#!/bin/bash
# Calibration of re-synced per-head rollouts:  sbatch --array=0-8 slurm/run_eval_sync.sbatch
#SBATCH --job-name=uwm-evs
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module load python/3.10
source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
cd "$SLURM_SUBMIT_DIR"
ENVS=(halfcheetah hopper walker2d)
ENV=${ENVS[$((SLURM_ARRAY_TASK_ID / 3))]}; S=$((SLURM_ARRAY_TASK_ID % 3))
RUN=$SCRATCH/uwm_runs/${ENV}_shared_none_s$S
for FB in sync5 sync10 sync25; do
  python -m uwm.evaluate --run "$RUN" --ood minari:mujoco/$ENV/simple-v0 minari:mujoco/$ENV/expert-v0 --feedback $FB
done
