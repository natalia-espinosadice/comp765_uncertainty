#!/bin/bash
# Phase 0, one robot per array task: replay buffer (if missing), noisy-medium, combined dataset + data report.
#SBATCH --job-name=fin-data
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source slurm/final/common.sh
export OMP_NUM_THREADS=8
ENVS=(hopper walker2d ant); ENV=${ENVS[$SLURM_ARRAY_TASK_ID]}
D=$SCRATCH/final_data
[ -f $SCRATCH/replay/${ENV}_replay.npz ] || python -m uwm.collect_ppo --env $ENV --steps 1000000 --out $SCRATCH/replay/${ENV}_replay.npz
[ -f $D/${ENV}_noisy.npz ] || python -m uwm.collect_noisy --env $ENV --steps 500000 --out $D/${ENV}_noisy.npz
[ -f $D/${ENV}.npz ] || python -m uwm.build_final --env $ENV --replay $SCRATCH/replay/${ENV}_replay.npz \
    --noisy $D/${ENV}_noisy.npz --out $D/${ENV}.npz
