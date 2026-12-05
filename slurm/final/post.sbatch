#!/bin/bash
# Phase 7: coverage maps, accuracy-at-start check, demos from recorded mid-episode states, final report.
#SBATCH --job-name=fin-post
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%A.out
set -uo pipefail
source slurm/final/common.sh
export MUJOCO_GL=egl
mkdir -p $FINAL/figs $FINAL/demos
for ENV in ${POST_ENVS:-hopper walker2d ant}; do
  python -m uwm.coverage_map --data $SCRATCH/final_data/$ENV.npz --wm $WMROOT/${ENV}_main_s0 \
      --states $FINAL/diag/states --out $FINAL/figs/coverage_$ENV
done
python -m uwm.start_check --wm-root $WMROOT --filter _main_s --out $FINAL/start_check.csv
python -m uwm.final_report demos --runs $FINAL/policies --wm-root $WMROOT --out $FINAL/demos
