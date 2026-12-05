#!/bin/bash
# Phase 6 CPU analyses, chunked:  TASK=analysis|signal|diagnose|horizon NCHUNKS=64 sbatch --array=0-63 slurm/final/cpu.sbatch
#SBATCH --job-name=fin-cpu
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source slurm/final/common.sh
export OMP_NUM_THREADS=4
F=${FILTER:-}; T=${TAG:-}          # FILTER: regex on run names (e.g. '^(halfcheetah|antnc)_'); TAG: chunk-file prefix
case $TASK in
  analysis) python -m uwm.analyze_policies --runs $FINAL/policies --wm-root $WMROOT --out $FINAL/analysis \
              --chunk $SLURM_ARRAY_TASK_ID --nchunks $NCHUNKS --filter "$F" --tag "$T" ;;
  signal)   python -m uwm.signal_test --runs $FINAL/policies --wm-root $WMROOT --out $FINAL/signal \
              --chunk $SLURM_ARRAY_TASK_ID --nchunks $NCHUNKS --filter "$F" --tag "$T" ;;
  diagnose) python -m uwm.diagnose --runs $FINAL/policies --wm-root $WMROOT --out $FINAL/diag --list $FINAL/final_runs.txt \
              --chunk $SLURM_ARRAY_TASK_ID --nchunks $NCHUNKS --filter "${F:-_s[0-9]$}" --tag "$T" ;;
  horizon)  python -m uwm.horizon_eval --runs $FINAL/policies --wm-root $WMROOT --out $FINAL/horizon --list $FINAL/final_runs.txt \
              --chunk $SLURM_ARRAY_TASK_ID --nchunks $NCHUNKS --filter "$F" --tag "$T" ;;
esac
