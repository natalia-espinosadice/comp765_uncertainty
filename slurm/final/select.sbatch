#!/bin/bash
# Best lambda per robot and method, from the sweep (mean real score of seeds 0-1) -> $FINAL/best_lambda.txt
#SBATCH --job-name=fin-sel
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x_%A.out
set -euo pipefail
source slurm/final/common.sh
python -m uwm.final_report select --runs $FINAL/policies --out $FINAL/best_lambda.txt
