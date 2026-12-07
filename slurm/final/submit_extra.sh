#!/bin/bash
# Extra policies for robots / world models that already exist (no new data or world models), then all analyses.
# Distance-to-data penalty on each data mix (medium only, medium + noisy, medium + replay):
#   bash slurm/final/submit_extra.sh
set -euo pipefail
cd ~/comp765_uncertainty
source slurm/final/common.sh
mkdir -p logs
ENVS=${EXTRA_ENVS:-hopper walker2d halfcheetah antnc}
RX=${EXTRA_RX:-_data(medium|mednoisy|medrep)knn_}
NEW_ENVS="$ENVS" NEW_RX="$RX" python slurm/final/make_final_grids.py
n() { echo $(( $(wc -l < $1) )); }
P=${PACK:-4}
J3=$(GRID=slurm/final/sweep_new.txt PACK=$P sbatch --parsable --export=ALL \
     --array=0-$(( ($(n slurm/final/sweep_new.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
J4=$(sbatch --parsable --dependency=afterany:$J3 slurm/final/select.sbatch)
J5=$(GRID=slurm/final/final5_new.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J4 \
     --array=0-$(( ($(n slurm/final/final5_new.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
C=""
for T in analysis signal diagnose horizon; do
  J=$(TASK=$T NCHUNKS=16 FILTER="$RX" TAG=b3_ sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-15 slurm/final/cpu.sbatch)
  C="$C:$J"
done
J7=$(POST_ENVS="$ENVS" sbatch --parsable --export=ALL --dependency=afterany$C slurm/final/post.sbatch)
echo "policies $J3 | select $J4 | best-lambda seeds $J5 | analyses${C//:/ } | post $J7"
