#!/bin/bash
# Padded-start study: the WHOLE final study for $PAD_ENVS (default walker2d), with
#   world models trained also on episode starts (--pad-starts: history padded with the first state), and
#   policies starting RESET_FRAC (default 25%) of imagined rollouts from an episode's first state (--reset-frac).
# Same data, grids, lambda selection, analyses and figures as the main study; results go to $SCRATCH/final_pad
# and $SCRATCH/uwm_runs_pad. Run ONCE on the Mila login node from the repo root:
#   bash slurm/final/pad/submit_pad.sh
# Progress:  bash slurm/final/pad/status_pad.sh      When done:  bash slurm/final/pad/finish_pad.sh
set -euo pipefail
cd ~/comp765_uncertainty
source slurm/final/common.sh
source slurm/final/pad/env.sh
mkdir -p logs $FINAL/policies $WMROOT
for e in $PAD_ENVS; do [ -f $SCRATCH/final_data/$e.npz ] || { echo "missing $SCRATCH/final_data/$e.npz"; exit 1; }; done
STUDY_ENVS="$PAD_ENVS" WM_EXTRA="--pad-starts" POL_EXTRA="--reset-frac $RESET_FRAC" GRID_DIR=slurm/final/pad \
  python slurm/final/make_final_grids.py
G=slurm/final/pad
n() { echo $(( $(wc -l < $1) )); }
P=${PACK:-4}
J1=$(WMGRID=$G/wm.txt sbatch --parsable --export=ALL --array=0-$(( $(n $G/wm.txt) - 1 ))%48 slurm/final/wm.sbatch)
J3=$(GRID=$G/sweep.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J1 \
     --array=0-$(( ($(n $G/sweep.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
J4=$(sbatch --parsable --export=ALL --dependency=afterany:$J3 slurm/final/select.sbatch)
J5=$(GRID=$G/final5.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J4 \
     --array=0-$(( ($(n $G/final5.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
C=""
for T in analysis signal diagnose horizon; do
  J=$(TASK=$T NCHUNKS=16 sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-15 slurm/final/cpu.sbatch)
  C="$C:$J"
done
J7=$(POST_ENVS="$PAD_ENVS" sbatch --parsable --export=ALL --dependency=afterany$C slurm/final/post.sbatch)
echo "world models $J1 | sweep $J3 | select $J4 | best-lambda seeds $J5 | analyses${C//:/ } | post $J7"
echo "$J1 $J3 $J4 $J5 ${C//:/ } $J7" > $FINAL/job_ids.txt
