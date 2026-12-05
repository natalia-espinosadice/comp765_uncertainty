#!/bin/bash
# Add robots to the final study (same pipeline, same analyses), e.g. HalfCheetah and Ant without contact forces,
# plus the short-term vs full-episode evaluation for ALL robots. Run once on the login node from the repo root:
#   NEW_ENVS="halfcheetah antnc" bash slurm/final/submit_more.sh
set -euo pipefail
cd ~/comp765_uncertainty
source slurm/final/common.sh
mkdir -p logs
NEW=${NEW_ENVS:-halfcheetah antnc}
python - <<PY
import minari
for env in ["halfcheetah", "ant"]:
    for q in ["simple", "medium", "expert"]:
        minari.load_dataset(f"mujoco/{env}/{q}-v0", download=True)
PY
NEW_ENVS="$NEW" python slurm/final/make_final_grids.py
n() { echo $(( $(wc -l < $1) )); }
P=${PACK:-4}
RX="^($(echo $NEW | tr ' ' '|'))_"
DEPS=""
# HalfCheetah needs its own data; antnc is the ant data without contact forces (needs ant.npz, which exists)
J0=$(DATA_ENVS="$NEW" sbatch --parsable --export=ALL --array=0-$(( $(echo $NEW | wc -w) - 1 )) slurm/final/data.sbatch)
J1=$(WMGRID=slurm/final/wm_new.txt sbatch --parsable --export=ALL --dependency=afterany:$J0 \
     --array=0-$(( $(n slurm/final/wm_new.txt) - 1 ))%48 slurm/final/wm.sbatch)
J3=$(GRID=slurm/final/sweep_new.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J1 \
     --array=0-$(( ($(n slurm/final/sweep_new.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
J4=$(sbatch --parsable --dependency=afterany:$J3 slurm/final/select.sbatch)
J5=$(GRID=slurm/final/final5_new.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J4 \
     --array=0-$(( ($(n slurm/final/final5_new.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
J6a=$(TASK=analysis NCHUNKS=48 FILTER="$RX" TAG=b2_ sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-47 slurm/final/cpu.sbatch)
J6b=$(TASK=signal NCHUNKS=48 FILTER="$RX" TAG=b2_ sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-47 slurm/final/cpu.sbatch)
J6c=$(TASK=diagnose NCHUNKS=32 FILTER="$RX" TAG=b2_ sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-31 slurm/final/cpu.sbatch)
# short-term vs full episode: every robot (hopper / walker2d / ant policies exist already, so start those now)
J6d=$(TASK=horizon NCHUNKS=32 FILTER="^(hopper|walker2d|ant)_" TAG=b1_ sbatch --parsable --export=ALL --array=0-31 slurm/final/cpu.sbatch)
J6e=$(TASK=horizon NCHUNKS=32 FILTER="$RX" TAG=b2_ sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-31 slurm/final/cpu.sbatch)
J7=$(POST_ENVS="$NEW" sbatch --parsable --export=ALL --dependency=afterany:$J6c slurm/final/post.sbatch)
echo "data $J0 | world models $J1 | sweep $J3 | select $J4 | best-lambda seeds $J5 | analysis $J6a signal $J6b diagnose $J6c horizon $J6d $J6e | post $J7"
