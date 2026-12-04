#!/bin/bash
# The whole final study, chained with Slurm dependencies. Run ONCE on the Mila login node from the repo root:
#   bash slurm/final/submit_final.sh
# Then check progress with:  bash slurm/final/status.sh      and when everything is done:  bash slurm/final/finish_final.sh
set -euo pipefail
cd ~/comp765_uncertainty
source slurm/final/common.sh
mkdir -p logs
# datasets the compute jobs need (download once here; compute nodes then never need the network)
python - <<'PY'
import minari
for env in ["hopper", "walker2d", "ant"]:
    for q in ["simple", "medium", "expert"]:
        ds = minari.load_dataset(f"mujoco/{env}/{q}-v0", download=True); print(env, q, ds.total_episodes, ds.total_steps)
PY
python -c "import stable_baselines3" 2>/dev/null || pip install -q stable-baselines3
python slurm/final/make_final_grids.py
n() { echo $(( $(wc -l < $1) )); }
P=${PACK:-4}
J0=$(sbatch --parsable --array=0-2 slurm/final/data.sbatch)
J1=$(sbatch --parsable --dependency=afterany:$J0 --array=0-$(( $(n slurm/final/wm.txt) - 1 ))%48 slurm/final/wm.sbatch)
J3=$(GRID=slurm/final/sweep.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J1 \
     --array=0-$(( ($(n slurm/final/sweep.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
J4=$(sbatch --parsable --dependency=afterany:$J3 slurm/final/select.sbatch)
J5=$(GRID=slurm/final/final5.txt PACK=$P sbatch --parsable --export=ALL --dependency=afterany:$J4 \
     --array=0-$(( ($(n slurm/final/final5.txt) + P - 1) / P - 1 ))%60 slurm/final/policy.sbatch)
J6a=$(TASK=analysis NCHUNKS=64 sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-63 slurm/final/cpu.sbatch)
J6b=$(TASK=signal NCHUNKS=64 sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-63 slurm/final/cpu.sbatch)
J6c=$(TASK=diagnose NCHUNKS=48 sbatch --parsable --export=ALL --dependency=afterany:$J5 --array=0-47 slurm/final/cpu.sbatch)
J7=$(sbatch --parsable --dependency=afterany:$J6c slurm/final/post.sbatch)
echo "data $J0 | world models $J1 | sweep $J3 | select $J4 | best-lambda seeds $J5 | analysis $J6a signal $J6b diagnose $J6c | post $J7"
echo "$J0 $J1 $J3 $J4 $J5 $J6a $J6b $J6c $J7" > $FINAL/job_ids.txt
