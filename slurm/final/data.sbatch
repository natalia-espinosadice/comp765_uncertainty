#!/bin/bash
# Phase 0, one robot per array task: replay buffer (if missing), noisy-medium, combined dataset + data report.
#   DATA_ENVS="halfcheetah antnc" sbatch --array=0-1 slurm/final/data.sbatch
# antnc (Ant without contact forces) is the ant dataset with the 78 contact dimensions removed.
#SBATCH --job-name=fin-data
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source slurm/final/common.sh
export OMP_NUM_THREADS=8
ENVS=(${DATA_ENVS:-hopper walker2d ant}); ENV=${ENVS[$SLURM_ARRAY_TASK_ID]}
D=$SCRATCH/final_data
if [ "$ENV" = antnc ]; then
  python - <<PY
import numpy as np, json
eps = list(np.load("$D/ant.npz", allow_pickle=True)["episodes"])
eps = [dict(e, obs=np.ascontiguousarray(e["obs"][:, :27])) for e in eps]
np.savez_compressed("$D/antnc.npz", episodes=np.array(eps, dtype=object))
rep = json.load(open("$D/ant_report.json"))
for r in rep: r["env"] = "antnc"
json.dump(rep, open("$D/antnc_report.json", "w"), indent=1)
print("antnc:", len(eps), "episodes, obs dim", eps[0]["obs"].shape[1])
PY
  exit 0
fi
SCALE=""; [ "$ENV" = halfcheetah ] && SCALE="--scale 1.0"      # never falls: fixed noise, no tuning
[ -f $SCRATCH/replay/${ENV}_replay.npz ] || python -m uwm.collect_ppo --env $ENV --steps 1000000 --out $SCRATCH/replay/${ENV}_replay.npz
[ -f $D/${ENV}_noisy.npz ] || python -m uwm.collect_noisy --env $ENV --steps 500000 $SCALE --out $D/${ENV}_noisy.npz
[ -f $D/${ENV}.npz ] || python -m uwm.build_final --env $ENV --replay $SCRATCH/replay/${ENV}_replay.npz \
    --noisy $D/${ENV}_noisy.npz --out $D/${ENV}.npz
