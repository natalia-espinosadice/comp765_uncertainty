#!/bin/bash
# Collect every result needed for the paper into CSVs in the repo and push them.  Run on the login node:
#   bash slurm/finish.sh
set -u
module load python/3.10 && source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
cd ~/comp765_uncertainty && git pull -q
for g in h100 member knn seq track; do
  [ -d $SCRATCH/uwm_policy_$g ] && python -m uwm.aggregate_policy --runs $SCRATCH/uwm_policy_$g --out results_$g.csv
done
for g in knn h100 member seq; do
  [ -d $SCRATCH/uwm_ana_$g ] && python -m uwm.analyze_policies --summarize $SCRATCH/uwm_ana_$g --csv analysis_$g.csv
done
[ -d $SCRATCH/uwm_signal2 ] && python -m uwm.signal_test --summarize $SCRATCH/uwm_signal2 > signal_test.txt && cat signal_test.txt
echo "runs finished per batch:"; for g in seq track; do echo " $g $(ls $SCRATCH/uwm_policy_$g/*/result.json 2>/dev/null | wc -l)"; done
git add -f results_*.csv analysis_*.csv signal_test.csv signal_runs.csv signal_test.txt 2>/dev/null
git commit -qm "results for the paper" && git push -q && echo PUSHED
