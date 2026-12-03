#!/bin/bash
# Collect every result needed for the paper into CSVs in the repo and push them.  Run on the login node:
#   bash slurm/finish.sh
set -u
module load python/3.10 && source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
cd ~/comp765_uncertainty && git pull -q
for g in h100 member knn seq track reset mixed padded sync2 stepref confirm rew replay long; do
  [ -d $SCRATCH/uwm_policy_$g ] && python -m uwm.aggregate_policy --runs $SCRATCH/uwm_policy_$g --out results_$g.csv
done
for g in knn h100 member seq reset mixed padded; do
  [ -d $SCRATCH/uwm_ana_$g ] && python -m uwm.analyze_policies --summarize $SCRATCH/uwm_ana_$g --csv analysis_$g.csv
done
[ -d $SCRATCH/uwm_signal2 ] && [ ! -s signal_test.txt ] && python -m uwm.signal_test --summarize $SCRATCH/uwm_signal2 > signal_test.txt && cat signal_test.txt
[ -d $SCRATCH/uwm_diag ] && python -m uwm.diagnose --summarize $SCRATCH/uwm_diag > diagnose.txt && cat diagnose.txt
[ -f start_check.csv ] && python -c "import pandas as pd;print(pd.read_csv('start_check.csv').groupby(['env','start'])[['pred_per_step','real_per_step','abs_err_per_step','first10_abs_err','u_epi']].mean().round(3))"
echo "runs finished per batch:"; for g in seq track reset mixed padded sync2 stepref confirm rew replay long; do echo " $g $(ls $SCRATCH/uwm_policy_$g/*/result.json 2>/dev/null | wc -l)"; done
git add -f results_*.csv analysis_*.csv signal_test.csv signal_runs.csv signal_test.txt start_check.csv start_check_padded.csv diagnose.csv diagnose.txt 2>/dev/null
git commit -qm "results for the paper" && git push -q && echo PUSHED
