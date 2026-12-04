#!/bin/bash
# Collect every result of the final study into results_final/ in the repo and push (login node):
#   bash slurm/final/finish_final.sh
set -u
cd ~/comp765_uncertainty && git pull -q
source slurm/final/common.sh
mkdir -p results_final
python -m uwm.final_report report --final $FINAL --wm-root $WMROOT --data $SCRATCH/final_data --out results_final \
  | tee results_final/report.txt
cp -f $FINAL/best_lambda.txt $FINAL/final_runs.txt results_final/ 2>/dev/null
mkdir -p results_final/demos && cp -f $FINAL/demos/*.mp4 results_final/demos/ 2>/dev/null
git add -f results_final && git commit -qm "final study results" && git push -q && echo PUSHED
