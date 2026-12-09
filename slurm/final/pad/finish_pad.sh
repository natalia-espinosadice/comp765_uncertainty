#!/bin/bash
# Collect the padded-start study into results_pad/ (same files as results_final/) and push (login node):
#   bash slurm/final/pad/finish_pad.sh
set -u
cd ~/comp765_uncertainty && git pull -q
source slurm/final/common.sh; source slurm/final/pad/env.sh
mkdir -p results_pad
python -m uwm.final_report report --final $FINAL --wm-root $WMROOT --data $SCRATCH/final_data --out results_pad \
  | tee results_pad/report.txt
python -m uwm.export_curves --wm-root $WMROOT --out results_pad
cp -f $FINAL/best_lambda.txt $FINAL/final_runs.txt $FINAL/start_check.csv results_pad/ 2>/dev/null
git add -f results_pad && git commit -qm "padded-start study results ($PAD_ENVS)" && git push -q && echo PUSHED
