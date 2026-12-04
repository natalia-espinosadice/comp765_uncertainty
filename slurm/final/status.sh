#!/bin/bash
# Progress of the final study (login node):  bash slurm/final/status.sh
source slurm/final/common.sh 2>/dev/null
echo "datasets:      $(ls $SCRATCH/final_data/{hopper,walker2d,ant}.npz 2>/dev/null | wc -l) / 3"
for f in $SCRATCH/final_data/*_report.json; do [ -f "$f" ] && python -c "
import json,sys; r=json.load(open('$f'))
for x in r: print('   ', x['env'], x['source'], 'episodes', x['episodes'], 'falls %.0f%%' % x['fall_pct'], 'pre-fall transitions', x['prefall_transitions'])"; done
N=$(cut -d'|' -f1 slurm/final/wm.txt); echo "world models:  $(for n in $N; do [ -f $WMROOT/$n/model.pt ] && echo; done | wc -l) / $(echo $N | wc -w) trained, $(for n in $N; do [ -f $WMROOT/$n/eval_mean.json ] && echo; done | wc -l) evaluated"
echo "policies:      $(ls $FINAL/policies/*/result.json 2>/dev/null | wc -l) / $(( $(wc -l < slurm/final/sweep.txt) + $(wc -l < slurm/final/final5.txt) ))"
echo "best lambda:   $([ -f $FINAL/best_lambda.txt ] && echo chosen || echo not yet)"
for d in analysis signal diag; do echo "$d: $(cat $FINAL/$d/*.jsonl 2>/dev/null | wc -l) runs"; done
echo "failed runs (last line of their log):"; grep -l "Error\|Traceback" $FINAL/policies/*.log 2>/dev/null | head -5 | while read f; do echo "  $f: $(tail -1 $f)"; done
squeue -u $USER -h -o "%.10i %.9P %.12j %.2t %.10M %R" | awk '{print $3, $4}' | sort | uniq -c
