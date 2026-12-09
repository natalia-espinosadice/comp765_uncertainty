#!/bin/bash
# Progress of the padded-start study (login node):  bash slurm/final/pad/status_pad.sh
source slurm/final/common.sh 2>/dev/null; source slurm/final/pad/env.sh
G=slurm/final/pad
N=$(cut -d'|' -f1 $G/wm.txt)
echo "world models:  $(for n in $N; do [ -f $WMROOT/$n/model.pt ] && echo; done | wc -l) / $(echo $N | wc -w) trained, $(for n in $N; do [ -f $WMROOT/$n/eval_mean.json ] && echo; done | wc -l) evaluated"
echo "policies:      $(ls $FINAL/policies/*/result.json 2>/dev/null | wc -l) / $(( $(wc -l < $G/sweep.txt) + $(wc -l < $G/final5.txt) ))"
echo "best lambda:   $([ -f $FINAL/best_lambda.txt ] && echo chosen || echo not yet)"
for d in analysis signal diag horizon; do echo "$d: $(cat $FINAL/$d/*.jsonl 2>/dev/null | wc -l) runs"; done
echo "failed runs (last line of their log):"; grep -l "Error\|Traceback" $FINAL/policies/*.log 2>/dev/null | head -5 | while read f; do echo "  $f: $(tail -1 $f)"; done
squeue -u $USER -h -o "%.10i %.9P %.12j %.2t %.10M %R" | awk '{print $3, $4}' | sort | uniq -c
