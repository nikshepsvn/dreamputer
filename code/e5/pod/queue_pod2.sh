#!/bin/bash
# Pod 2 queue (fold A): condition 5 (text) and B2 (practice log as text), each with the same
# lr sweep and selection rule as S2, then full runs and dev evaluation; base Qwen (B0) and
# zero-shot condition 5 on dev. Waits for the kernel install first.
set -u
cd /root/dp
until grep -q ALL_DONE /root/install.log 2>/dev/null; do sleep 30; done
J="bash code/e5/pod/job.sh"
lr() { python -c "import json;d=json.load(open('$1'));print(d['lr_lora'], d['lr_proj'])"; }
for M in text b2; do
  bash code/e5/pod/sweep.sh "$M" "$M"
  mkdir -p "runs/sel_$M" && cp -r runs/sweep_${M}_x* "runs/sel_$M/" 2>/dev/null
  python -I code/e5/select_lr.py "runs/sel_$M" "$M" "$M" > "runs/sel_$M.log" 2>&1
  read LL LP < <(lr "runs/sel_$M/selection.json")
  $J "${M}_full" python -I code/e5/train.py --mode "$M" --train A-train --epochs 2 \
    --lr-lora "$LL" --lr-proj "$LP" --tokens-per-batch 16384 --out "runs/${M}_full"
  $J "${M}_full_dev" python -I code/e5/eval.py --ckpt "runs/${M}_full/final.pt" --split A-dev \
    --conds "$M" --out "runs/${M}_full/eval_dev"
done
$J base_dev python -I code/e5/eval.py --split A-dev --conds base,text,b2 --out runs/base/eval_dev
echo QUEUE2_DONE >> runs/jobs.status
