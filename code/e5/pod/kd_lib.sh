#!/bin/bash
# Shared steps for the KD retrain queues (sourced by queue_kdA.sh / queue_kdB.sh).
J="bash code/e5/pod/job.sh"
lr() { python -c "import json;d=json.load(open('$1'));print(d['lr_lora'], d['lr_proj'])"; }

wait_install() {
  until grep -q ALL_DONE /root/install.log 2>/dev/null; do sleep 30; done
  nvidia-smi > /dev/null || { echo "no GPU" >> runs/jobs.status; exit 1; }
}

# full training with resume: each call of train.py stops at 3.5 h (one job < 4 GPU-h)
train_full() {  # MODE OUT LL LP
  for i in 1 2 3; do
    $J "$(basename "$2")_$i" python -I code/e5/train.py --mode "$1" --train A-train --epochs 2 \
      --lr-lora "$3" --lr-proj "$4" --tokens-per-batch 16384 --kd "$KD_LAMBDA" \
      --generic "$GENERIC" --out "$2" --resume
    [ -f "$2/final.pt" ] && return 0
  done
  return 1
}

# sweep, select, full run, dev evaluation, H5 checks for one model
model_pipeline() {  # MODE COND EVALCONDS
  local M=$1 C=$2 E=$3
  bash code/e5/pod/sweep.sh "$M" "$C"
  mkdir -p "runs/sel_$M" && cp -r runs/sweep_${M}_x* "runs/sel_$M/"
  python -I code/e5/select_lr.py "runs/sel_$M" "$M" "$C" > "runs/sel_$M.log" 2>&1
  read LL LP < <(lr "runs/sel_$M/selection.json")
  train_full "$M" "runs/${M}_kd" "$LL" "$LP" || return 1
  $J "${M}_kd_dev" python -I code/e5/eval.py --ckpt "runs/${M}_kd/final.pt" --split A-dev \
    --conds "$E" --out "runs/${M}_kd/eval_dev"
  $J "${M}_kd_h5" python -I code/e5/kl_check.py --ckpt "runs/${M}_kd/final.pt" \
    --out "runs/${M}_kd/kl_h5.json"
  $J "${M}_kd_sel" python -I code/e5/kl_check.py --ckpt "runs/${M}_kd/final.pt" \
    --select "$GENERIC" --out "runs/${M}_kd/kl_select.json"
}
