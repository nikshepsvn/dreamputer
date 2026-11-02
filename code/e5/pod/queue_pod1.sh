#!/bin/bash
# Pod 1 queue (fold A): full S2 at the selected lr, its dev evaluation (all four injected
# conditions, all 200 A-dev worlds: the power gate's input), H5 KL; then the S1 sweep, full S1
# and its dev evaluation. Every training job is < 4 GPU-h (train.py checkpoints at 3.5 h).
set -u
cd /root/dp
until grep -q ALL_DONE /root/install.log 2>/dev/null; do sleep 30; done
nvidia-smi > /dev/null || { echo "no GPU" >> runs/jobs.status; exit 1; }
J="bash code/e5/pod/job.sh"
lr() { python -c "import json;d=json.load(open('$1'));print(d['lr_lora'], d['lr_proj'])"; }
read LL LP < <(lr results/e5/gpu/sweep_s2/selection.json)
$J s2_full python -I code/e5/train.py --mode s2 --train A-train --epochs 2 --lr-lora "$LL" \
  --lr-proj "$LP" --tokens-per-batch 16384 --out runs/s2_full
$J s2_full_dev python -I code/e5/eval.py --ckpt runs/s2_full/final.pt --split A-dev \
  --conds none,correct,wrong,shuffled,b1 --out runs/s2_full/eval_dev
$J s2_full_kl python -I code/e5/kl_check.py --ckpt runs/s2_full/final.pt --out runs/s2_full/kl.json
bash code/e5/pod/sweep.sh s1 correct
mkdir -p runs/sel_s1 && cp -r runs/sweep_s1_x* runs/sel_s1/ 2>/dev/null
python -I code/e5/select_lr.py runs/sel_s1 s1 correct > runs/sel_s1.log 2>&1
read LL LP < <(lr runs/sel_s1/selection.json)
$J s1_full python -I code/e5/train.py --mode s1 --train A-train --epochs 2 --lr-lora "$LL" \
  --lr-proj "$LP" --tokens-per-batch 16384 --out runs/s1_full
$J s1_full_dev python -I code/e5/eval.py --ckpt runs/s1_full/final.pt --split A-dev \
  --conds none,correct,wrong,shuffled --out runs/s1_full/eval_dev
$J s1_full_kl python -I code/e5/kl_check.py --ckpt runs/s1_full/final.pt --out runs/s1_full/kl.json
echo QUEUE1_DONE >> runs/jobs.status
