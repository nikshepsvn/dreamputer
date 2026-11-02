#!/bin/bash
# KD retrain, pod A: generic text, KD-weight selection (writes runs/LAMBDA), then S2, S1, B2
# (each: lr sweep x0.25..x4 with KD, full run, dev eval, H5 (a)+(b), select-set KL).
set -u
cd /root/dp
mkdir -p runs
source code/e5/pod/kd_lib.sh
wait_install
export GENERIC=runs/generic.pt
$J generic python -I code/e5/generic_text.py --out "$GENERIC"
for L in 0.3 1.0 3.0; do
  O=runs/kd_sel/lam_$L
  $J "kdsel_$L" python -I code/e5/train.py --mode s2 --train A-train --limit 600 --epochs 2 \
    --kd "$L" --generic "$GENERIC" --tokens-per-batch 16384 --out "$O"
  $J "kdsel_${L}_kl" python -I code/e5/kl_check.py --ckpt "$O/final.pt" --select "$GENERIC" \
    --out "$O/select_kl.json"
done
python -I code/e5/select_kd.py runs/kd_sel > runs/kd_sel.log 2>&1
export KD_LAMBDA=$(cat runs/LAMBDA)
model_pipeline s2 correct none,correct,wrong,shuffled,b1
model_pipeline s1 correct none,correct,wrong,shuffled
model_pipeline b2 b2 b2
echo QUEUE_KDA_DONE >> runs/jobs.status
