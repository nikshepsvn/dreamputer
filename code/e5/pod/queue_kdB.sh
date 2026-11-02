#!/bin/bash
# KD retrain, pod B: condition 5 (text readout; review E5-16: it never ran). Builds the same
# generic set (deterministic; its sha256 is logged to compare with pod A), then waits for the
# KD weight from pod A (the host copies runs/LAMBDA over). If none arrives within 3 h, it runs
# the identical KD-weight selection itself.
set -u
cd /root/dp
mkdir -p runs
source code/e5/pod/kd_lib.sh
wait_install
export GENERIC=runs/generic.pt
$J generic python -I code/e5/generic_text.py --out "$GENERIC"
sha256sum "$GENERIC" >> runs/jobs.status
for i in $(seq 1 180); do [ -f runs/LAMBDA ] && break; sleep 60; done
if [ ! -f runs/LAMBDA ]; then
  for L in 0.3 1.0 3.0; do
    O=runs/kd_sel/lam_$L
    $J "kdsel_$L" python -I code/e5/train.py --mode s2 --train A-train --limit 600 --epochs 2 \
      --kd "$L" --generic "$GENERIC" --tokens-per-batch 16384 --out "$O"
    $J "kdsel_${L}_kl" python -I code/e5/kl_check.py --ckpt "$O/final.pt" --select "$GENERIC" \
      --out "$O/select_kl.json"
  done
  python -I code/e5/select_kd.py runs/kd_sel > runs/kd_sel.log 2>&1
fi
export KD_LAMBDA=$(cat runs/LAMBDA)
echo "KD_LAMBDA $KD_LAMBDA" >> runs/jobs.status
model_pipeline text text text
echo QUEUE_KDB_DONE >> runs/jobs.status
