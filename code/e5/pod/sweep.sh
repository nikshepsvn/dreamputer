#!/bin/bash
# E5 lr sweep (DESIGN.md §5 "equal tuning"): one model type, 5 learning-rate scales
# (x0.25 .. x4, widened after review E5-17, identical for every model), 10% of A-train
# (600 worlds, both budgets), 2 epochs each, with the KD term at the chosen weight (KD_LAMBDA,
# GENERIC); each checkpoint is then evaluated on the first 100 A-dev worlds under its own
# condition.
#   bash code/e5/pod/sweep.sh MODE COND
#   MODE s1|s2|text|b2; COND the condition it is selected on (correct|text|b2)
# Selection rule (fixed before any sweep ran; select_lr.py): the highest mean of T1, T2 and T4
# accuracy on those 100 dev worlds; ties go to the smaller scale. Base lrs: LoRA 1e-4, P 1e-3.
set -u
MODE=$1; COND=$2
cd /root/dp
mkdir -p runs
export PYTHONUNBUFFERED=1
export E5_COMMIT=$(cat COMMIT)
python -I code/e5/pod/verify_code.py TREE || exit 1
[ -n "${KD_LAMBDA:-}" ] || { echo "KD_LAMBDA not set" >> runs/sweep_${MODE}.status; exit 4; }
KD="--kd $KD_LAMBDA --generic ${GENERIC:-runs/generic.pt}"
for S in 0.25 0.5 1 2 4; do
  LL=$(python -c "print(1e-4*$S)"); LP=$(python -c "print(1e-3*$S)")
  OUT=runs/sweep_${MODE}_x${S}
  python -I code/e5/train.py --mode "$MODE" --train A-train --limit 600 --epochs 2 \
    --lr-lora "$LL" --lr-proj "$LP" --tokens-per-batch 16384 $KD --out "$OUT" > "$OUT.log" 2>&1
  echo "train $MODE x$S exit $?" >> runs/sweep_${MODE}.status
  python -I code/e5/eval.py --ckpt "$OUT/final.pt" --split A-dev --n 100 --conds "$COND" \
    --out "$OUT/eval_dev100" > "$OUT.eval.log" 2>&1
  echo "eval $MODE x$S exit $?" >> runs/sweep_${MODE}.status
done
echo SWEEP_DONE >> runs/sweep_${MODE}.status
