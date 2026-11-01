#!/bin/bash
# E5 lr sweep (DESIGN.md §5 "equal tuning"): one model type, 3 learning-rate scales, 10% of
# A-train (600 worlds, both budgets), 2 epochs each; then each checkpoint is evaluated on the
# first 100 A-dev worlds under its own condition.
#   bash code/e5/pod/sweep.sh MODE COND
#   MODE s1|s2|text|b2; COND the condition it is selected on (correct|text|b2)
# Selection rule (fixed before any sweep ran): the highest mean of T1, T2 and T4 accuracy on
# those 100 dev worlds; ties go to the smaller scale. Base lrs: LoRA 1e-4, P 1e-3.
set -u
MODE=$1; COND=$2
cd /root/dp
export PYTHONUNBUFFERED=1
export E5_COMMIT=$(cat COMMIT)
python -I code/e5/pod/verify_code.py TREE || exit 1
for S in 0.5 1 2; do
  LL=$(python -c "print(1e-4*$S)"); LP=$(python -c "print(1e-3*$S)")
  OUT=runs/sweep_${MODE}_x${S}
  python -I code/e5/train.py --mode "$MODE" --train A-train --limit 600 --epochs 2 \
    --lr-lora "$LL" --lr-proj "$LP" --tokens-per-batch 16384 --out "$OUT" > "$OUT.log" 2>&1
  echo "train $MODE x$S exit $?" >> runs/sweep_${MODE}.status
  python -I code/e5/eval.py --ckpt "$OUT/final.pt" --split A-dev --n 100 --conds "$COND" \
    --out "$OUT/eval_dev100" > "$OUT.eval.log" 2>&1
  echo "eval $MODE x$S exit $?" >> runs/sweep_${MODE}.status
done
echo SWEEP_DONE >> runs/sweep_${MODE}.status
