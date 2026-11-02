#!/bin/bash
# One bounded `lium job run` step of the KD retrain (removed server-side at its deadline).
#   bash /root/in_job_entry.sh STEP [ARGS]
# Inputs /root/in_*: code.tgz (git archive), splits.tgz, TREE, COMMIT, the causal-conv1d
# wheel, and optionally generic.pt, LAMBDA, sel_<M>.json, ckpt_<M>.tgz. Writes /root/out.tgz
# (runs/ without the data cache), whatever happens.
# STEPS: lambda | sweep M COND | full M EVALCONDS (one train.py call, <= 3.5 h; evaluates if it
# finished)
set -u
STEP=$1; shift
mkdir -p /root/dp/runs && cd /root/dp
tar xzf /root/in_code.tgz && tar xzf /root/in_splits.tgz && cp /root/in_TREE TREE && cp /root/in_COMMIT COMMIT
for f in generic.pt LAMBDA; do [ -f "/root/in_$f" ] && cp "/root/in_$f" "runs/$f"; done
finish() { tar czf /root/out.tgz --exclude=runs/cache --exclude="runs/sweep_*/final.pt" --exclude="runs/kd_sel/*/final.pt" --exclude="runs/sel_*/sweep_*/final.pt" runs; }
trap finish EXIT
pip install -q transformers==5.19.0 accelerate flash-linear-attention datasets \
  /root/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl > runs/install.log 2>&1 \
  || MAX_JOBS=32 pip install -q --no-build-isolation causal-conv1d >> runs/install.log 2>&1
echo ALL_DONE > /root/install.log
python -I code/e5/pod/verify_code.py TREE >> runs/install.log 2>&1 || exit 3
source code/e5/pod/kd_lib.sh
export GENERIC=runs/generic.pt
need_kd() {  # sweep/full/lam0 must have the KD data and weight: fail loudly, never default
  [ -s "$GENERIC" ] || { echo "missing $GENERIC" >> runs/jobs.status; exit 4; }
  [ "${1:-}" = nolambda ] || [ -s runs/LAMBDA ] || { echo "missing runs/LAMBDA" >> runs/jobs.status; exit 4; }
}
case "$STEP" in
  smoke)  # a few KD steps (generic batch every 2nd step), select-set KL, a 4-world eval
    $J generic python -I code/e5/generic_text.py --out "$GENERIC"
    $J smoke_train python -I code/e5/train.py --mode s2 --train A-train --limit 4 --epochs 1 \
      --kd 1.0 --kd-every 2 --generic "$GENERIC" --tokens-per-batch 8192 --out runs/smoke
    $J smoke_kl python -I code/e5/kl_check.py --ckpt runs/smoke/final.pt --select "$GENERIC" \
      --out runs/smoke/select_kl.json
    $J smoke_eval python -I code/e5/eval.py --ckpt runs/smoke/final.pt --split A-dev --n 4 \
      --conds none,correct --out runs/smoke/eval
    ;;
  lam0)  # review E5-19: the lambda = 0 control in the identical setting as the lambda sweep
    need_kd nolambda
    O=runs/kd_sel/lam_0
    $J kdsel_0 python -I code/e5/train.py --mode s2 --train A-train --limit 600 --epochs 2 \
      --tokens-per-batch 16384 --out "$O"
    $J kdsel_0_kl python -I code/e5/kl_check.py --ckpt "$O/final.pt" --select "$GENERIC" \
      --out "$O/select_kl.json"
    ;;
  lambda)
    $J generic python -I code/e5/generic_text.py --out "$GENERIC"
    for L in 0.3 1.0 3.0; do
      O=runs/kd_sel/lam_$L
      $J "kdsel_$L" python -I code/e5/train.py --mode s2 --train A-train --limit 600 --epochs 2 \
        --kd "$L" --generic "$GENERIC" --tokens-per-batch 16384 --out "$O"
      $J "kdsel_${L}_kl" python -I code/e5/kl_check.py --ckpt "$O/final.pt" \
        --select "$GENERIC" --out "$O/select_kl.json"
    done
    python -I code/e5/select_kd.py runs/kd_sel > runs/kd_sel.log 2>&1
    ;;
  sweep)
    need_kd
    M=$1; C=$2
    export KD_LAMBDA=$(cat runs/LAMBDA)
    bash code/e5/pod/sweep.sh "$M" "$C"
    mkdir -p "runs/sel_$M" && cp -r runs/sweep_${M}_x* "runs/sel_$M/"
    python -I code/e5/select_lr.py "runs/sel_$M" "$M" "$C" > "runs/sel_$M.log" 2>&1
    ;;
  post)  # review E5-20 null condition on dev, then samples + red-team (code/e5/samples.py);
    # args: models, e.g. "s1 s2 b2"; inputs /root/in_ckpt_<M>.tgz holding runs/<M>_kd/final.pt
    CK=()
    for M in $1; do
      tar xzf "/root/in_ckpt_$M.tgz" || { echo "missing ckpt $M" >> runs/jobs.status; exit 4; }
      CK+=("runs/${M}_kd/final.pt")
      case "$M" in s1|s2) NC=null ;; text) NC=text_null ;; *) NC= ;; esac
      [ -n "$NC" ] && $J "${M}_kd_dev_null" python -I code/e5/eval.py --ckpt "runs/${M}_kd/final.pt" \
        --split A-dev --conds "$NC" --out "runs/${M}_kd/eval_dev_null"
    done
    $J "samples_${1// /_}" python -I code/e5/samples.py --ckpts "${CK[@]}" --out runs/samples
    find runs -name final.pt -delete
    ;;
  test)  # the pre-registered test evaluation: M (s1|s2|text|b2|base) CONDS N on both A splits
    # needs /root/in_power_gate.json (eval.py refuses test splits without it) and, unless
    # M = base, /root/in_ckpt_<M>.tgz; every evaluation is logged to test_eval_log.jsonl
    M=$1; C=$2; N=$3
    mkdir -p results/e5 && cp /root/in_power_gate.json results/e5/power_gate.json || exit 4
    CKA=()
    if [ "$M" != base ]; then
      tar xzf "/root/in_ckpt_$M.tgz" || { echo "missing ckpt $M" >> runs/jobs.status; exit 4; }
      CKA=(--ckpt "runs/${M}_kd/final.pt")
    fi
    for SP in A-test-world A-test-mech; do
      CC=$C; [ "$SP" = A-test-mech ] && CC=${C//,b1/}
      $J "test_${M}_$SP" python -I code/e5/eval.py "${CKA[@]}" --split "$SP" --n "$N" \
        --conds "$CC" --out "runs/test/${M}/$SP"
    done
    cp results/e5/test_eval_log.jsonl "runs/test/test_eval_log_${M}.jsonl"
    find runs -name final.pt -delete
    ;;
  full)
    need_kd
    M=$1; E=$2
    export KD_LAMBDA=$(cat runs/LAMBDA)
    [ -f "/root/in_ckpt_$M.tgz" ] && tar xzf "/root/in_ckpt_$M.tgz"
    read LL LP < <(lr "/root/in_sel_$M.json")
    $J "${M}_kd_train" python -I code/e5/train.py --mode "$M" --train A-train --epochs 2 \
      --lr-lora "$LL" --lr-proj "$LP" --tokens-per-batch 16384 --kd "$KD_LAMBDA" \
      --generic "$GENERIC" --out "runs/${M}_kd" --resume
    if [ -f "runs/${M}_kd/final.pt" ]; then
      $J "${M}_kd_dev" python -I code/e5/eval.py --ckpt "runs/${M}_kd/final.pt" --split A-dev \
        --conds "$E" --out "runs/${M}_kd/eval_dev"
      $J "${M}_kd_h5" python -I code/e5/kl_check.py --ckpt "runs/${M}_kd/final.pt" \
        --out "runs/${M}_kd/kl_h5.json"
      $J "${M}_kd_sel" python -I code/e5/kl_check.py --ckpt "runs/${M}_kd/final.pt" \
        --select "$GENERIC" --out "runs/${M}_kd/kl_select.json"
    fi
    ;;
esac
