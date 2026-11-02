#!/bin/bash
# KD retrain as bounded `lium job run` jobs (each has a budget and a deadline; Lium removes the
# pod server-side at the earlier one, even if this Mac sleeps). One step per job, every job
# < 4 GPU-h:
#   lambda                         (2 h,   $0.80)
#   then four chains in parallel:
#   s2:   sweep (1.5 h, $0.60) -> full (3 h, $1.10)
#   s1:   sweep (1.5 h, $0.60) -> full (3 h, $1.10)
#   b2:   sweep (2 h, $0.75)   -> full (3.5 h, $1.30)
#   text: sweep (3.5 h, $1.30) -> full (4 h, $1.45) -> full, resumed if needed (2.5 h, $0.90)
# Budgets sum to $9.90; with the $6.76 already spent, the worst case is $16.66 < $19.50.
#   bash code/e5/pod/orchestrate.sh WORKDIR    (WORKDIR holds code.tgz splits.tgz TREE COMMIT
#                                              and the causal-conv1d wheel)
set -u
W=$1
WHL=causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)

job() {  # NAME DEADLINE BUDGET EXTRA_INPUTS... -- STEP ARGS...
  local name=$1 dl=$2 bud=$3; shift 3
  local ins=(--input "$W/code.tgz:/root/in_code.tgz" --input "$W/splits.tgz:/root/in_splits.tgz"
             --input "$W/TREE:/root/in_TREE" --input "$W/COMMIT:/root/in_COMMIT"
             --input "$W/$WHL:/root/$WHL" --input "$HERE/job_entry.sh:/root/in_job_entry.sh")
  while [ "$1" != "--" ]; do ins+=(--input "$1"); shift; done
  shift
  mkdir -p "$W/out/$name"
  echo "$(date -u +%FT%TZ) start $name ($*)" >> "$W/jobs.log"
  lium job run "bash /root/in_job_entry.sh $*" --gpu RTX4090 --budget "$bud" --deadline "$dl" \
    --max-price-per-gpu-hour 0.40 "${ins[@]}" --output "/root/out.tgz:$W/out/$name/out.tgz" \
    --format json > "$W/out/$name/job.json" 2> "$W/out/$name/job.err"
  local rc=$?
  echo "$(date -u +%FT%TZ) end $name rc=$rc" >> "$W/jobs.log"
  [ -f "$W/out/$name/out.tgz" ] && tar xzf "$W/out/$name/out.tgz" -C "$W/out/$name"
  return $rc
}

chain() {  # M COND EVALCONDS SWEEP_DL SWEEP_BUD FULL_DL FULL_BUD
  local M=$1 C=$2 E=$3
  job "sweep_$M" "$4" "$5" "$W/generic.pt:/root/in_generic.pt" "$W/LAMBDA:/root/in_LAMBDA" \
    -- sweep "$M" "$C" || true
  local sel="$W/out/sweep_$M/runs/sel_$M/selection.json"
  [ -f "$sel" ] || { echo "no selection for $M" >> "$W/jobs.log"; return 1; }
  job "full_$M" "$6" "$7" "$W/generic.pt:/root/in_generic.pt" "$W/LAMBDA:/root/in_LAMBDA" \
    "$sel:/root/in_sel_$M.json" -- full "$M" "$E" || true
  if [ "$M" = text ] && [ ! -f "$W/out/full_text/runs/text_kd/final.pt" ]; then
    (cd "$W/out/full_text" && tar czf "$W/ckpt_text.tgz" runs/text_kd)
    job "full_text_2" 2.5h 0.90 "$W/generic.pt:/root/in_generic.pt" "$W/LAMBDA:/root/in_LAMBDA" \
      "$sel:/root/in_sel_text.json" "$W/ckpt_text.tgz:/root/in_ckpt_text.tgz" \
      -- full text "$E" || true
  fi
}

if [ -z "${CHAINS_ONLY:-}" ]; then
  job smoke 40m 0.25 -- smoke || true
  grep -q "smoke_eval exit 0" "$W/out/smoke/runs/jobs.status" 2>/dev/null || { echo "smoke failed" >> "$W/jobs.log"; exit 1; }
  job lambda 2h 0.80 -- lambda || true
  cp "$W/out/lambda/runs/generic.pt" "$W/generic.pt" && cp "$W/out/lambda/runs/LAMBDA" "$W/LAMBDA" \
    || { echo "lambda step failed" >> "$W/jobs.log"; exit 1; }
fi
[ -s "$W/generic.pt" ] && [ -s "$W/LAMBDA" ] || { echo "no generic.pt / LAMBDA" >> "$W/jobs.log"; exit 1; }
# review E5-19: the lambda = 0 control in the lambda-selection setting
[ -n "${SKIP_LAM0:-}" ] || job lam0 45m 0.25 "$W/generic.pt:/root/in_generic.pt" -- lam0 &
chain s2 correct none,correct,wrong,shuffled,b1 1.5h 0.60 3h 1.10 &
chain s1 correct none,correct,wrong,shuffled 1.5h 0.60 3h 1.10 &
chain b2 b2 b2 2h 0.75 3.5h 1.30 &
chain text text text 3.5h 1.30 4h 1.45 &
wait
echo "$(date -u +%FT%TZ) ALL_DONE" >> "$W/jobs.log"
