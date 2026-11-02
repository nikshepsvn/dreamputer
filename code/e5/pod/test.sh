#!/bin/bash
# The pre-registered test evaluation, one bounded `lium job run` per model, all in parallel
# (job_entry.sh step "test"). Only after results/e5/power_gate.json is committed.
#   bash code/e5/pod/test.sh WORKDIR KDDIR N
#   WORKDIR: code.tgz TREE COMMIT of the commit to run; KDDIR as for post.sh
set -u
W=$1; K=$2; N=$3
WHL=causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)
GATE=$HERE/../../../results/e5/power_gate.json
[ -f "$GATE" ] || { echo "no power_gate.json"; exit 3; }

one() {  # M CONDS DEADLINE BUDGET
  local M=$1 C=$2 DL=$3 BUD=$4
  local ins=(--input "$W/code.tgz:/root/in_code.tgz" --input "$K/splits.tgz:/root/in_splits.tgz"
             --input "$W/TREE:/root/in_TREE" --input "$W/COMMIT:/root/in_COMMIT"
             --input "$K/$WHL:/root/$WHL" --input "$HERE/job_entry.sh:/root/in_job_entry.sh"
             --input "$GATE:/root/in_power_gate.json")
  if [ "$M" != base ]; then
    local F=$K/out/full_$M
    [ -f "$F/runs/${M}_kd/final.pt" ] || F=$K/out/full_${M}_2
    tar czf "$W/ckpt_$M.tgz" -C "$F" "runs/${M}_kd/final.pt" || return 2
    ins+=(--input "$W/ckpt_$M.tgz:/root/in_ckpt_$M.tgz")
  fi
  mkdir -p "$W/out/test_$M"
  echo "$(date -u +%FT%TZ) start test_$M ($C, n=$N)" >> "$W/jobs.log"
  lium job run "bash /root/in_job_entry.sh test $M $C $N" --gpu RTX4090 --budget "$BUD" \
    --deadline "$DL" --max-price-per-gpu-hour 0.40 "${ins[@]}" \
    --output "/root/out.tgz:$W/out/test_$M/out.tgz" --format json \
    > "$W/out/test_$M/job.json" 2> "$W/out/test_$M/job.err"
  echo "$(date -u +%FT%TZ) end test_$M rc=$?" >> "$W/jobs.log"
  [ -f "$W/out/test_$M/out.tgz" ] && tar xzf "$W/out/test_$M/out.tgz" -C "$W/out/test_$M"
}

one s2 none,correct,wrong,shuffled,null,b1 1h 0.40 &
one s1 none,correct,wrong,shuffled,null 1h 0.40 &
one text text,text_null 1.5h 0.55 &
one b2 b2 1h 0.40 &
one base base,text 1h 0.40 &
wait
echo "$(date -u +%FT%TZ) TEST_DONE" >> "$W/jobs.log"
