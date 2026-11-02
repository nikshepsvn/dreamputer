#!/bin/bash
# One full stage B job as a bounded `lium job run` (rent, run, copy back, remove the pod: the
# removal at the budget/deadline is scheduled server-side, so it holds even if the Mac sleeps).
#   env: JOB=1..4  (40 held-out worlds each, in id order: 1: 1000-1039, 2: 1040-1079,
#        3: 1080-1119, 4: 1120-1159), refill, batch 8, condition 2 batch 4
# Input /root/e3_input.tgz: vendor/QwenPU (no .venv), code/, results/e3/{worlds,gpu_practice/summary.json}
# and, to resume, results/e3/stageB_full_r_jobN/ from an earlier attempt.
# Output /root/e3_out.tgz: results/e3/stageB_full_r_jobN/ + logs (copied back even on failure).
set -u
mkdir -p /root/dp && tar -xzf /root/e3_input.tgz -C /root/dp
cd /root/dp
OUT=stageB_full_r3_job$JOB
SKIP=$(( (JOB - 1) * 40 ))
if [ -e "results/e3/$OUT/episodes_partial.jsonl" ]; then  # fresh unless resuming on purpose
  [ "${RESUME:-0}" = 1 ] || { echo "refusing: partial results present for $OUT"; exit 3; }
fi
mkdir -p results/e3/$OUT
pack() { tar -czf /root/e3_out.tgz -C /root/dp "results/e3/$OUT" results/e3/pod 2>/dev/null; }
trap pack EXIT
# a slow node must not eat the job's budget in setup (one spent >52 min in uv sync): give up
# after 25 min; the job then ends and the pod is removed
timeout 1500 bash code/e3/pod/setup.sh > results/e3/$OUT/setup.log 2>&1 \
  || { echo "setup timed out or failed"; exit 4; }
timeout 600 bash code/e3/pod/fla_setup.sh > results/e3/$OUT/fla.log 2>&1 \
  || { echo "fla setup timed out or failed"; exit 4; }
timeout 900 bash code/e3/pod/fetch_qwen.sh > results/e3/$OUT/fetch.log 2>&1 \
  || { echo "Qwen download timed out or failed"; exit 4; }
grep -E "fast=|SETUP_DONE|FETCH_DONE" results/e3/$OUT/*.log
bash code/e3/pod/stage_b.sh "$OUT" 40 8 "$SKIP" 4 2>&1 | tee results/e3/$OUT/job.out
