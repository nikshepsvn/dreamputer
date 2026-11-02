#!/bin/bash
# One full stage B job as a bounded `lium job run` (rent, run, copy back, remove the pod: the
# removal at the budget/deadline is scheduled server-side, so it holds even if the Mac sleeps).
#   env: JOB=1|2   (1: held-out worlds 1000-1079; 2: 1080-1159), batch 8, condition 2 batch 4
# Input /root/e3_input.tgz: vendor/QwenPU (no .venv), code/, results/e3/{worlds,gpu_practice/summary.json}
# and, to resume, results/e3/stageB_full_r_jobN/ from an earlier attempt.
# Output /root/e3_out.tgz: results/e3/stageB_full_r_jobN/ + logs (copied back even on failure).
set -u
mkdir -p /root/dp && tar -xzf /root/e3_input.tgz -C /root/dp
cd /root/dp
OUT=stageB_full_r2_job$JOB
SKIP=$(( (JOB - 1) * 80 ))
mkdir -p results/e3/$OUT
pack() { tar -czf /root/e3_out.tgz -C /root/dp "results/e3/$OUT" results/e3/pod 2>/dev/null; }
trap pack EXIT
bash code/e3/pod/setup.sh > results/e3/$OUT/setup.log 2>&1
bash code/e3/pod/fla_setup.sh > results/e3/$OUT/fla.log 2>&1
bash code/e3/pod/fetch_qwen.sh > results/e3/$OUT/fetch.log 2>&1
grep -E "fast=|SETUP_DONE|FETCH_DONE" results/e3/$OUT/*.log
bash code/e3/pod/stage_b.sh "$OUT" 80 8 "$SKIP" 4 2>&1 | tee results/e3/$OUT/job.out
