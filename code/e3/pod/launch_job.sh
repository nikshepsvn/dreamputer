#!/bin/bash
# Launch one full stage B job as a bounded Lium job (run from the repo root, on the Mac):
#   code/e3/pod/launch_job.sh JOB INPUT_TGZ
# Rents 1x RTX4090 (<= $0.40/h), uploads the input tarball and job_b.sh, runs it, copies
# /root/e3_out.tgz back (also on failure or timeout), removes the pod. Removal at the budget or
# deadline is scheduled server-side, so it holds if this Mac sleeps. Writes the Lium job record
# to results/e3/stageB_retry_dl/jobN_lium.json.
set -u
JOB=$1
IN=$2
D=results/e3/stageB_retry_dl
mkdir -p "$D"
lium job run "bash /root/job_b.sh" --gpu RTX4090 --budget 1.6 --deadline 3h45m \
  --max-price-per-gpu-hour 0.40 --env "JOB=$JOB" \
  --input "$IN:/root/e3_input.tgz" --input "code/e3/pod/job_b.sh:/root/job_b.sh" \
  --output "/root/e3_out.tgz:$D/job${JOB}_out.tgz" --format json \
  > "$D/job${JOB}_lium.json" 2> "$D/job${JOB}_lium.err"
echo "lium job $JOB exit $?"
