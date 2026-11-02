#!/bin/bash
# Launch one E3 GPU job as a bounded Lium job (run from the repo root, on the Mac):
#   code/e3/pod/launch_job.sh TAG INPUT_TGZ [SCRIPT=code/e3/pod/job_b.sh] [DEADLINE=225m] [BUDGET=1.6] [JOB=TAG] [CACHE=on]
# Rents 1x RTX4090 (<= $0.40/h), uploads the input tarball and SCRIPT, runs it, copies
# /root/e3_out.tgz back (also on failure or timeout), removes the pod. Removal at the budget or
# deadline is scheduled server-side, so it holds if this Mac sleeps. The Lium job record goes to
# results/e3/stageB_retry_dl/<TAG>_lium.json.
set -u
TAG=$1
IN=$2
SCRIPT=${3:-code/e3/pod/job_b.sh}
DEADLINE=${4:-225m}
BUDGET=${5:-1.6}
JOB=${6:-$TAG}
CACHE=${7:-unset}  # vLLM jobs must pass on|off explicitly (from the pre-registered check)
D=results/e3/stageB_retry_dl
mkdir -p "$D"
lium job run "bash /root/job.sh" --gpu RTX4090 --budget "$BUDGET" --deadline "$DEADLINE" \
  --max-price-per-gpu-hour 0.40 --env "JOB=$JOB" --env "CACHE=$CACHE" \
  --input "$IN:/root/e3_input.tgz" --input "$SCRIPT:/root/job.sh" \
  --output "/root/e3_out.tgz:$D/${TAG}_out.tgz" --format json \
  > "$D/${TAG}_lium.json" 2> "$D/${TAG}_lium.err"
echo "lium job $TAG exit $?"
