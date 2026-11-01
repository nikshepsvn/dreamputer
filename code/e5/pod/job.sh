#!/bin/bash
# Run one E5 job on the pod on verified, committed code:  bash code/e5/pod/job.sh NAME CMD...
# -> runs/NAME.log, and a line "NAME exit N" in runs/jobs.status
set -u
NAME=$1; shift
cd /root/dp
export PYTHONUNBUFFERED=1
export E5_COMMIT=$(cat COMMIT)
mkdir -p runs
if ! python -I code/e5/pod/verify_code.py TREE > "runs/$NAME.log" 2>&1; then
  echo "$NAME exit verify_failed" >> runs/jobs.status
  exit 1
fi
"$@" >> "runs/$NAME.log" 2>&1
echo "$NAME exit $?" >> runs/jobs.status
