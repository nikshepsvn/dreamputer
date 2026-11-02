#!/bin/bash
# One bounded `lium job run` for the post-training checks: the review E5-20 null condition on
# A-dev and the samples + red-team probe (job_entry.sh step "post"). Lium removes the pod at
# the deadline or budget, whichever comes first.
#   bash code/e5/pod/post.sh WORKDIR KDDIR NAME "MODELS"
#   WORKDIR: code.tgz TREE COMMIT of the commit to run (kept apart from the running chains')
#   KDDIR:   the KD work dir (splits.tgz, the causal-conv1d wheel, out/full_<M>/runs/<M>_kd)
set -u
W=$1; K=$2; NAME=$3; MODELS=$4
WHL=causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
HERE=$(cd "$(dirname "$0")" && pwd)
ins=(--input "$W/code.tgz:/root/in_code.tgz" --input "$K/splits.tgz:/root/in_splits.tgz"
     --input "$W/TREE:/root/in_TREE" --input "$W/COMMIT:/root/in_COMMIT"
     --input "$K/$WHL:/root/$WHL" --input "$HERE/job_entry.sh:/root/in_job_entry.sh")
for M in $MODELS; do
  F=$K/out/full_$M
  [ -f "$F/runs/${M}_kd/final.pt" ] || F=$K/out/full_${M}_2
  tar czf "$W/ckpt_$M.tgz" -C "$F" "runs/${M}_kd/final.pt" || exit 2
  ins+=(--input "$W/ckpt_$M.tgz:/root/in_ckpt_$M.tgz")
done
mkdir -p "$W/out/$NAME"
echo "$(date -u +%FT%TZ) start $NAME (post $MODELS)" >> "$W/jobs.log"
lium job run "bash /root/in_job_entry.sh post '$MODELS'" --gpu RTX4090 --budget 0.50 \
  --deadline 1h --max-price-per-gpu-hour 0.40 "${ins[@]}" \
  --output "/root/out.tgz:$W/out/$NAME/out.tgz" --format json \
  > "$W/out/$NAME/job.json" 2> "$W/out/$NAME/job.err"
rc=$?
echo "$(date -u +%FT%TZ) end $NAME rc=$rc" >> "$W/jobs.log"
[ -f "$W/out/$NAME/out.tgz" ] && tar xzf "$W/out/$NAME/out.tgz" -C "$W/out/$NAME"
exit $rc
