#!/bin/bash
# Full stage B, one part of the pre-declared partition (bounded `lium job run`, run in parallel):
#   env JOB=1..4: worlds 1000-1039 | 1040-1079 | 1080-1119 | 1120-1159 (held-out, id order)
#   env CACHE=on|off: vLLM prefix caching, as decided by the pre-registered serving check
# Same serving settings and batch layout in every part (vLLM 0.32.0, greedy, max_new 1,536,
# refill batch 32); merged by aggregate_stage_b.py, which refuses mixed settings.
# Output /root/e3_out.tgz: results/e3/stageB_full_v_jobN/ (copied back even on failure).
set -u
mkdir -p /root/dp && tar -xzf /root/e3_input.tgz -C /root/dp
cd /root/dp
OUT=results/e3/stageB_full_v_job$JOB
SKIP=$(( (JOB - 1) * 40 ))
case "${CACHE:-unset}" in  # no default: the pre-registered serving check decides
  on) FLAG="" ;;
  off) FLAG="--no-prefix-cache" ;;
  *) echo "CACHE must be on or off (got '${CACHE:-unset}')"; exit 5 ;;
esac
mkdir -p $OUT
pack() { tar -czf /root/e3_out.tmp.tgz -C /root/dp "$OUT" 2>/dev/null && mv /root/e3_out.tmp.tgz /root/e3_out.tgz; }
# repack every 2 min: if the deadline kills the pod, the latest saved episodes are still copied
# back (jobs 2 and 3 of the first full run lost everything that way). The loop must be killed on
# exit and must not hold stdout: in the re-run it kept the job alive ~40 min past harness exit.
( while true; do sleep 120; pack; done ) >/dev/null 2>&1 &
REPACK=$!
trap 'kill $REPACK 2>/dev/null; pack' EXIT
echo "=== start $(date -u +%FT%TZ) job=$JOB skip=$SKIP cache=$CACHE" | tee $OUT/job.out
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee -a $OUT/job.out
timeout 1500 bash -c 'uv venv -q /root/vllm_env --python 3.12 && uv pip install -q --python /root/vllm_env/bin/python "vllm==0.32.0"' \
  > $OUT/vllm_install.log 2>&1 || { echo "vllm install timed out or failed" | tee -a $OUT/job.out; exit 4; }
timeout 900 /root/vllm_env/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B', local_dir='/root/models/Qwen3.5-4B')" > $OUT/fetch.log 2>&1 \
  || { echo "Qwen download timed out or failed" | tee -a $OUT/job.out; exit 4; }
echo "=== setup done $(date -u +%FT%TZ)" | tee -a $OUT/job.out
/root/vllm_env/bin/python -s code/e3/harness.py --model vllm:/root/models/Qwen3.5-4B --backend mirror \
  --worlds 40 --skip $SKIP --batch-size 32 --schedule refill $FLAG \
  --practice-costs results/e3/gpu_practice/summary.json --out $OUT > $OUT/run.log 2>&1
echo "=== harness exit $? $(date -u +%FT%TZ)" | tee -a $OUT/job.out
