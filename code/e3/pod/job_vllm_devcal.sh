#!/bin/bash
# Dev calibration of the turn budget (bounded `lium job run`; review: confirm max_new on DEV
# worlds, never on held-out ones): 20 dev worlds (2000-2019), all conditions, vLLM, 1,536 tokens.
# Reports truncation per condition. Never a result.
# Output /root/e3_out.tgz: results/e3/stageB_vllm_devcal/ (copied back even on failure).
set -u
mkdir -p /root/dp && tar -xzf /root/e3_input.tgz -C /root/dp
cd /root/dp
OUT=results/e3/stageB_vllm_devcal
mkdir -p $OUT
pack() { tar -czf /root/e3_out.tgz -C /root/dp "$OUT" 2>/dev/null; }
trap pack EXIT
echo "=== start $(date -u +%FT%TZ)" | tee $OUT/job.out
timeout 1500 bash -c 'uv venv -q /root/vllm_env --python 3.12 && uv pip install -q --python /root/vllm_env/bin/python "vllm==0.32.0"' \
  > $OUT/vllm_install.log 2>&1 || { echo "vllm install timed out or failed" | tee -a $OUT/job.out; exit 4; }
timeout 900 /root/vllm_env/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B', local_dir='/root/models/Qwen3.5-4B')" > $OUT/fetch.log 2>&1 \
  || { echo "Qwen download timed out or failed" | tee -a $OUT/job.out; exit 4; }
echo "=== setup done $(date -u +%FT%TZ)" | tee -a $OUT/job.out
/root/vllm_env/bin/python -s code/e3/harness.py --model vllm:/root/models/Qwen3.5-4B --backend mirror \
  --splits dev --calibration --worlds 20 --batch-size 32 --schedule refill --out $OUT > $OUT/run.log 2>&1
echo "=== harness exit $? $(date -u +%FT%TZ)" | tee -a $OUT/job.out
