#!/bin/bash
# vLLM smoke job (bounded `lium job run`): does Qwen3.5-4B run under vLLM with prefix caching,
# and how fast is the harness? 5 held-out worlds (1000-1004), all conditions, refill, batch 32.
# Input /root/e3_input.tgz (code/, results/e3/{worlds,gpu_practice/summary.json}).
# Output /root/e3_out.tgz: results/e3/stageB_vllm_smoke/ (copied back even on failure).
set -u
mkdir -p /root/dp && tar -xzf /root/e3_input.tgz -C /root/dp
cd /root/dp
OUT=results/e3/stageB_vllm_smoke
mkdir -p $OUT
pack() { tar -czf /root/e3_out.tgz -C /root/dp "$OUT" 2>/dev/null; }
trap pack EXIT
echo "=== start $(date -u +%FT%TZ)" | tee $OUT/job.out
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee -a $OUT/job.out
# vLLM in its own venv (pinned); give up after 25 min if the node's network is slow
timeout 1500 bash -c 'uv venv -q /root/vllm_env --python 3.12 && uv pip install -q --python /root/vllm_env/bin/python "vllm==0.32.0"' \
  > $OUT/vllm_install.log 2>&1 || { echo "vllm install timed out or failed" | tee -a $OUT/job.out; exit 4; }
/root/vllm_env/bin/python -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)' | tee -a $OUT/job.out
timeout 900 /root/vllm_env/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B', local_dir='/root/models/Qwen3.5-4B')" > $OUT/fetch.log 2>&1 \
  || { echo "Qwen download timed out or failed" | tee -a $OUT/job.out; exit 4; }
echo "=== setup done $(date -u +%FT%TZ)" | tee -a $OUT/job.out
/root/vllm_env/bin/python -s code/e3/harness.py --model vllm:/root/models/Qwen3.5-4B --backend mirror \
  --worlds 5 --batch-size 32 --schedule refill \
  --practice-costs results/e3/gpu_practice/summary.json --out $OUT > $OUT/run.log 2>&1
echo "=== harness exit $? $(date -u +%FT%TZ)" | tee -a $OUT/job.out
grep -E '"progress"' $OUT/run.log | tail -3 | tee -a $OUT/job.out
