#!/bin/bash
# vLLM prefix-caching check (bounded `lium job run`; review: prove the cache restores Qwen3.5's
# DeltaNet state). The same 5 held-out worlds (1000-1004), all conditions, refill batch 32, run
# twice on one node: prefix caching ON (mamba_cache_mode=align) then OFF. Transcripts are then
# compared turn by turn (compare_cache.py, on the Mac); the ON run logs its cache hit rate.
# Output /root/e3_out.tgz: results/e3/stageB_vllm_cache_{on,off}/ (copied back even on failure).
set -u
mkdir -p /root/dp && tar -xzf /root/e3_input.tgz -C /root/dp
cd /root/dp
ON=results/e3/stageB_vllm_cache_on
OFF=results/e3/stageB_vllm_cache_off
mkdir -p $ON $OFF
pack() { tar -czf /root/e3_out.tgz -C /root/dp "$ON" "$OFF" 2>/dev/null; }
trap pack EXIT
echo "=== start $(date -u +%FT%TZ)" | tee $ON/job.out
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee -a $ON/job.out
timeout 1500 bash -c 'uv venv -q /root/vllm_env --python 3.12 && uv pip install -q --python /root/vllm_env/bin/python "vllm==0.32.0"' \
  > $ON/vllm_install.log 2>&1 || { echo "vllm install timed out or failed" | tee -a $ON/job.out; exit 4; }
/root/vllm_env/bin/python -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)' | tee -a $ON/job.out
timeout 900 /root/vllm_env/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B', local_dir='/root/models/Qwen3.5-4B')" > $ON/fetch.log 2>&1 \
  || { echo "Qwen download timed out or failed" | tee -a $ON/job.out; exit 4; }
echo "=== setup done $(date -u +%FT%TZ)" | tee -a $ON/job.out
for MODE in on off; do
  O=results/e3/stageB_vllm_cache_$MODE
  FLAG=""
  [ "$MODE" = off ] && FLAG="--no-prefix-cache"
  /root/vllm_env/bin/python -s code/e3/harness.py --model vllm:/root/models/Qwen3.5-4B --backend mirror \
    --worlds 5 --batch-size 32 --schedule refill $FLAG \
    --practice-costs results/e3/gpu_practice/summary.json --out $O > $O/run.log 2>&1
  echo "=== $MODE harness exit $? $(date -u +%FT%TZ)" | tee -a $ON/job.out
done
