#!/bin/bash
# E3 GPU stage A on the pod: batched practice for the 160 held-out worlds (test + testb), QwenPU vx
# circuit, Triton Executor2, B = 32, every row checked against its own ref.py trace, circuit
# read-back of each batch's longest row, and B = 1 calibration on 2 worlds (fused).
cd /root/dp
PY=vendor/QwenPU/.venv/bin/python
echo "=== stage A start $(date -u +%FT%TZ)"
$PY -I code/e3/gpu_practice.py --worlds 1000-1099,1100-1159 --budget 800 --batch 32 \
  --exec triton --vx --prebuilt --jobs 24 --alone 2 --alone-exec fused \
  --out results/e3/gpu_practice > results/e3/gpu_practice/run.log 2>&1
echo "=== stage A exit $? $(date -u +%FT%TZ)"
grep -E '"(all_exact|all_outputs_match|all_readbacks_equal|gpu_seconds_total)"' results/e3/gpu_practice/summary.json
echo STAGE_A_DONE
