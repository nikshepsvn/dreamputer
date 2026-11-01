#!/bin/bash
cd /root/dp
PY=vendor/QwenPU/.venv/bin/python
for m in m1 m2; do for ex in fused triton; do
  echo "=== $m $ex $(date -u +%T)"
  $PY -I code/e1_run.py code/build/e1_${m}_p10_s1.elf --vx --exec $ex --chunk 50000 --json results/gpu_${m}_vx_${ex}.json > results/gpu_${m}_vx_${ex}.log 2>&1
  tail -3 results/gpu_${m}_vx_${ex}.log
done; done
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv > results/gpu_info.csv
echo ALLDONE $(date -u +%T)
