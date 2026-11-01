#!/bin/bash
cd /root/dp
PY=/root/dp/vendor/QwenPU/.venv/bin/python
for m in m1 m2; do
  echo "=== $m fused novx $(date -u +%T)"
  $PY -I code/e1_run.py code/build/e1_${m}_p10_s1.elf --exec fused --chunk 50000 --json results/gpu_${m}_novx_fused.json > results/gpu_${m}_novx_fused.log 2>&1
  tail -2 results/gpu_${m}_novx_fused.log
done
echo "=== vxcheck checkpoint chip-only $(date -u +%T)"
cd vendor/QwenPU && $PY -I -m chipformer.rv.vxcheck /root/dp/qwenpu /root/dp/code/build/e1_m1_p10_s1.elf /root/dp/code/build/e1_m2_p10_s1.elf --steps 200000 --chip-only > /root/dp/results/vxcheck_ckpt.log 2>&1
tail -20 /root/dp/results/vxcheck_ckpt.log
echo ALLDONE $(date -u +%T)
