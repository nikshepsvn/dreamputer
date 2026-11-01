#!/bin/bash
cd /root/dp
while pgrep -f ckpt_check.py > /dev/null; do sleep 15; done
echo "ckpt done $(date -u +%T)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
./code/e2_run.sh
