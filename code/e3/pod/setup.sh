#!/bin/bash
# E3 GPU pod setup (Lium, 1x RTX 4090). Layout as in E1/E2: /root/dp with vendor/QwenPU (synced
# from the local pinned clone, QwenPU @ 5af1fc0, without its .venv), code/, results/e3/.
set -euo pipefail
cd /root/dp/vendor/QwenPU
uv sync --extra hf > /root/dp/uv_sync.log 2>&1
tail -2 /root/dp/uv_sync.log
.venv/bin/python -c 'import torch, triton, transformers; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(), "triton", triton.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
mkdir -p /root/dp/results/e3/pod
{
  echo "date_utc: $(date -u +%FT%TZ)"
  .venv/bin/python -c 'import torch, triton, transformers; print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__, "transformers", transformers.__version__)'
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "vendor QwenPU: synced from the local clone pinned at 5af1fc0 (RESULTS.md)"
  echo "nproc: $(nproc)"
} > /root/dp/results/e3/pod/env.txt
echo SETUP_DONE
