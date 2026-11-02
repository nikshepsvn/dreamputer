#!/bin/bash
# Download Qwen3.5-4B (the base model, Apache-2.0) for stage B, while stage A runs.
cd /root/dp
vendor/QwenPU/.venv/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3.5-4B', local_dir='/root/models/Qwen3.5-4B')
print('downloaded', p)
"
du -sh /root/models/Qwen3.5-4B
echo FETCH_DONE
