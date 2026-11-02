#!/bin/bash
# E5 pod setup: transformers (as the CPU prototype), fla, causal-conv1d, datasets (KD generic
# text); caches Qwen3.5-0.8B. Writes ALL_DONE to /root/install.log when finished.
cd /root/dp
{
  which nvcc; nvcc --version | tail -1; python --version
  pip install -q transformers==5.19.0 accelerate flash-linear-attention datasets 2>&1
  echo FLA_DONE
  MAX_JOBS=32 pip install -q --no-build-isolation causal-conv1d 2>&1
  echo CC_DONE
  python -c "import fla, causal_conv1d, datasets; print('imports ok', fla.__version__)"
  python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B'); AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-0.8B'); print('model cached')"
  echo ALL_DONE
} > /root/install.log 2>&1
