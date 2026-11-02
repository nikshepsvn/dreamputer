#!/bin/bash
# E3 GPU stage B on the pod: real Qwen3.5-4B (bf16, transformers, "alongside") plays the five
# conditions; tools on the bit-exact mirror; then every tool call is replayed on ref.py.
#   stage_b.sh OUT_NAME N_WORLDS BATCH_SIZE [SKIP] [BATCH_SIZE_TEXT_EXP] [SCHEDULE=refill]
# Resumable: re-running the same command continues from OUT/episodes_partial.jsonl.
cd /root/dp
PY=vendor/QwenPU/.venv/bin/python
OUT=results/e3/$1
N=$2
BS=$3
SKIP=${4:-0}
BSX=${5:-0}
SCHED=${6:-refill}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation (job 1 OOM)
mkdir -p "$OUT"
echo "=== stage B $1 start $(date -u +%FT%TZ) worlds=$N batch=$BS"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
# fast DeltaNet kernels (fla, installed apart in /root/fla_pkgs by fla_setup.sh): -I would ignore
# PYTHONPATH, so this one run uses -s (no user site) instead; the kernels used are logged in
# summary.json (batch_layout.model.deltanet_kernels)
PYTHONPATH=/root/fla_pkgs $PY -s code/e3/harness.py --model hf:/root/models/Qwen3.5-4B --backend mirror --worlds "$N" --skip "$SKIP" --batch-size-text-exp "$BSX" --schedule "$SCHED" \
  --batch-size "$BS" --practice-costs results/e3/gpu_practice/summary.json --out "$OUT" \
  > "$OUT/run.log" 2>&1
echo "=== harness exit $? $(date -u +%FT%TZ)"
$PY -I code/e3/replay_ref.py "$OUT" --jobs 24 > "$OUT/replay_ref.log" 2>&1
echo "=== replay exit $? $(date -u +%FT%TZ)"
grep -E '"(worlds_all_match|calls_replayed|worlds)"' "$OUT/replay_ref.log"
echo STAGE_B_DONE
