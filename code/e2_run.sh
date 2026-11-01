#!/bin/bash
# E2 on the pod: B = 1, 8, 32, 64 learners (8x5, 10 dreams, seeds 1..B).
# Main: QwenPU's vx circuit, fused and Triton Executor2. Extra: the non-vx 11-layer core, fused.
cd /root/dp
PY=vendor/QwenPU/.venv/bin/python
ELFS=$(for s in $(seq 1 64); do echo code/build/e2/m1_p10_s$s.elf; done)
mkdir -p results/e2
run() {  # tag, args...
  local tag=$1; shift
  echo "=== $tag $(date -u +%T)"
  $PY -I code/e2_batch.py $ELFS "$@" --json results/e2/$tag.json > results/e2/$tag.log 2>&1
  grep -E '"(batch|all_exact|useful_tok_per_s|row_tok_per_s|ms_per_step)"' results/e2/$tag.log | tr -d '\n'; echo
}
for B in 1 8 32 64; do
  run vx_fused_B$B --batch $B --vx --exec fused
  run vx_triton_B$B --batch $B --vx --exec triton
done
for B in 1 8 32 64; do run novx_fused_B$B --batch $B --exec fused; done
echo ALLDONE $(date -u +%T)
