#!/bin/bash
# E2 learners: lava 8x5, 10 dreams/step, seeds 1..64. Each is a cost build (EVAL=0) trained for
# solved_ep + 4 episodes, where solved_ep comes from a native run of the same seed (EVAL=1).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=/opt/homebrew/opt/llvm/bin:/opt/homebrew/opt/lld@20/bin:$PATH
P1="$HERE/phase1"; OUT="$HERE/build/e2"; mkdir -p "$OUT"
echo "seed,solved_ep,episodes" > "$OUT/seeds.csv"
for s in $(seq 1 64); do
  gcc -O2 -DNATIVE -DMAZE=1 -DNPLAN=10 -DEPISODES=300 -DSEED=$s -o "$OUT/nat" "$P1/learner.c"
  ep=$("$OUT/nat" | awk '/^solved_at_episode/{print $2}')
  [ "$ep" -gt 0 ]
  "$P1/build_rv.sh" "$OUT/m1_p10_s$s.elf" -DMAZE=1 -DNPLAN=10 -DSEED=$s -DEPISODES=$((ep+4)) -DEVAL=0 2>/dev/null
  echo "$s,$ep,$((ep+4))" >> "$OUT/seeds.csv"
done
rm -f "$OUT/nat"
