#!/bin/bash
# Review E5-11 follow-up: the RV32 write_readout() vs data.readout() check on EVERY test world
# (budget 800, the primary test budget), in banks of 250 (E3's DROM bank limit), one process per
# split, at low priority.  -> results/e5/readout_check/SPLIT_LO-HI.json
cd "$(dirname "$0")/../.."
# Run from the repo root (cd above); override PY to use another interpreter.
PY="${PY:-vendor/QwenPU/.venv/bin/python}"
mkdir -p results/e5/readout_check
for SPLIT in A-test-world A-test-mech B-test-mech; do
  (
    for LO in 0 250 500 750; do
      HI=$((LO + 250))
      nice -n 10 $PY -I code/e5/readout_check.py --splits "$SPLIT:$LO-$HI" --budget 800 \
        --json "results/e5/readout_check/${SPLIT}_${LO}-${HI}.json" \
        > "results/e5/readout_check/${SPLIT}_${LO}-${HI}.log" 2>&1
    done
  ) &
done
wait
echo ALL_CHECKS_DONE
