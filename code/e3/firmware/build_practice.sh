#!/bin/bash
# Practice-only ELFs for batched GPU practice, one per world, from a built bridge bank.
#   code/e3/firmware/build_practice.sh BUILD_DIR OUT_DIR BUDGET WORLD_ID [WORLD_ID ...]
# Uses BUILD_DIR/bank.h and the BUILD_ID recorded in BUILD_DIR/e3_bridge.json, so the skills
# they learn carry the bridge build's id and load into it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BUILD=$1
OUT=$2
BUDGET=$3
shift 3
QENV="$ROOT/vendor/QwenPU/chipformer/rv/env"
LLVM=/opt/homebrew/opt/llvm/bin
LLD=/opt/homebrew/opt/lld@20/bin/ld.lld
BID=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['build_id'])" "$BUILD/e3_bridge.json")
mkdir -p "$OUT"
for W in "$@"; do
  "$LLVM/clang" --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -ffreestanding \
    -fno-builtin -nostdlib -static -mno-relax -fno-pic -fno-stack-protector -Wall \
    -DBUILD_ID="${BID}u" -DPRACTICE_WORLD="$W" -DPRACTICE_BUDGET="$BUDGET" \
    -I"$QENV" -I"$BUILD" -I"$HERE" --ld-path="$LLD" -Wl,-T,"$HERE/link.ld" -Wl,--no-relax \
    -o "$OUT/practice_w${W}_b${BUDGET}.elf" "$QENV/crt0.S" "$HERE/practice_main.c"
done
echo "built $# practice ELFs in $OUT (build id $BID, budget $BUDGET)"
