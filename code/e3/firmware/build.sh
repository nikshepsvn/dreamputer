#!/bin/bash
# Build the E3 bridge firmware for QwenPU's RV32 machine (RV32IM + Zba, freestanding).
#   code/e3/firmware/build.sh [OUTDIR] [world split files...]
# Default bank (the primary one): the random-glyph drawings of test, testb and dev. For the
# conventional symbols: build.sh code/e3/build_plain results/e3/worlds/{test,testb,dev}.jsonl
# Writes OUTDIR/e3_bridge.elf and OUTDIR/e3_bridge.json
# (build id, bank hash, block addresses, sizes). BUILD_ID = first 8 hex of sha256(e3.c + bank.h
# + link.ld): any change to the program or the worlds gives a new id, and old skills are refused.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$ROOT/code/e3/build}
shift || true
FILES=("$@")
if [ ${#FILES[@]} -eq 0 ]; then
  W="$ROOT/results/e3/worlds"
  FILES=("$W/test.random_glyphs.jsonl" "$W/testb.random_glyphs.jsonl" "$W/dev.random_glyphs.jsonl")
fi
QENV="$ROOT/vendor/QwenPU/chipformer/rv/env"
LLVM=/opt/homebrew/opt/llvm/bin
LLD=/opt/homebrew/opt/lld@20/bin/ld.lld
mkdir -p "$OUT"
python3 -I "$ROOT/code/e3/gen_bank.py" "$OUT/bank.h" "${FILES[@]}"
BID=$(cat "$HERE/e3.c" "$OUT/bank.h" "$HERE/link.ld" | shasum -a 256 | cut -c1-8)
"$LLVM/clang" --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -ffreestanding \
  -fno-builtin -nostdlib -static -mno-relax -fno-pic -fno-stack-protector -Wall -Wextra \
  -DBRIDGE -DBUILD_ID="0x${BID}u" -I"$QENV" -I"$OUT" --ld-path="$LLD" -Wl,-T,"$HERE/link.ld" \
  -Wl,--no-relax -o "$OUT/e3_bridge.elf" "$QENV/crt0.S" "$HERE/e3.c"
A=$("$LLVM/llvm-nm" "$OUT/e3_bridge.elf" | awk '$3=="A"{print $1}')
B=$("$LLVM/llvm-nm" "$OUT/e3_bridge.elf" | awk '$3=="B"{print $1}')
if [ "$A" != "00003000" ] || [ "$B" != "00004400" ]; then
  echo "skill blocks moved: A=$A B=$B" >&2
  exit 1
fi
BH=$(grep BANK_HASH "$OUT/bank.h" | awk '{print $3}' | tr -d u)
SIZES=$("$LLVM/llvm-size" -A "$OUT/e3_bridge.elf" | awk '$1==".text"||$1==".rodata"||$1==".bss"{printf "\"%s\": %s, ", substr($1,2), $2}')
SHA=$(shasum -a 256 "$OUT/e3_bridge.elf" | cut -d' ' -f1)
BANKS=$(for f in "${FILES[@]}"; do printf '"%s", ' "$(basename "$f")"; done)
cat > "$OUT/e3_bridge.json" <<J
{"elf": "e3_bridge.elf", "sha256": "$SHA", "build_id": "0x$BID", "bank_hash": "$BH",
 "skill_addr": 12288, "stage_addr": 17408, "skill_bytes": 4840, "skill_version": 1,
 ${SIZES}"bank_files": [${BANKS%, }]}
J
cat "$OUT/e3_bridge.json"
