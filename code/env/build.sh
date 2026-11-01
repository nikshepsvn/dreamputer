#!/bin/bash
# Build a bare-metal ELF for the QwenPU RV32 machine with Homebrew clang + lld.
#   code/env/build.sh OUT.elf SRC.c [more.c ...] [-DFLAGS]
# Uses QwenPU's crt0.S / rom.ld / rt.h. No libc: programs supply memset/memcpy themselves.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
QENV="$HERE/../../vendor/QwenPU/chipformer/rv/env"
CC=/opt/homebrew/opt/llvm/bin/clang
LLD=/opt/homebrew/opt/lld@20/bin/ld.lld
OUT=$1; shift
$CC --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -ffreestanding -fno-builtin \
  -nostdlib -static -mno-relax -I"$QENV" -I"$HERE" --ld-path="$LLD" -T"$QENV/rom.ld" \
  -o "$OUT" "$QENV/crt0.S" "$@"
