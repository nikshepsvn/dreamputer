#!/bin/bash
# Build learner.c for the chipformer RV32 machine (RV32IM + Zba, freestanding).
#   build_rv.sh OUT.elf [-DKNOB=value ...]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$1; shift
clang --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -mno-relax \
  -ffreestanding -nostdlib -fno-pic -fno-stack-protector -Wall "$@" \
  -fuse-ld=lld -Wl,-T,"$HERE/link.ld" -Wl,--no-relax \
  -o "$OUT" "$HERE/crt0.S" "$HERE/learner.c"
