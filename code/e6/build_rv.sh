#!/bin/bash
# Build code/e6/learner.c for the chipformer RV32 machine (RV32IM + Zba, freestanding).
#   build_rv.sh OUT.elf [-DKNOB=value ...]      (-DFUSED=1 uses the TDQ instruction)
# Same flags as code/phase1/build_rv.sh, with the toolchain pinned (Homebrew clang 21 + lld 20).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CC=${CC:-/opt/homebrew/opt/llvm/bin/clang}
LLD=${LLD:-/opt/homebrew/opt/lld@20/bin/ld.lld}
OUT=$1; shift
"$CC" --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -mno-relax \
  -ffreestanding -nostdlib -fno-pic -fno-stack-protector -Wall "$@" \
  --ld-path="$LLD" -Wl,-T,"$HERE/link.ld" -Wl,--no-relax \
  -o "$OUT" "$HERE/crt0.S" "$HERE/learner.c"
