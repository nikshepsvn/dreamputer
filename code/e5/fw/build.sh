#!/bin/bash
# Build the E5 readout firmware for the chipformer RV32 machine and natively.
#   code/e5/fw/build.sh OUTDIR NAME [-DKNOB=value ...]
# -> OUTDIR/NAME.elf (RV32IM+Zba, phase-1 link map) and OUTDIR/NAME.native
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P1="$HERE/../../phase1"
CC=/opt/homebrew/opt/llvm/bin/clang
LLD=/opt/homebrew/opt/lld@20/bin/ld.lld
OUT=$1; NAME=$2; shift 2
mkdir -p "$OUT"
$CC --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -mno-relax \
  -ffreestanding -nostdlib -fno-pic -fno-stack-protector -Wall "$@" \
  --ld-path="$LLD" -Wl,-T,"$P1/link.ld" -Wl,--no-relax \
  -o "$OUT/$NAME.elf" "$P1/crt0.S" "$HERE/readout_fw.c"
cc -O2 -DNATIVE "$@" -o "$OUT/$NAME.native" "$HERE/readout_fw.c"
