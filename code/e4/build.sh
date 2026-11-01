#!/bin/bash
# Build pref.c for the chipformer RV32 machine (RV32IM + Zba, freestanding) and natively.
#   build.sh NAME [-DKNOB=value ...]   ->  code/e4/bin/NAME.elf and code/e4/bin/NAME.native
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CC=/opt/homebrew/opt/llvm/bin/clang
LLD=/opt/homebrew/opt/lld@20/bin/ld.lld
NAME=$1; shift
mkdir -p "$HERE/bin"
$CC --target=riscv32-unknown-elf -march=rv32im_zba -mabi=ilp32 -O2 -mno-relax \
  -ffreestanding -nostdlib -fno-pic -fno-stack-protector -Wall -Werror -Wno-unused-function -Wno-unused-variable "$@" \
  --ld-path="$LLD" -Wl,-T,"$HERE/link.ld" -Wl,--no-relax \
  -o "$HERE/bin/$NAME.elf" "$HERE/crt0.S" "$HERE/pref.c"
/usr/bin/clang -O2 -Wall -Werror -Wno-unused-function -Wno-unused-variable -DNATIVE "$@" -o "$HERE/bin/$NAME.native" "$HERE/pref.c"
