# Startup for the chipformer RV32 machine (same contract as the repo's crt0): the host sets sp,
# the snapshot holds .data and a zeroed .bss; main's return value goes to exit (ecall a7 = 93).
    .section .text.init
    .globl _start
_start:
    call main
    li a7, 93
    ecall
1:  j 1b
