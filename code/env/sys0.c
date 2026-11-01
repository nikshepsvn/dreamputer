// Minimal libc-free runtime for the QwenPU RV32 machine: exit (ecall 93), memset, memcpy.
// The compiler may emit calls to memset/memcpy for struct copies and zeroing even with
// -fno-builtin, so they must exist.
#include "rt.h"
typedef unsigned int size_t;

void exit(int code) { for (;;) rv_ecall2(93, code, 0, 0); }

void *memset(void *d, int c, size_t n) {
    unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}

void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}
