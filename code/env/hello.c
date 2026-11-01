// Toolchain smoke test: putchar via ecall, a mul/div, exit code.
#include "rt.h"
static void puts_(const char *s) { while (*s) rv_putchar(*s++); }
static void putu(unsigned v) { char b[12]; int n = 0; do { b[n++] = '0' + v % 10; v /= 10; } while (v); while (n) rv_putchar(b[--n]); }
volatile unsigned seed = 12345;
int main(void) { unsigned x = seed; for (int i = 0; i < 100; i++) x = x * 1103515245u + 12345u; puts_("hello x="); putu(x % 1000003u); rv_putchar('\n'); return 7; }
