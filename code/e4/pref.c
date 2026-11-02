/* Dreamputer E4 (CPU stage): learning a person's writing-style preferences with a fixed-point
 * contextual bandit, on the chipformer RV32 machine (RV32IM + Zba, no FPU, no libc) from
 * Divyansh Agrawal's QwenPU, and natively (-DNATIVE) for byte-identity checks.
 *
 * Situations (8): recipient {manager, teammate, client, friend} x urgency {normal, urgent}.
 * Styles (8 arms): {formal, casual} x {short, long} x {bullets, prose}; arm = f<<2 | l<<1 | b.
 *
 * Simulated user (its own RNG stream, so every algorithm sees the same situations and the same
 * acceptance draws: common random numbers):
 *   - a hidden preferred style per situation: a per-user default style, and each situation
 *     independently keeps the default (prob 1/2) or prefers one of the other 7 styles;
 *   - situation frequencies are fixed (FREQ below, percent);
 *   - accept with prob 3482/4096 (0.8501) if the draft is in the preferred style, else
 *     819/4096 (0.1999);
 *   - drift: at interaction N/2 the preference of situation DRIFT_SIT changes to one of the
 *     other 7 styles (drawn at start from the user stream).
 *
 * Learners (-DALGO=):
 *   0 random style          1 fixed: the user's most common preferred style (hindsight: it is
 *   2 Thompson sampling       read from the hidden table, frequency weighted, pre-drift)
 *   3 UCB1                  4 oracle (knows the table, including the drift)
 *   CTX=0 makes 2/3 context-free (one count table for all situations).
 *   DECAY = gamma in Q12 (4096 = no decay): on each visit to a situation, all of that
 *   situation's counts are multiplied by gamma before the new observation is added.
 *
 * Fixed point: counts in Q8 (256 = one observation), means/samples in Q12. Thompson sampling
 * draws from a normal approximation of each arm's Beta(1 + s, 1 + f) posterior (same mean and
 * variance), with the normal noise from an Irwin-Hall sum of 4 uniforms; UCB1 uses
 * mean + sqrt(C * 2 ln T / n) with a piecewise-linear log2. Both are approximations of the
 * textbook rules, and stated as such.
 *
 * Seed: the host writes it into cfg_seed (RAM 0x100, section .cfg) before the run; natively it
 * is argv[1]. Output: one byte per interaction, 'a' + (correct | accepted << 1 | in_drift_sit << 2),
 * then a summary and the learned table in words (the inspectable part).
 *
 * Function prefixes are used by the token-attribution runner: L_ = learner, U_ = user simulator.
 *
 * Skill block (.persist at 0x5000): header {magic "E4PF", format version, task, NS, NA, ALGO,
 * DECAY, user id} then the counts. MODE=1 is a recall-only build: it checks the header and
 * refuses a mismatch (wrong task / format / user), then acts greedily with no learning.
 */
#include <stdint.h>

#ifndef ALGO
#define ALGO 2
#endif
#ifndef CTX
#define CTX 1
#endif
#ifndef DECAY
#define DECAY 4096
#endif
#ifndef UCB_C
#define UCB_C 256 /* Q8: 256 = the textbook sqrt(2 ln T / n) */
#endif
#ifndef N
#define N 1000
#endif
#ifndef DRIFT_SIT
#define DRIFT_SIT 2 /* teammate/normal, the most frequent situation */
#endif
#ifndef MODE
#define MODE 0
#endif
#ifndef NOCHECK
#define NOCHECK 0
#endif
#if N > 2000
#error "Q8 counts and (A << 12) / n need counts below 2^19 / 256 = 2048"
#endif

#define NS 8
#define NA 8
#define FORMAT_VERSION 1
#define TASK_ID 0x45340001u /* "E4", task 1: email style preferences */
#define P_PREF 3482         /* 0.8501 in Q12 */
#define P_OTHER 819         /* 0.1999 in Q12 */

/* ---------- output ---------- */
#ifdef NATIVE
#include <stdio.h>
#include <stdlib.h>
static void out(char c) { putchar(c); }
static uint32_t cfg_seed;
#else
static inline long ecall3(long n, long a0) {
    register long r0 __asm__("a0") = a0;
    register long r7 __asm__("a7") = n;
    __asm__ volatile("ecall" : "+r"(r0) : "r"(r7) : "memory");
    return r0;
}
static void out(char c) { ecall3(1, (unsigned char)c); }
void *memset(void *d, int c, unsigned n) {
    unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
void *memcpy(void *d, const void *s, unsigned n) {
    unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}
volatile uint32_t cfg_seed __attribute__((section(".cfg"))) = 1;
#endif

static void puts_(const char *s) { while (*s) out(*s++); }
static void puti(int v) {
    char b[12];
    int i = 0;
    unsigned u = v < 0 ? (unsigned)(-v) : (unsigned)v;
    if (v < 0) out('-');
    do { b[i++] = (char)('0' + u % 10); u /= 10; } while (u);
    while (i) out(b[--i]);
}
static void putp(uint32_t q12) { /* a Q12 probability as 0.xx */
    uint32_t c = (q12 * 100 + 2048) >> 12;
    if (c >= 100) { puts_("1.00"); return; }
    puts_("0."); out((char)('0' + c / 10)); out((char)('0' + c % 10));
}

static const char *const RECIP[4] = {"manager", "teammate", "client", "friend"};
static const char *const URG[2] = {"normal", "urgent"};
static void put_sit(int s) { puts_(RECIP[s >> 1]); out('/'); puts_(URG[s & 1]); }
static void put_style(int k) {
    puts_(k & 4 ? "casual " : "formal ");
    puts_(k & 2 ? "long " : "short ");
    puts_(k & 1 ? "prose" : "bullets");
}

/* situation s = recipient << 1 | urgent; percent of interactions */
static const uint8_t FREQ[NS] = {15, 5, 25, 10, 15, 5, 20, 5};

/* ---------- simulated user ---------- */
static uint32_t us; /* the user's RNG */
static uint8_t pref[NS], drift_to;

static uint32_t __attribute__((noinline)) U_rng(void) {
    us ^= us << 13; us ^= us >> 17; us ^= us << 5;
    return us;
}
static void __attribute__((noinline)) U_init(uint32_t seed) {
    us = seed * 2654435761u ^ 0x9E3779B9u;
    if (!us) us = 1;
    for (int i = 0; i < 4; i++) U_rng();
    uint32_t base = U_rng() % NA;
    for (int s = 0; s < NS; s++) {
        uint32_t r = U_rng();
        pref[s] = (uint8_t)((r >> 16) & 1 ? base : (base + 1 + r % 7) % NA);
    }
    drift_to = (uint8_t)((pref[DRIFT_SIT] + 1 + U_rng() % 7) % NA);
}
static int __attribute__((noinline)) U_situation(void) {
    uint32_t r = (U_rng() >> 8) % 100, c = 0;
    for (int s = 0; s < NS; s++) {
        c += FREQ[s];
        if (r < c) return s;
    }
    return NS - 1;
}
static int __attribute__((noinline)) U_accept(int s, int k) {
    uint32_t p = k == pref[s] ? P_PREF : P_OTHER;
    return (U_rng() >> 20) < p;
}

/* ---------- the learner's state: the skill block ---------- */
typedef struct {
    uint32_t magic, version, task, ns, na, algo, decay, user;
    uint32_t a[NS][NA], f[NS][NA]; /* successes / failures, Q8 */
} Skill;
/* external linkage on purpose: a recall build never writes sk, and a static would let the
   compiler fold its (loaded-from-outside) contents to zero */
#ifdef NATIVE
Skill sk;
#else
Skill sk __attribute__((section(".persist")));
#endif

static uint32_t ls; /* the learner's RNG (never shared with the user) */
static uint32_t __attribute__((noinline)) L_rng(void) {
    ls ^= ls << 13; ls ^= ls >> 17; ls ^= ls << 5;
    return ls;
}

static uint32_t __attribute__((noinline)) L_isqrt(uint32_t x) {
    uint32_t r = 0, bit = 1u << 30;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return r;
}

/* ln(x) in Q12 for x >= 1, from log2 = msb + linear fraction (error < 0.06 in ln) */
static uint32_t __attribute__((noinline)) L_ln(uint32_t x) {
    int k = 31;
    while (!(x >> k)) k--;
    uint32_t frac = k >= 12 ? (x - (1u << k)) >> (k - 12) : (x - (1u << k)) << (12 - k);
    return (((uint32_t)k << 12) + frac) * 2839 >> 12; /* ln 2 = 2839 / 4096 */
}

/* Cached posterior summary of one arm, recomputed only when its counts change:
   TS: mu = Beta posterior mean, sd = its standard deviation (Q12);
   UCB: mu = empirical mean, sd = 1 / sqrt(n) (Q12). */
static uint32_t mu[NS][NA], sd[NS][NA];

static void __attribute__((noinline)) L_post(int c, int k) {
#if ALGO == 2
    uint32_t A = sk.a[c][k] + 256, n = A + sk.f[c][k] + 256;
    uint32_t m = (A << 12) / n;                         /* posterior mean, Q12 */
    mu[c][k] = m;
    sd[c][k] = L_isqrt(m * (4096 - m) * 256 / (n + 256)); /* sqrt(m(1-m)/(n+1)), Q12 */
#elif ALGO == 3
    uint32_t n = sk.a[c][k] + sk.f[c][k];
    if (n < 256) { mu[c][k] = 0; sd[c][k] = 0; return; } /* untried: chosen first */
    mu[c][k] = (sk.a[c][k] << 12) / n;
    sd[c][k] = (1u << 20) / L_isqrt(n << 8);            /* 1/sqrt(n): sqrt(n_Q8 << 8) = 256 sqrt(n) */
#endif
}

static int __attribute__((noinline)) L_choose(int s) {
#if CTX
    int c = s;
#else
    int c = 0;
#endif
    int best = 0;
    int32_t bv = -0x7fffffff;
#if ALGO == 2
    for (int k = 0; k < NA; k++) {
        uint32_t r = L_rng(); /* Irwin-Hall: the sum of its 4 bytes, mean 510, sd 147.8 */
        int32_t z = (int32_t)((r & 255) + (r >> 8 & 255) + (r >> 16 & 255) + (r >> 24)) - 510;
        z = z * 28378 >> 10;  /* unit variance, Q12 (4096 / 147.8 = 27.71) */
        int32_t v = (int32_t)mu[c][k] + ((int32_t)sd[c][k] * z >> 12);
        if (v > bv) { bv = v; best = k; }
    }
#elif ALGO == 3
    uint32_t T = 0;
    for (int k = 0; k < NA; k++) {
        uint32_t n = sk.a[c][k] + sk.f[c][k];
        if (n < 256) return k; /* try each style once (less than one observation left) */
        T += n;
    }
    T = (T >> 8) + 1;
    uint32_t sT = L_isqrt(2 * L_ln(T) * UCB_C * 16); /* sqrt(C * 2 ln T), Q12 */
    for (int k = 0; k < NA; k++) {
        int32_t v = (int32_t)(mu[c][k] + (sT * sd[c][k] >> 12));
        if (v > bv) { bv = v; best = k; }
    }
#endif
    return best;
}

static void __attribute__((noinline)) L_update(int s, int k, int acc) {
#if CTX
    int c = s;
#else
    int c = 0;
#endif
#if DECAY < 4096
    for (int j = 0; j < NA; j++) { /* old evidence fades, then the new observation is added */
        sk.a[c][j] = sk.a[c][j] * DECAY >> 12;
        sk.f[c][j] = sk.f[c][j] * DECAY >> 12;
    }
#endif
    if (acc) sk.a[c][k] += 256;
    else sk.f[c][k] += 256;
#if DECAY < 4096
    for (int j = 0; j < NA; j++) L_post(c, j);
#else
    L_post(c, k);
#endif
}

static void __attribute__((noinline)) L_init(void) {
    for (int c = 0; c < NS; c++)
        for (int k = 0; k < NA; k++) L_post(c, k);
}
static int __attribute__((noinline)) L_greedy(int s) { /* posterior mean argmax: recall mode */
    int best = 0;
    uint32_t bv = 0;
    for (int k = 0; k < NA; k++) {
        uint32_t A = sk.a[s][k] + 256, n = A + sk.f[s][k] + 256;
        uint32_t m = (A << 12) / n;
        if (m > bv) { bv = m; best = k; }
    }
    return best;
}

/* ---------- harness ---------- */
static int fixed_style(void) { /* hindsight: the frequency-weighted most common preference */
    uint32_t w[NA] = {0};
    for (int s = 0; s < NS; s++) w[pref[s]] += FREQ[s];
    int best = 0;
    for (int k = 1; k < NA; k++)
        if (w[k] > w[best]) best = k;
    return best;
}

static void report_table(void) {
    puts_("\nlearned:\n");
    for (int s = 0; s < NS; s++) {
        int c = CTX ? s : 0, g = L_greedy(c);
        uint32_t A = sk.a[c][g] + 256, n = A + sk.f[c][g] + 256;
        put_sit(s); puts_(": "); put_style(g); puts_(" p="); putp((A << 12) / n);
        puts_(" n="); puti((int)((n - 512) >> 8));
        puts_(g == pref[s] ? " ok\n" : " WRONG\n");
    }
}

static int learn(uint32_t seed) {
    sk.magic = 0x46503445u; /* "E4PF" */
    sk.version = FORMAT_VERSION; sk.task = TASK_ID; sk.ns = NS; sk.na = NA;
    sk.algo = ALGO; sk.decay = DECAY; sk.user = seed;
    int fixed = fixed_style(), nacc = 0, ncor = 0;
    for (int t = 0; t < N; t++) {
        if (t == N / 2) pref[DRIFT_SIT] = drift_to;
        int s = U_situation(), k;
#if ALGO == 0
        k = (int)(L_rng() % NA);
#elif ALGO == 1
        k = fixed;
#elif ALGO == 4
        k = pref[s];
#else
        k = L_choose(s);
#endif
        int cor = k == pref[s], acc = U_accept(s, k);
#if ALGO == 2 || ALGO == 3
        L_update(s, k, acc);
#endif
        nacc += acc; ncor += cor;
        out((char)('a' + (cor | acc << 1 | (s == DRIFT_SIT) << 2)));
    }
    puts_("\naccepted "); puti(nacc); puts_(" correct "); puti(ncor); puts_(" of "); puti(N);
    (void)fixed;
#if ALGO == 2 || ALGO == 3
    report_table();
#endif
    return 0;
}

/* recall: check the skill header, then act greedily on the user's current (post-drift)
   table with no learning */
static int recall(uint32_t seed) {
    if (sk.magic != 0x46503445u) { puts_("no skill stored\n"); return 2; }
    if (!NOCHECK && (sk.version != FORMAT_VERSION || sk.task != TASK_ID || sk.ns != NS ||
                     sk.na != NA || sk.user != seed)) {
        puts_("REFUSED: skill header mismatch (task/format/user)\n");
        return 3;
    }
    pref[DRIFT_SIT] = drift_to;
    int nacc = 0, ncor = 0;
    for (int t = 0; t < N; t++) {
        int s = U_situation(), k = L_greedy(s);
        int cor = k == pref[s], acc = U_accept(s, k);
        nacc += acc; ncor += cor;
        out((char)('a' + (cor | acc << 1 | (s == DRIFT_SIT) << 2)));
    }
    puts_("\nrecall accepted "); puti(nacc); puts_(" correct "); puti(ncor); puts_(" of ");
    puti(N); out('\n');
    return 0;
}

#ifdef NATIVE
int main(int argc, char **argv) {
    cfg_seed = argc > 1 ? (uint32_t)atoi(argv[1]) : 1;
#else
int main(void) {
#endif
    uint32_t seed = cfg_seed;
    U_init(seed);
    ls = seed * 0x85EBCA6Bu ^ 0xC2B2AE35u;
    if (!ls) ls = 1;
    for (int i = 0; i < 4; i++) L_rng();
#if ALGO == 2 || ALGO == 3
    if (MODE == 0) L_init();
#endif
    return MODE == 1 ? recall(seed) : learn(seed);
}
