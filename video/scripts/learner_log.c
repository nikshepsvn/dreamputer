/* Dreamputer prototype: a Dyna-Q learner for small gridworlds, written to run on the
 * chipformer RV32 machine (RV32IM + Zba, no FPU, no libc) and natively for fast checks.
 *
 * Fixed point: values are Q12 (4096 = 1.0). Rewards: exit +1, lava -1 (both end the
 * episode), every move -0.01. gamma = 0.95, alpha = 0.5 (the worlds are deterministic).
 *
 * Build-time knobs (-D):
 *   MAZE     0 = cliff walk 12x4 (Sutton & Barto), 1 = lava maze 8x5, 2 = lava maze 12x8
 *   NPLAN    Dyna planning ("dream") updates per real step (0 = plain Q-learning)
 *   EPISODES training episodes
 *   SEED     RNG seed
 *   MODE     0 = learn, then report;  1 = no learning: run the greedy policy found in the
 *            persistent block (to test a skill restored from a saved state)
 *   EVAL     1 = after each episode, run the greedy policy (no learning) and log it
 */
#include <stdint.h>

#ifndef MAZE
#define MAZE 2
#endif
#ifndef NPLAN
#define NPLAN 10
#endif
#ifndef EPISODES
#define EPISODES 120
#endif
#ifndef SEED
#define SEED 1
#endif
#ifndef MODE
#define MODE 0
#endif
#ifndef EVAL
#define EVAL 1
#endif

/* VIDEO COPY: identical to code/phase1/learner.c except the LOG lines below, which write
 * to stderr and only read state (no RNG calls), so stdout and learning are unchanged. */
#include <stdio.h>
#define LOG(...) fprintf(stderr, __VA_ARGS__)
/* ---------- output ---------- */
#ifdef NATIVE
#include <stdio.h>
static void out(char c) { putchar(c); }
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
/* a Q12 value as a signed decimal with 2 places */
static void putq(int q) {
    if (q < 0) { out('-'); q = -q; } else out('+');
    int whole = q >> 12, frac = ((q & 4095) * 100 + 2048) >> 12;
    if (frac == 100) { whole++; frac = 0; }
    puti(whole); out('.'); out((char)('0' + frac / 10)); out((char)('0' + frac % 10));
}

/* ---------- worlds ---------- */
#if MAZE == 0
#define W 12
#define H 4
static const char MAP[H][W + 1] = {
    "............",
    "............",
    "............",
    "S~~~~~~~~~~E",
};
#elif MAZE == 1
#define W 8
#define H 5
static const char MAP[H][W + 1] = {
    "...#....",
    "........",
    ".~~..~.E",
    "....#...",
    "S..##...",
};
#else
#define W 12
#define H 8
static const char MAP[H][W + 1] = {
    "S....#......",
    ".##..#.~~~..",
    ".#...#...#..",
    ".#.~~~~..#..",
    ".#.......#~~",
    ".####.####..",
    "....~.......",
    "~~..~...~~.E",
};
#endif

#define NS (W * H)
#define NA 4
#define ONE 4096
#define STEP_R (-41)       /* -0.01 */
#define GAMMA_NUM 3891     /* 0.95 in Q12 */
#define TERM 0xFF
#define MAXSTEPS 200
#define EVALSTEPS 100

/* Everything the agent learns lives in one block at a fixed address, so a saved machine
 * state carries the skill into a fresh run (MODE 1). */
struct Persist {
    uint32_t magic;          /* 0x44524D31 'DRM1' once a skill is stored */
    int16_t q[NS * NA];      /* action values */
    uint8_t nxt[NS * NA];    /* learned model: next state, TERM = episode ends */
    int16_t rew[NS * NA];    /* learned model: reward */
    uint16_t vis[NS * NA];   /* (s, a) pairs seen so far, for dreaming */
    uint16_t nvis;
    uint8_t seen[NS * NA];
};
#ifdef NATIVE
static struct Persist P;
#else
__attribute__((section(".persist"))) struct Persist P;
#endif

static uint32_t rng = SEED * 2654435761u + 12345u;
static uint32_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static int start_state(void) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            if (MAP[y][x] == 'S') return y * W + x;
    return 0;
}

/* one move: returns the next state or TERM; *r gets the reward */
static int env_step(int s, int a, int *r) {
    int x = s % W, y = s / W;
    int nx = x + (a == 1) - (a == 3), ny = y + (a == 2) - (a == 0); /* 0 up 1 right 2 down 3 left */
    if (nx < 0 || nx >= W || ny < 0 || ny >= H || MAP[ny][nx] == '#') { nx = x; ny = y; }
    char c = MAP[ny][nx];
    if (c == '~') { *r = -ONE; return TERM; }
    if (c == 'E') { *r = ONE; return TERM; }
    *r = STEP_R;
    return ny * W + nx;
}

static int maxq(int s) {
    int m = P.q[s * NA];
    for (int a = 1; a < NA; a++) if (P.q[s * NA + a] > m) m = P.q[s * NA + a];
    return m;
}
static int greedy(int s) {
    int off = (int)(rnd() & 3), best = off, m = P.q[s * NA + off];
    for (int i = 1; i < NA; i++) {
        int a = (off + i) & 3;
        if (P.q[s * NA + a] > m) { m = P.q[s * NA + a]; best = a; }
    }
    return best;
}
static int greedy_fixed(int s) { /* deterministic, for evaluation and display */
    int best = 0, m = P.q[s * NA];
    for (int a = 1; a < NA; a++) if (P.q[s * NA + a] > m) { m = P.q[s * NA + a]; best = a; }
    return best;
}

static void update(int sa, int r, int ns) {
    int target = r;
    if (ns != TERM) target += (maxq(ns) * GAMMA_NUM) >> 12;
    int q = P.q[sa];
    P.q[sa] = (int16_t)(q + ((target - q) >> 1));
}

__attribute__((noinline)) static void dream(void) {
    for (int k = 0; k < NPLAN; k++) {
        int sa = P.vis[rnd() % P.nvis];
        update(sa, P.rew[sa], P.nxt[sa]);
        LOG("D %d %d\n", sa / NA, sa % NA);
    }
}

/* greedy rollout with no learning: returns the return, *steps the length, *ok if the exit */
__attribute__((noinline)) static int evaluate(int *steps, int *ok) {
    int s = start_state(), ret = 0, n = 0;
    *ok = 0;
    while (n < EVALSTEPS) {
        int r, ns = env_step(s, greedy_fixed(s), &r);
        LOG("G %d %d %d\n", s, ns, r);
        ret += r; n++;
        if (ns == TERM) { *ok = (r == ONE); break; }
        s = ns;
    }
    *steps = n;
    return ret;
}

__attribute__((noinline)) static void show_policy(void) {
    static const char arrow[4] = {'^', '>', 'v', '<'};
    for (int y = 0; y < H; y++) {
        puts_("  ");
        for (int x = 0; x < W; x++) {
            char c = MAP[y][x];
            if (c == '.' || c == 'S') c = arrow[greedy_fixed(y * W + x)];
            out(c); out(' ');
        }
        out('\n');
    }
}

int main(void) {
    int steps, ok, ret;
#if MODE == 1
    if (P.magic != 0x44524D31u) { puts_("no skill stored\n"); return 2; }
    ret = evaluate(&steps, &ok);
    puts_("restored skill: return "); putq(ret); puts_(" steps "); puti(steps);
    puts_(ok ? " REACHED EXIT\n" : " FAILED\n");
    show_policy();
    return ok ? 0 : 1;
#else
    int real_steps = 0, solved_at = -1, solved_steps = -1, streak = 0, streak_steps = 0;
    for (int ep = 1; ep <= EPISODES; ep++) {
        int s = start_state(), n = 0;
        LOG("B %d\n", ep);
        while (n < MAXSTEPS) {
            int a = (rnd() & 15) < 2 ? (int)(rnd() & 3) : greedy(s);
            int r, ns = env_step(s, a, &r);
            int sa = s * NA + a;
            P.nxt[sa] = (uint8_t)ns; P.rew[sa] = (int16_t)r;
            if (!P.seen[sa]) { P.seen[sa] = 1; P.vis[P.nvis++] = (uint16_t)sa; }
            update(sa, r, ns);
            LOG("S %d %d %d %d\n", s, a, ns, r);
            dream();
            n++; real_steps++;
            if (ns == TERM) break;
            s = ns;
        }
        LOG("V");
        for (int qs = 0; qs < NS; qs++) LOG(" %d", maxq(qs));
        LOG("\n");
#if EVAL
        ret = evaluate(&steps, &ok);
        puts_("E "); puti(ep); puts_(" n "); puti(n); puts_(" R "); putq(ret);
        puts_(ok ? " ok\n" : " -\n");
        /* solved = greedy policy reaches the exit 5 evaluations in a row; count the real
           steps taken up to the first of those five */
        if (ok) { if (streak == 0) streak_steps = real_steps; streak++; } else streak = 0;
        if (streak == 5 && solved_at < 0) { solved_at = ep - 4; solved_steps = streak_steps; }
#endif
    }
    P.magic = 0x44524D31u;
    LOG("F\n");
    ret = evaluate(&steps, &ok);
    puts_("final: return "); putq(ret); puts_(" steps "); puti(steps);
    puts_(ok ? " REACHED EXIT\n" : " FAILED\n");
    puts_("solved_at_episode "); puti(solved_at); puts_(" real_steps_to_solve "); puti(solved_steps);
    puts_(" total_real_steps "); puti(real_steps); out('\n');
    show_policy();
    return ok ? 0 : 1;
#endif
}
