/* E5 prototype firmware: the phase-1 Dyna-Q learner (code/phase1/learner.c), plus a fixed-size
 * SKILL READOUT block that the host taps from the computer's RAM state (docs/e5/DESIGN.md §2).
 *
 * After learning, the firmware writes the readout for one focus state (FOCUS, default the start
 * state) into RAM at READOUT_ADDR, prints the block (for the native-vs-reference check) and exits.
 * In E5 proper the firmware loops instead: the bridge hands it the agent's current state, it
 * rewrites the block, and parks at its exit ecall.
 *
 * Block layout (32-bit words, int32; Q12, 4096 = 1.0):
 *   w0      magic 'RDO1' when a skill is present, else 0
 *   w1      skill header: world tag (WORLD_TAG); the host checks it before injecting anything
 *   w2..33  the K = 32 readout values for focus state s; actions a = up, right, down, left:
 *     0-3   Q(s, a)
 *     4-7   learned model dx(s, a) * 512 (next state minus s; 0 if unseen or terminal)
 *     8-11  learned model dy(s, a) * 512
 *     12-15 learned model reward r(s, a) (Q12; 0 if unseen)
 *     16-19 seen(s, a) * 4096
 *     20-23 terminal-after(s, a) * 4096
 *     24-27 max_a' Q(nxt(s, a), a'): one-step lookahead (0 if unseen or terminal)
 *     28    skill present * 4096
 *     29-31 reserved (0)
 * Everything here comes from the learner's own experience; nothing reads the world's true rules.
 */
#define main learner_main
#include "../../phase1/learner.c"
#undef main

#ifndef READOUT_ADDR
#define READOUT_ADDR 0x6F00 /* top of the .persist region (0x5000-0x7000), clear of the stack */
#endif
#ifndef WORLD_TAG
#define WORLD_TAG (0x57000000u | MAZE)
#endif
#define K 32
#define RDO_MAGIC 0x52444F31u

#ifdef NATIVE
static int32_t RDO_BUF[2 + K];
#define RDO RDO_BUF
#else
#define RDO ((volatile int32_t *)READOUT_ADDR)
#endif

static void write_readout(int s) {
    int present = P.magic == 0x44524D31u;
    int x = s % W, y = s / W;
    for (int i = 0; i < K; i++) RDO[2 + i] = 0;
    if (present) {
        for (int a = 0; a < NA; a++) {
            int sa = s * NA + a, ns = P.nxt[sa], seen = P.seen[sa];
            RDO[2 + a] = P.q[sa];
            if (seen && ns != TERM) {
                RDO[2 + 4 + a] = (ns % W - x) * 512;
                RDO[2 + 8 + a] = (ns / W - y) * 512;
                RDO[2 + 24 + a] = maxq(ns);
            }
            RDO[2 + 12 + a] = seen ? P.rew[sa] : 0;
            RDO[2 + 16 + a] = seen ? ONE : 0;
            RDO[2 + 20 + a] = (seen && ns == TERM) ? ONE : 0;
        }
        RDO[2 + 28] = ONE;
    }
    RDO[1] = present ? (int32_t)WORLD_TAG : 0;
    RDO[0] = present ? (int32_t)RDO_MAGIC : 0;
}

int main(void) {
    int rc = learner_main();
#ifdef FOCUS
    int s = FOCUS;
#else
    int s = start_state();
#endif
    write_readout(s);
    puts_("READOUT");
    for (int i = 0; i < 2 + K; i++) { out(' '); puti(RDO[i]); }
    out('\n');
    return rc;
}
