/* E5 readout on E3's firmware (docs/e5/DESIGN.md §2.1). E3's e3.c (pinned byte-for-byte in
 * code/e5/pinned/e3_fw/, from worktree-dp-e3-worlds @ f3bc857; the learner, worlds and bridge
 * are @dp-e3-worlds' work on Divyansh Agrawal's QwenPU, MIT) is included unchanged; only its
 * main loop is replaced, to call write_readout() after every tool call.
 *
 * READOUT (0x5800, 64 words reserved by E3's link.ld), written with 32-bit stores only:
 *   w0 magic 'RDO1' if a skill for the current world is loaded, else 0
 *   w1 the skill's world id (header tag), else 0
 *   w2.. the 32 Q12 values for the focus state (the agent's state in a running attempt, else
 *   the world's start): Q, dx*512, dy*512, reward, seen, terminal, max Q of the next state,
 *   present. code/e5/data.py readout() must match this word for word (readout_check.py). */
#define main e3_main
#include "e3.c"
#undef main

#define RDO_MAGIC 0x52444F31u
#define RK 32

static void write_readout(void) {
    volatile int32_t *R = (volatile int32_t *)READOUT;
    int present = Wd && have_skill() && A.world_id == Wd->id;
    for (int i = 0; i < 2 + RK; i++) R[i] = 0;
    if (!present) return;
    int s = at_running ? at_s : Wd->start;
    int W = Wd->w, x = (s % NS) % W, y = (s % NS) / W;
    for (int a = 0; a < NA; a++) {
        int sa = s * NA + a, rc = A.rc[sa], seen = rc != RC_NONE, ns = A.nxt[sa];
        R[2 + a] = A.q[sa];
        if (seen && ns != TERM) {
            int p = ns % NS;
            R[2 + 4 + a] = (p % W - x) * 512;
            R[2 + 8 + a] = (p / W - y) * 512;
            R[2 + 24 + a] = maxq(ns);
        }
        R[2 + 12 + a] = seen ? rew_of(rc) : 0;
        R[2 + 16 + a] = seen ? ONE : 0;
        R[2 + 20 + a] = (seen && ns == TERM) ? ONE : 0;
    }
    R[2 + 28] = ONE;
    R[1] = (int32_t)A.world_id;
    R[0] = (int32_t)RDO_MAGIC;
}

int main(void) {
    for (;;) {
        rv_ecall2(93, 0, 0, 0); /* park: HALT; the next GO resumes here */
        gather();
        put('\n'); put(TOOL_RESPONSE); put('\n');
        dispatch();
        write_readout();
        put(TOOL_RESPONSE_END); put('\n'); put(THINK); put('\n'); put('\n'); put(THINK_END);
        put('\n');
    }
}
