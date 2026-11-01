/* A practice-only program for batched GPU runs: the executor circuit (core.build, as in E1/E2)
 * has no text-buffer capture, so the bridge cannot be driven there. This runs exactly
 * e3.c's practice() on one world and exits; its output is the bridge's practice response body
 * and its skill block at 0x3000 is byte-identical to the bridge's (gpu_practice.py checks both
 * on ref.py). e3.c is included unchanged, so BUILD_ID and the skill format are the bridge's.
 *   -DPRACTICE_WORLD=id  [-DPRACTICE_BUDGET=800 -DPRACTICE_DREAMS=10 -DPRACTICE_SEED=1]
 */
#define main e3_bridge_main
#include "e3.c"
#undef main

#ifndef PRACTICE_BUDGET
#define PRACTICE_BUDGET 800
#endif
#ifndef PRACTICE_DREAMS
#define PRACTICE_DREAMS 10
#endif
#ifndef PRACTICE_SEED
#define PRACTICE_SEED 1
#endif

int main(void) {
    const WorldRec *w = find_world(PRACTICE_WORLD);
    if (!w) { puts_("unknown world\n"); return 2; }
    select_world(w);
    practice(PRACTICE_BUDGET, PRACTICE_DREAMS, PRACTICE_SEED, 0);
    return 0;
}
