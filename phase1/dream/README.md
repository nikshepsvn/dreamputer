# Dreamputer: phase-1 prototype

A Dyna-Q learner written for the RV32 computer that Qwenputer/QwenPU compile into Qwen3.5's
weights, tested on CPU: natively, on an RV32 emulator written for this, and on the QwenPU
repo's own reference machine (`chipformer/rv/ref.py`), which gives the exact trace tokens the
compiled layers would produce. No GPU and no Qwen were used: this tests the learner and its cost,
not the model.

## Files

| File | What it is |
|---|---|
| `learner.c` | The learner: three gridworlds, Q-learning plus Dyna "dreaming", fixed point (Q12), no libc. Knobs: `MAZE`, `NPLAN` (dreams per real step), `EPISODES`, `SEED`, `MODE` (0 learn, 1 recall only), `EVAL` |
| `crt0.S`, `link.ld`, `build_rv.sh` | Freestanding RV32IM+Zba build with clang/lld on the chipformer address map; everything learned lives in a fixed block at 0x5000 |
| `emu.py` | RV32IM (+Zba) emulator that counts instructions per function |
| `ref_tokens.py` | Runs an ELF on the QwenPU reference machine and prints exact trace-token stats |
| `sweep_native.py` → `native_results.json` | 3 worlds × 5 dream counts × 30 seeds: real steps to learn |
| `sweep_tokens.py` → `token_results.json` | 3 worlds × 5 dream counts × 8 seeds: exact trace tokens to learn |
| `persist_test.py` | Learn → save the block → fresh recall-only machine, with two controls |

## Results

**1. It learns, every time.** 450 of 450 native runs (3 worlds × 5 dream settings × 30 seeds)
reached a reliable policy (the greedy path reaches the exit 5 checks in a row). On the 12×8 lava
maze the learned route is the 20-step shortest path (return +0.81).

**2. It fits easily.** 5.6 KB of code (ROM: 256 KB), 141 B of read-only data, about 3 KB of
learned state for 96 states (RAM: 32 KB). Only base RV32I instructions are emitted.

**3. Exact cost on the reference machine** (median of 8 seeds; GPU time at QwenPU's 3,300
tokens/s on an L4 and Qwenputer's 5,500 tokens/s fused executor):

| World | No dreams | 5 dreams/step | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Cliff walk 12×4 | 236k tok · 1.2 min | 260k · 1.3 | 323k · 1.6 | 483k · 2.4 | 1.06M · 5.4 |
| Lava maze 8×5 | 134k · 0.7 min | 161k · 0.8 | 229k · 1.2 | 329k · 1.7 | 689k · 3.5 |
| Lava maze 12×8 | 702k · 3.5 min | 664k · 3.4 | 1.03M · 5.2 | 1.21M · 6.1 | 2.61M · 13.2 |

(minutes at 3,300 tok/s; divide by about 1.7 for 5,500 tok/s). About 1.6–1.75 trace tokens per
instruction.

**4. Dreaming cuts real experience 3–6×** (native, 30 seeds, median real steps to learn):

| World | 0 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Cliff walk 12×4 | 1,403 | 453 | 341 | 296 | 254 |
| Lava maze 8×5 | 821 | 273 | 221 | 201 | 173 |
| Lava maze 12×8 | 4,388 | 1,350 | 1,062 | 823 | 744 |

**5. …but on this CPU it does not save compute.** A real step costs about 108 instructions
(~174 tokens) and a dream update about 36 (~58 tokens), because the gridworld is simulated by the
same CPU. So more dreams = more tokens overall (table 3). Dreaming pays when a real step is
expensive: for example when Qwen chooses or narrates moves, or the world is a real game. A
rough model, not a measurement: if each real step also costs 10 Qwen text tokens (about 200
trace-token-equivalents each, at 62 ms per text token vs 0.3 ms per trace token), learning the
12×8 maze costs about 9.5M token-equivalents with no dreams and about 2.7M with 20 dreams:
**about 3.5× cheaper.**

**6. Skills persist.** Learn on one machine, copy the 0x5000 block into a fresh machine running a
program that cannot learn: it walks the 20-step path straight away (3,352 instructions on my
emulator; 3,793 trace tokens on the QwenPU reference machine). Controls: nothing restored →
"no skill stored"; the cliff skill restored into the lava maze → fails (loops until the cap).

## Checks

- The RV32 build on `emu.py` prints output byte-identical to the native build.
- `emu.py` and the QwenPU reference machine count the same instructions (437,907 for the 8×5
  maze, 60 episodes).
- Builds without per-episode evaluation learn the identical policy (evaluation never touches
  the RNG), checked on 3 configurations; the token sweep relies on this.
- One reference-machine token count re-run: identical (959,934).

## Not tested here (needs a GPU)

The learner on the compiled layers themselves (executor or checkpoint); Qwen writing the world
and reading the policy; sleep consolidation. The reference machine is the spec the circuit is
checked against token for token, so the token counts should carry over, but that is the next thing
to confirm on hardware.

## Run it

```bash
gcc -O2 -DNATIVE -DMAZE=2 -DNPLAN=10 -o learner learner.c && ./learner     # native
./build_rv.sh learner.elf -DMAZE=2 -DNPLAN=10                               # RV32
python3 -c "import emu; m=emu.Machine('learner.elf').run(); print(''.join(m.out))"
python3 ref_tokens.py /path/to/QwenPU learner.elf                            # exact tokens
python3 persist_test.py /path/to/QwenPU
```
