# E6 (modelling stage): a fused TD-update instruction

Built on Divyansh Agrawal's **QwenPU** (`divagr18/QwenPU` @ `5af1fc0`, MIT): its reference RV32
machine `chipformer/rv/ref.py` is the base of everything here. `vendor/` was not edited: the new
instruction is a subclass (`code/e6/ref_td.py`) that hands every other instruction to the
vendor's own `ref.Machine.record`. CPU only, no GPU, no circuit work.

## Summary

- **Exact.** All 120 sweep configs (3 worlds × 5 dream settings × 8 seeds) were rebuilt to use
  the fused op. The learned block (Q table, model, visit list), the output and the exit code
  are **bit-identical** to the unfused learner on the reference machine. A native C model of
  the op is identical on all 450 phase-1 native runs (30 seeds, every episode's evaluation).
- **Savings are small: 1.08–1.23× fewer trace tokens** (median per cell, core record), and
  1.18–1.87× fewer instructions. That is **far from the brief's 10–20× target.**
- **Why:** a TD update is only about a third of a dream step's tokens. Even a *free* TD op (0
  tokens) would give at most **1.17–1.52×**. Most of each dream is the xorshift RNG (~17
  tokens: its 32-bit values take 3-token records), the `% nvis` sample (REMU, ~9 tokens) and the
  address and model loads (~10 tokens).
- **The software interface matters as much as the op.** The first encoding (TDQ, address
  operands) is *worse* than no fusion (0.96–1.01×). LLVM treats the inline asm as a memory
  clobber, so the RNG state goes through RAM on every dream, and building the operands costs
  about as much as the instructions it removes.

## The instruction (as modelled)

custom-3 (opcode `0x7B`), R-type, funct7 0. It reads all three register slots (the regfile has
three read ports; stores already read RD) and writes no register. 4 actions, Q as int16 (Q12).

| | funct3 | rd | rs1 | rs2 |
|---|---|---|---|---|
| TDQ | 0 | r (0–15) \| ash (16–19) \| γ Q12 (20–31) | &Q[s,a] | &Q[s′,0], or 0 = terminal |
| TDQI | 1 | Qbase (0–14) \| ash (15–18) \| γ (19–30), loop-invariant | sa \| r≪16 | s′ (0xFF = terminal) |

`target = r + (terminal ? 0 : (max_k Q[s′,k] · γ) >> 12)`;
`Q[s,a] = (Q[s,a] + ((target − Q[s,a]) >> ash)) mod 2^16`. This is exactly phase 1's
`update()` with α = 2^−ash.

**Record (modelling assumption; no circuit exists):** `VE×4` (one RAM halfword read per token,
max tracked) `VE` (Q[s,a]) `VH` (target: one multiply chain) `V V V SS` (the halfword store, the
same merged-word record as `SH`). That is **10 tokens, or 6 at a terminal s′** ("core"). Two
alternative pricings come from the same runs, as constants per op:

- **lean:** a 4-wide RAM read with an in-token max, −3 tokens per non-terminal op.
- **unit:** a VX-style unit in the early layers that cannot see the registers (docs/vx.md
  rule 3), so it streams its operands as 6 VC tokens first, +6 tokens per op.

## Savings table (phase-1 token sweep, reference machine)

n = 8 seeds per cell (seeds 1–8; EVAL=0; EPISODES = solved_ep + 4 from phase 1's native sweep,
as in the phase-1 sweep). "×" = unfused tokens / fused tokens, per seed, median.

| World | Dreams | Unfused median tok | TDQI median tok | **TDQI × (core)** [min–max] | lean × | unit × | TDQ × | instr × (TDQI) | bound: TD op free × | dream() share of tokens (seed 1) |
|---|---|---|---|---|---|---|---|---|---|---|
| cliff 12x4 | 0 | 231,817 | 213,830 | **1.084** [1.083–1.084] | 1.107 | 1.038 | 1.004 | 1.178 | 1.167 | 0% |
| cliff 12x4 | 5 | 247,932 | 213,628 | **1.162** [1.156–1.165] | 1.211 | 1.068 | 0.989 | 1.471 | 1.354 | 66% |
| cliff 12x4 | 10 | 302,342 | 255,202 | **1.183** [1.175–1.192] | 1.241 | 1.075 | 0.976 | 1.590 | 1.414 | 78% |
| cliff 12x4 | 20 | 481,326 | 393,754 | **1.221** [1.197–1.228] | 1.287 | 1.100 | 0.985 | 1.763 | 1.488 | 88% |
| cliff 12x4 | 50 | 1,062,953 | 866,362 | **1.224** [1.209–1.230] | 1.295 | 1.094 | 0.970 | 1.875 | 1.514 | 95% |
| lava 8x5 | 0 | 131,082 | 121,034 | **1.083** [1.082–1.085] | 1.106 | 1.038 | 1.003 | 1.181 | 1.167 | 0% |
| lava 8x5 | 5 | 153,176 | 132,552 | **1.156** [1.149–1.160] | 1.204 | 1.062 | 0.982 | 1.467 | 1.347 | 66% |
| lava 8x5 | 10 | 214,254 | 183,032 | **1.175** [1.165–1.183] | 1.232 | 1.067 | 0.968 | 1.581 | 1.404 | 78% |
| lava 8x5 | 20 | 328,565 | 271,474 | **1.210** [1.201–1.217] | 1.274 | 1.089 | 0.976 | 1.758 | 1.473 | 88% |
| lava 8x5 | 50 | 688,640 | 567,524 | **1.214** [1.211–1.218] | 1.284 | 1.086 | 0.963 | 1.862 | 1.500 | 95% |
| lava 12x8 | 0 | 689,248 | 633,548 | **1.088** [1.087–1.088] | 1.111 | 1.043 | 1.009 | 1.180 | 1.170 | 0% |
| lava 12x8 | 5 | 629,241 | 537,878 | **1.168** [1.164–1.171] | 1.217 | 1.074 | 0.994 | 1.474 | 1.360 | 66% |
| lava 12x8 | 10 | 953,834 | 802,068 | **1.188** [1.185–1.191] | 1.245 | 1.078 | 0.979 | 1.590 | 1.418 | 79% |
| lava 12x8 | 20 | 1,211,960 | 984,820 | **1.230** [1.226–1.232] | 1.295 | 1.107 | 0.992 | 1.768 | 1.496 | 88% |
| lava 12x8 | 50 | 2,603,800 | 2,118,618 | **1.229** [1.225–1.233] | 1.299 | 1.099 | 0.974 | 1.871 | 1.518 | 95% |

Bit-identical (learned block, output and exit code vs unfused; fork of the phase-1 emulator ==
fork of ref.py on instructions, output and op count): **yes in 120/120 runs, for both TDQ and
TDQI.** The unfused medians match the phase-1 re-run in `RESULTS.md` exactly, which checks that
the toolchain was reproduced. With `FUSED=0` the source builds the pinned E1 ELF byte for byte
(`e1_m1_p10_s1.elf`, SHA-256 `cfaff111…ca614e14`).

"bound: TD op free" is the fused run's tokens minus every TD record's tokens: no TD op of any
design can beat it with this software. "dream() share" is from a per-function profile of the
unfused seed-1 build. A fused op confined to the dream loop can save at most 1/(1 − share):
for 50 dreams, ~19×.

**Where a dream's tokens go** (lava 8×5, 10 dreams, seed 1; per dream: 2,400 dreams,
`code/e6/td_profile.py` and a per-uop tally):

| Part | Unfused | TDQI |
|---|---|---|
| Whole dream | 60.5 | 49.9 |
| TD update (4×LH, compares, MUL, shifts, SH) | ~20 | 9.7 (the TDQI record) + ~4 (packing `sa \| r≪16`) |
| xorshift RNG | ~17 | ~17 |
| REMU (`% nvis`) | 9.0 | 9.0 |
| vis/rew/nxt loads and address arithmetic | ~10 | ~10 |

## What it would take to reach 10–20×

The TD op shows that the per-update arithmetic is not the bottleneck; the dream loop is. The
next model to try (not done here) is a **whole-dream instruction**. It would hold the RNG state
and the model tables (vis, nxt, rew, Q) in the unit's own memories, as VX holds VM, VA and the
caches in heads in L1–L3. One record would then do NPLAN dreams at a few tokens each.

With one RAM read per token, the floor is about 8 tokens per dream (7 reads and a store), only
~7× better than 60. Reaching 10–20× needs multi-hot reads: VX's chunk reads already do this,
which is where its 46× on stories260K comes from. At 50 dreams/step, dream() is 95% of the
tokens, so the dream loop is the only place a 10–20× overall cut can come from.

## What circuit work would take (not started; ask first, per the brief)

Following `docs/vx.md` and `chipformer/q35/` (IR `ir.py`, emitter `emit.py`, scheduler
`sched.py`, checks `check.py`):

1. **Decode and infrastructure:** a custom-3 uop in the pre-decoded ROM word. `ref_td.rom_word_td`
   shows the R-type packing fits as is (uops 81/82). It also needs the VE/VH token features and
   output codes in the exit, and a JMAX check: the record is ≤ 10 tokens, well under 66.
2. **Placement is the hard part.** The core's datapaths (layers 5–9) are "nearly full"
   (docs/vx.md: MLP free L5 0.6k, L6 1.7k, L8 1.2k, L9 0.7k units; heads in L3–L9 full). The
   core record needs RAM reads (L7–8) driven by register values (L5).
   - It needs a max over 4 values, a 12-bit × 16-bit multiply (~5 MLP stages), an add, a
     subtract and a shift, all after the reads. There are not enough stages before the exit, so
     the intermediates must go through the token stream, as the record above does.
   - The alternative is the "unit" design in the early layers, which streams VC config tokens.
     It must then hold Q in its own heads, because it cannot reach RAM. That makes it the
     whole-dream unit above, not a TD op.
3. **Checks:** teacher-forced op tests against `ref_td.TdMachine` on random programs (the
   `run_check` / `tests/test_rv_vx.py` pattern), then the whole learner through the IR and
   free-running on the GPU executor, token for token.

For VX this was a multi-week job: new memories, a ROM move, a scheduler, and a hidden-size
increase that is still pending. **Given ≤ 1.23× measured here, I would not build the TD op
circuit.** Model the whole-dream unit first and build only if its modelled saving is large.

## Caveats

- The token cost of the new record is an assumption. It is checked only for consistency
  (ref fork == emulator fork); no circuit exists to confirm it. The lean and unit columns
  bracket the assumption: 1.04–1.30×.
- Only base-ISA and Zba code surrounds the op. A cheaper RNG (e.g. a 16-bit LCG with 1-token
  values) would change the baseline itself, so it was out of scope.
- TD target range: `ref_td` asserts that the target fits its 16-bit VH token. It never fired in
  the 120 runs.

## Commands (from the repo root; seeds 1–8, ref sweep; seeds 1–30, native)

```bash
QPY=vendor/QwenPU/.venv/bin/python        # QwenPU @ 5af1fc0; toolchain Homebrew clang 21.1.5 + lld 20.1.8
$QPY -I code/e6/td_sweep.py --jobs 4      # -> results/e6/td_sweep.json (120 cfgs x unfused/TDQ/TDQI; ~23 min)
python3 -I code/e6/td_native.py           # -> results/e6/td_native.json (450 native runs: 450/450 identical)
$QPY -I code/e6/td_share.py               # -> results/e6/dream_share.json, profile_s1_unfused.json
python3 -I code/e6/td_table.py            # -> results/e6/savings.md, savings.csv
$QPY -I code/e6/td_profile.py code/e6/bin/td_m1_p10_s1_f2.elf   # per-function profile of one build
```

Files: `code/e6/learner.c` (phase-1 learner plus the `FUSED` knob: 0 = phase 1, 1 = TDQ, 2 = TDQI),
`ref_td.py` (reference fork), `emu_td.py` (phase-1 emulator fork), `build_rv.sh`, and the
scripts above. The ELF SHA-256s of every build are in `td_sweep.json`.
