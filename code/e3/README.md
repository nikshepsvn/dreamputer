# E3 CPU groundwork: hidden-mechanics worlds, learner, bridge, harness

Built on Divyansh Agrawal's **QwenPU** / **Qwenputer** (code MIT; weights Apache-2.0 as a
modification of Qwen3.5-4B). The firmware runs on QwenPU's RV32 machine and follows its `calc`
bridge (`chipformer/rv/env/calc/calc.c`, `-DBRIDGE`); verification uses its reference machine
`chipformer/rv/ref.py` and its `bridge.Session`. The learner extends the phase-1 Dyna-Q.

Nothing here used a GPU or a real Qwen. Results are in `results/e3/` (see `REPORT.md` there).

## Files

| File | What it is |
|---|---|
| `worlds.py` | The spec: cell codes, exact dynamics (`step`), BFS, the seeded generator, splits, `--glyphs random` |
| `firmware/e3.c` | Bridge firmware: worlds bank, Dyna-Q (Q12), tools `start act practice explain_skill save_skill load_skill` |
| `firmware/link.ld`, `firmware/build.sh` | Build (clang/lld, RV32IM+Zba). Skill block 0x3000, staging slot 0x4400, E5 readout 0x5800 |
| `gen_bank.py` | Splits → `bank.h` (worlds in DROM, `BANK_HASH`) |
| `mirror.py` | Bit-exact Python model of the firmware (every tool's text, the skill bytes, the practice log) |
| `refbridge.py` | Runs the ELF on `ref.py`, feeding tool calls through the text buffer as the circuit does |
| `bridge_session.py` | Same through QwenPU's `bridge.Session` with the real Qwen3.5 tokenizer, token for token |
| `skillfile.py` | Labeled skill files (JSON header + block) and the host-side refusals |
| `verify_ref.py` | Firmware on ref.py vs the mirror, every world in the bank; persistence and refusal controls |
| `sweep_budget.py` | Practice budget vs learning (dev split only) |
| `harness.py` | The five conditions; stub and HF models; mirror and ref backends |
| `test_e3.py` | Fast self-tests |

## Worlds

Cells: `.` floor, `#` wall, `~` lava (death, −1), `:` ice (slide until blocked or off the ice),
`G` goal (+1), `k` key (picked up by stepping on it), `D` door (open once you hold the key),
`^ > v <` one-way (enter only moving that way), `1 2 3` teleporter pairs. Each move costs −0.01.
State = position + key bit (≤ 200 states). Worlds are 6–8 × 5–8 with 1–3 mechanics. A world is
kept only if it is solvable in 4–30 moves **and every listed mechanic matters**: turning that
mechanic's cells into floor changes the BFS optimum or solvability. Splits: test 1000–1099,
dev 2000–2059, train 10000–10999, no layout shared between splits (checked).
`--glyphs random` redraws the same worlds with per-world random letters for mechanic cells.

## Firmware tools (text in, text out)

```
start(world_id)                         -> "world 1003 6x5, attempt 1: you are at (0,1)."
act(move)   up|right|down|left|skill    -> "moved right: now at (1,1)." / "...SUCCESS." / "...FAILURE."
practice(world_id, budget[, dreams=10, seed=1, log=0])
                                        -> "practiced world 1003: 800 moves in 95 attempts (...)"
explain_skill()                         -> route + surprises, e.g. " '1' jumped 5x, e.g. right from (2,0) to (6,3)"
save_skill(name)                        -> stamps name hash + checksum; the host copies 0x3000..+4840 to a file
load_skill(name, world_id)              -> checks the block the host staged at 0x4400; refuses mismatches
```

Explanations compare each tried (state, move) with a naive one-cell move and report
died / blocked / slid / jumped / picked up / passed per symbol. They are built from experience
only (the learned model), not from the cell codes' meanings.

Fixed point: Q12 in int16. `q ← q + ((t − q) >> 1)` stays between q and t, and
|t| ≤ 4096 whenever all |q| ≤ 4096 (−41 − 3891 = −3932), so |q| ≤ 4096: no int16 overflow.
The mirror asserts the range on every update.

## Skill files

`<JSON header line>\n<4,840-byte block>`. Header: format/version, name, world id + world
sha256, build id + ELF sha256, bank hash, budget/dreams/seed, block sha256, credit. Two
independent refusals: `skillfile.load` (host) and `load_skill` (firmware: magic, version, build
id, bank hash, checksum, name, world). The build id changes with any change to `e3.c`,
`bank.h` or `link.ld`.

## Commands

```bash
python3 -I code/e3/worlds.py                       # splits -> results/e3/worlds (deterministic)
code/e3/firmware/build.sh                          # -> code/e3/build/e3_bridge.{elf,json}
P=vendor/QwenPU/.venv/bin/python
$P -I code/e3/verify_ref.py --jobs 8               # -> results/e3/verify_ref.json
$P -I code/e3/bridge_session.py                    # -> results/e3/bridge_session.json
python3 -I code/e3/sweep_budget.py                 # -> results/e3/budget_sweep_dev.json
python3 -I code/e3/harness.py --worlds 100 --sleep-export 50   # stub, mirror backend
$P -I code/e3/harness.py --backend ref --worlds 4 --out results/e3/harness_stub_ref
python3 -I code/e3/test_e3.py
```

## For the real Qwen runs (GPU stage, not done here)

- **In-circuit (the intended setup):** load `e3_bridge.elf` as the firmware in
  `chipformer.rv.chat.RvChat` (as `--firmware` for calc) and pass `harness.TOOLS` as the tool
  schemas. The circuit then executes the tool calls itself. `RvChat.generate(..., lock=Session)`
  checks every chip token against `ref.py`. Restoring a skill means writing the file's block
  into RAM at 0x4400 in the snapshot (`core.snapshot` of a `ref.Machine` after
  `RefFirmware.stage`) before `load_skill`. Saving reads RAM 0x3000 back from the chip state.
  That read-back is not written yet.
- **Alongside:** `harness.py --model hf:PATH --backend ref` runs Qwen (or a larger model) in
  transformers with the tools on `ref.py`. This is exact if the circuit is exact (E1).
- Defaults: budget 800 real moves, 10 dreams, practice seed 1, k = 3 attempts. The budget was
  chosen on the dev split.
