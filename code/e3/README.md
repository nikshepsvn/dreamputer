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
| `firmware/link.ld`, `firmware/build.sh` | Build (clang/lld, RV32IM+Zba). Skill block 0x3000, staging slot 0x4400, E5 readout 0x5800. `build/` = primary bank (random glyphs), `build_plain/` = conventional symbols |
| `gen_bank.py` | Splits → `bank.h` (worlds in DROM, `BANK_HASH`) |
| `mirror.py` | Bit-exact Python model of the firmware (every tool's text, the skill bytes, the practice log) |
| `refbridge.py` | Runs the ELF on `ref.py`, feeding tool calls through the text buffer as the circuit does |
| `bridge_session.py` | Same through QwenPU's `bridge.Session` with the real Qwen3.5 tokenizer, token for token |
| `skillfile.py` | Labeled skill files (JSON header + block) and the host-side refusals |
| `verify_ref.py` | Firmware on ref.py vs the mirror, every world in the bank; persistence and refusal controls |
| `sweep_budget.py` | Practice budget vs learning (dev split only) |
| `harness.py` | The five conditions (+ 3b); one cost accounting; pair scoring + blind grading export; stub and HF models; mirror and ref backends |
| `test_e3.py` | Fast self-tests |

## Worlds

Cells: `.` floor, `#` wall, `~` lava (death, −1), `:` ice (slide until blocked or off the ice),
`G` goal (+1), `k` key (picked up by stepping on it), `D` door (open once you hold the key),
`^ > v <` one-way (enter only moving that way), `1 2 3` teleporter pairs. Each move costs −0.01.
State = position + key bit (≤ 200 states). Worlds are 6–8 × 5–8 with 1–3 mechanics. A world is
kept only if it is solvable in 4–30 moves **and every listed mechanic matters**: turning that
mechanic's cells into floor changes the BFS optimum or solvability. Splits: test 1000–1099,
testb 1100–1159 (held out; forces one-way in 1100–1129 and lava in 1130–1159, which the
relevance filter makes rare in test), dev 2000–2059, train 10000–10999; no layout shared between
splits (checked). The held-out set is test + testb (160 worlds).

**Primary drawing: random glyphs.** `--glyphs random` redraws the same worlds with per-world
random letters for every mechanic cell (`.` `#` `S` `G` stay), so a model can't read rules off
conventional symbols (`~` lava, `k`/`D`, arrows). The default firmware bank and the harness use
it; the conventional drawing (`build_plain/`, `--glyphs plain`) is secondary.

## Firmware tools (text in, text out)

```
start(world_id)                         -> "world 1003 6x5, attempt 1: you are at (0,1)."
act(move)   up|right|down|left|skill    -> "moved right: now at (1,1)." / "...SUCCESS." / "...FAILURE."
practice(world_id, budget[, dreams=10, seed=1, log=0])   budget 1..20000, dreams 0..100 (else refused;
                                        the skill header keeps them in uint16)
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
python3 -I code/e3/worlds.py --glyphs random       # the same splits, random glyphs (primary)
code/e3/firmware/build.sh                          # primary bank -> code/e3/build/
code/e3/firmware/build.sh code/e3/build_plain results/e3/worlds/{test,testb,dev}.jsonl
P=vendor/QwenPU/.venv/bin/python
$P -I code/e3/verify_ref.py --jobs 8               # -> results/e3/verify_ref.json (primary)
$P -I code/e3/verify_ref.py --jobs 8 --build code/e3/build_plain --suffix "" --out results/e3/verify_ref_plain.json
$P -I code/e3/bridge_session.py                    # -> results/e3/bridge_session.json
python3 -I code/e3/sweep_budget.py                 # -> results/e3/budget_sweep_dev.json
python3 -I code/e3/harness.py --sleep-export 50 --out results/e3/harness_stub_mirror  # stub, 160 worlds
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

## Reading the conditions (after review, docs/REVIEW.md on worktree-dp-review)

- **Cost is one accounting for all conditions.** `real_interactions = experience_moves +
  act_calls`, where condition 2's 800 log moves count as experience exactly like condition 3's
  practice. Condition 2's logs are produced by the backend's own `practice(log=1)` call, and
  its trace tokens and seconds are charged to condition 2 (`total_trace_tokens`,
  `total_seconds`). Text is reported as prefill and decode tokens separately. On the GPU,
  compare measured `total_seconds`; nothing here projects GPU time.
- **Condition 3's success is the system's.** `act(skill)` plays the learner's move, so it
  equals the learner's own route success. **Condition 3b (`practice_text`)** blocks
  `act(skill)`: Qwen must play from the skill as text. Qwen-side use is shown by 3b and by the
  explanations, not by 3.
- **Explanations:** keyword recall is weak, because the firmware's own words ('slid', 'died')
  satisfy it. The pair score needs the world's symbol and the mechanic in one clause. The
  primary score for real runs is blind grading (`explanations_blind.jsonl`, condition hidden;
  key in `explanations_key.jsonl`). Copying the firmware's surprise lines is flagged, and the
  firmware's own explanation is scored on its own. The firmware states facts (blocked, jumped,
  picked up), not rule names, so it can't earn pair credit for one-way, teleport or key+door.
- **Per-mechanic** success is reported with n and Wilson 95% CIs. Don't headline it.
