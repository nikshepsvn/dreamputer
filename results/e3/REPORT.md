# E3 CPU groundwork: report

Built on Divyansh Agrawal's **QwenPU** / **Qwenputer** (code MIT, weights Apache-2.0). The firmware
runs on QwenPU's RV32 machine and follows its `calc` bridge. All checks use QwenPU's reference
machine `chipformer/rv/ref.py`, which is the spec the compiled circuit is checked against token for
token. **No GPU and no real Qwen were used.** Nothing below is a result about Qwen. Code and commands
are in `code/e3/README.md`.

Builds: `code/e3/build/e3_bridge.elf`, sha256 `ec577bea…dfb8869f`, build id `0x2ca5ab88`, bank
`0x412e2420` (test + dev). The random-glyph bank is `code/e3/build_rg/`. Toolchain: Homebrew clang 21.1.5
+ ld.lld 20, `-O2 -march=rv32im_zba`. Code is 26,352 B; rodata is 20,258 B (including the 160-world bank).

## 1. Generator and held-out split

`python3 -I code/e3/worlds.py` writes `results/e3/worlds/` deterministically. Re-running it gives the
same file sha256s, recorded in `manifest.json`.

| Split | ids | n | ice | one-way | teleport | lava | key+door | naive map plan reaches goal | median optimal moves |
|---|---|---|---|---|---|---|---|---|---|
| test | 1000–1099 | 100 | 39 | 13 | 32 | 16 | 41 | 37 | 9 |
| dev | 2000–2059 | 60 | 23 | 8 | 22 | 9 | 22 | 18 | 9 |
| train | 10000–10999 | 1000 | 407 | 126 | 313 | 171 | 432 | 305 | 9 |

- Every world is solvable in 4–30 moves. **Every listed mechanic matters:** turning its cells into
  floor changes the BFS optimum or solvability (`test_e3.py` re-checks this).
- No layout appears in two splits (checked by hash).
- "Naive map plan" means BFS on the drawn map with `#` and `~` blocked and everything else treated as floor,
  executed under the true rules. It reaches the goal in 37/100 test worlds, so 63% of test worlds
  defeat a planner that reads the map but not the rules.
- **Imbalance to note:** one-way (13) and lava (16) are rarer in test, because the relevance filter
  rejects them more often.
- `--glyphs random` gives the same worlds drawn with opaque per-world letters (asked for by E5).

## 2. Learner on ref.py: exact

`vendor/QwenPU/.venv/bin/python -I code/e3/verify_ref.py --jobs 8` → `verify_ref.json`.
Settings: budget 800 real moves, 10 dreams/step, seed 1, all 160 bank worlds. Each world runs one
full scripted session: error cases, `practice(log=1)`, `explain_skill`, an `act(skill)` rollout,
12 seeded manual moves, `save_skill`.

| Check | Result |
|---|---|
| Tool responses byte-identical, ref.py vs Python mirror | **4,861 / 4,861 calls, 160/160 worlds** |
| Practice log (every real move) identical | 160/160 |
| Skill block bytes identical after practice and after save | 160/160 |
| Q12 range seen (int16 limit ±32,767) | −4,096 … 4,095 (as the analytic bound says: \|q\| ≤ 4,096) |
| Learned greedy route reaches the goal | test 94/100, dev 57/60 |
| Random-glyph bank (24 worlds, separate build) | 676/676 calls identical, 24/24 logs and blocks |

Exact trace tokens per tool call on ref.py, over the 160 worlds:

| Tool | median | range / n |
|---|---|---|
| practice (800 moves, 10 dreams) | 771,542 | 736,522–841,299 |
| explain_skill | 13,197 | n = 160 |
| save_skill | 49,368 | n = 160 |
| start | 2,483 | n = 320 |
| act | 1,771 | n = 3,741 |

A practice call is about 2.6 minutes at E1's ~5,000 tok/s. That figure is a projection, not a GPU
measurement.

**Token level:** `bridge_session.py` drives the firmware through QwenPU's own `bridge.Session` with
the real Qwen3.5-4B tokenizer, which is exactly the circuit's capture path. **27/27 calls** echo the
mirror's response exactly (`bridge_session.json`). The largest call is 41 tokens (the capture cap is
80); the longest token is 9 bytes (the row is 16).

## 3. Budget, chosen on dev only

`python3 -I code/e3/sweep_budget.py` → `budget_sweep_dev.json`. Each cell is 60 dev worlds × 5 seeds;
the value is the fraction of runs whose learned route reaches the goal.

| budget | 50 | 100 | 200 | 300 | 400 | 600 | 800 | 1200 |
|---|---|---|---|---|---|---|---|---|
| 0 dreams | 0.020 | 0.023 | 0.100 | 0.167 | 0.253 | 0.430 | 0.547 | 0.713 |
| 10 dreams | 0.113 | 0.250 | 0.527 | 0.737 | 0.817 | 0.880 | **0.933** | 0.980 |

Default: **800 moves, 10 dreams.** This is the smallest budget with ≥ 90% success on dev. Dreaming
matters a lot here: at 800 moves, 0.933 with 10 dreams vs 0.547 with none.

## 4. Skills: persistence and refusals

Three cases (1003, 1010, 2005). Learn, `save_skill`, write the labeled file, start a fresh machine,
stage the block, `load_skill`, then `act(skill)`. **All 3 reach the goal with no practice** (10, 7 and
5 moves; 138,798 / 133,907 / 131,439 trace tokens for the whole restored session, most of it the
byte-wise checksum and copy in `load_skill`).

Refusals, all 3 cases × 9 controls refused:
- **Firmware** (blocks staged without the host check): empty slot, wrong name, wrong world,
  corrupted byte, other build.
- **Host** (`skillfile.load`): wrong name, wrong world, other build, corrupted file.

After a firmware refusal, `act(skill)` also refuses. (In `verify_ref_random_glyphs.json` the
`*_refusals_all_refused: false` lines only mean the persistence tests were not run there.)

## 5. Harness (five conditions), tested with a stub

`python3 -I code/e3/harness.py --worlds 100 --sleep-export 50` produced `harness_stub_mirror/`.
`... --backend ref --worlds 4` produced `harness_stub_ref/`.

**The model is a scripted stub, not Qwen.** These rows only show that the harness runs every
condition end to end and measures what E3 asks for.

| Condition (stub, 100 test worlds, k = 3) | success (any) | success (1st) | median real interactions | median text tokens (approx: chars/4) | explanation recall |
|---|---|---|---|---|---|
| 1 alone | 0.54 | 0.45 | 16 | 1,066 | 0.00 |
| 2 experience as text (same 800 moves as logs) | 0.59 | 0.58 | 10 | 3,243 | 0.00 |
| 3 practice | 0.94 | 0.94 | 809 | 993 | 0.385 |
| 4 restored skill | 0.94 | 0.94 | 9 | 976 | 0.385 |
| 5 sleep | not run (needs GPU LoRA); training data exported: 49 trajectories from 50 **train** worlds | | | | |

- **Ref backend (4 worlds):** the transcripts are identical to the mirror backend's (16/16). Median
  exact trace tokens per episode: alone 21,335; text 14,528; practice 779,285; restored 143,498.
- **Condition 2 baseline:** its logs are exactly the real moves `practice` makes (same seed), as
  text with positions and the key bit, which is what the learner observed. Verified equal to the
  firmware's own log on all 160 worlds.
- **Explanation score:** a keyword rubric per true mechanic (recall, plus false mentions).
  It is crude and should be checked by hand on the real Qwen outputs.

## Caveats and open items

- **Not done (needs the GPU stage):** any Qwen run; reading the skill block back from the chip
  state (save) and writing it into the snapshot (load) on the executor; condition 5.
- **Unfair-comparison risk:** the stub in condition 2 is a crude log reader. Real Qwen may use the
  logs much better or much worse. Condition 2 vs 3 is the claim that matters, and it is untested.
- **Practice is expensive:** ~0.77M trace tokens per practice. `load_skill` and `save_skill` are
  heavier than needed (byte-wise FNV over 4.8 KB); word-wise would cut that a lot if it matters.
- **Mechanic mix is uneven** (one-way and lava are rare), so per-mechanic results on test will have
  small n.
