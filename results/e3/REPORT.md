# E3 CPU groundwork: report

Built on Divyansh Agrawal's **QwenPU** / **Qwenputer** (code MIT, weights Apache-2.0). The firmware
runs on QwenPU's RV32 machine and follows its `calc` bridge. All checks use QwenPU's reference
machine `chipformer/rv/ref.py`, which is the spec the compiled circuit is checked against token for
token. **No GPU and no real Qwen were used.** Nothing below is a result about Qwen. Code and commands
are in `code/e3/README.md`. This revision answers @dp-review's E3 findings
(`docs/REVIEW.md` on `worktree-dp-review` @ 99eb29a); see the last section.

Builds (Homebrew clang 21.1.5 + ld.lld 20, `-O2 -march=rv32im_zba`; code 26,352 B, rodata
27,458 B including the 220-world bank):

| Build | Bank | ELF sha256 | build id | bank hash |
|---|---|---|---|---|
| `code/e3/build/` (**primary**) | test + testb + dev, random glyphs | `4f3e7827…8f3fee26` | `0x8e5d2b4f` | `0x97e645ec` |
| `code/e3/build_plain/` | the same worlds, conventional symbols | `99b6c258…68d94d06` | `0x78857fc8` | `0x7eac4e62` |

## 1. Generator and held-out splits

`python3 -I code/e3/worlds.py` writes the conventional drawing; `--glyphs random` writes the primary
drawing (same layouts and ids, opaque per-world letters for every mechanic cell). Both are
deterministic; the file sha256s are in `results/e3/worlds/manifest*.json`. Adding testb left the
existing test, dev and train files byte-identical.

| Split | ids | n | ice | one-way | teleport | lava | key+door | naive map plan reaches goal | median optimal moves |
|---|---|---|---|---|---|---|---|---|---|
| test | 1000–1099 | 100 | 39 | 13 | 32 | 16 | 41 | 37 | 9 |
| testb (new, held out) | 1100–1159 | 60 | 16 | 35 | 15 | 34 | 18 | 12 | 10 |
| **held-out total** | | **160** | 55 | **48** | 47 | **50** | 59 | 49 | |
| dev | 2000–2059 | 60 | 23 | 8 | 22 | 9 | 22 | 18 | 9 |
| train | 10000–10999 | 1000 | 407 | 126 | 313 | 171 | 432 | 305 | 9 |

- Every world is solvable in 4–30 moves. Every listed mechanic matters: turning its cells into floor
  changes the BFS optimum or solvability.
- No layout appears in two splits.
- testb forces one-way (1100–1129) or lava (1130–1159), each with 0–2 other random mechanics.
- "Naive map plan" = BFS on the drawn map with walls and lava blocked, executed under the true
  rules. It fails on 111/160 held-out worlds.
- **The random-glyph drawing is primary.** The conventional symbols (`~`, `k`/`D`, arrows,
  digits) carry priors that would help conditions 1 and 2.

## 2. Learner on ref.py: exact (both builds)

`vendor/QwenPU/.venv/bin/python -I code/e3/verify_ref.py --jobs 8` → `verify_ref.json` (primary).
`... --build code/e3/build_plain --suffix "" --out results/e3/verify_ref_plain.json` → plain build.
Settings: budget 800, 10 dreams, seed 1, all 220 bank worlds. Each world gets a full scripted
session: error cases, an oversized budget (70,000), `practice(log=1)`, `explain_skill`, an
`act(skill)` rollout, 12 seeded manual moves, `save_skill`.

| Check | primary | plain |
|---|---|---|
| Tool responses byte-identical, ref.py vs Python mirror | **6,846 / 6,846** (220/220 worlds) | 6,846 / 6,846 |
| Practice log (every real move) identical | 220/220 | 220/220 |
| Skill block bytes identical after practice and after save | 220/220 | 220/220 |
| Budget 70,000 refused (the header keeps budget in uint16) | 220/220 | 220/220 |
| Q12 range seen (int16 limit ±32,767) | −4,096 … 4,095 | same |
| Learned route reaches the goal: test / testb / dev | 94/100, 58/60, 57/60 | same (dynamics don't depend on glyphs) |

Exact trace tokens per tool call (primary, 220 worlds):

| Tool | median | min–max | n |
|---|---|---|---|
| practice (800 moves, 10 dreams) | 770,341 | 736,522–841,659 | 220 |
| explain_skill | 13,008 | 8,089–36,962 | 220 |
| save_skill | 49,371 | 49,205–49,530 | 220 |
| start | 2,664 | 2,008–3,322 | 440 |
| act | 1,772 | 1,643–2,266 | 5,086 |

The run first printed `practice_tokens_*` wrongly: it counted the new oversized-budget refusal
call (median 5,905 tokens) as the first practice call. The JSON summaries were recomputed from that
same run's stored per-call counts; no call was re-run. The script is fixed and the logs carry a
note.

**Token level:** `bridge_session.py` drives the primary build through QwenPU's own
`bridge.Session` with the real Qwen3.5-4B tokenizer (the circuit's capture path) on 5 worlds,
including 1105 and 1140 from testb. **45/45 calls** echo the mirror's response exactly. The largest
call is 41 tokens (the cap is 80); the longest token is 9 bytes (the row is 16).

## 3. Budget, chosen on dev only

`python3 -I code/e3/sweep_budget.py` → `budget_sweep_dev.json`. Each cell is 60 dev worlds × 5 seeds;
the value is the fraction of runs whose learned route reaches the goal. Dynamics don't depend on
glyphs, so this holds for both drawings.

| budget | 50 | 100 | 200 | 300 | 400 | 600 | 800 | 1200 |
|---|---|---|---|---|---|---|---|---|
| 0 dreams | 0.020 | 0.023 | 0.100 | 0.167 | 0.253 | 0.430 | 0.547 | 0.713 |
| 10 dreams | 0.113 | 0.250 | 0.527 | 0.737 | 0.817 | 0.880 | **0.933** | 0.980 |

Default: 800 moves, 10 dreams, the smallest budget with ≥ 90% success on dev.

## 4. Skills: persistence and refusals

Four cases (1003, 1010, 2005, 1105), on both builds. Learn, save, write the labeled file, start a
fresh machine, stage it, `load_skill`, `act(skill)`. **All 4 reach the goal with no practice**:
10, 7, 5 and 12 moves; whole restored session 138,778 / 133,855 / 132,229 / 144,349 trace tokens
(primary). Refusals, all 4 cases:
- **Firmware:** 5 controls refused (empty slot, wrong name, wrong world, corrupted byte, other
  build).
- **Host:** 4 controls refused (wrong name, wrong world, other build, corrupted file).

## 5. Harness (five conditions + 3b), tested with a stub

`python3 -I code/e3/harness.py --sleep-export 50 --out results/e3/harness_stub_mirror` covers all
160 held-out worlds with random glyphs. `... --backend ref --worlds 4 --out
results/e3/harness_stub_ref` runs on ref.py. **The model is a scripted stub, not Qwen.** These
rows only show that every condition runs end to end and is measured the same way.

| Condition (stub, 160 held-out worlds, k = 3) | success (any) [95% CI] | median real interactions (experience + acts) | median text prefill / decode (chars/4) |
|---|---|---|---|
| 1 alone | 0.556 [0.479, 0.631] | 14 (0 + acts) | 657 / — |
| 2 experience as text | 0.631 [0.554, 0.702] | **810 (800 + acts)** | 3,027 / — |
| 3 practice (act via skill) | 0.950 [0.904, 0.974] | 809 (800 + acts) | 674 / — |
| 3b practice, play from text | 0.950 [0.904, 0.974] | 809 (800 + acts) | 666 / — |
| 4 restored (800 inherited) | 0.950 [0.904, 0.974] | 9 (0 + acts) | 655 / — |
| 5 sleep | not run (needs GPU LoRA); 49 trajectories exported from 50 **train** worlds | | |

**Same accounting on ref.py** (4 worlds; medians; condition 2 includes producing its logs):

| Condition | real interactions | total trace tokens | total seconds (CPU ref.py) | text prefill / decode (chars/4) |
|---|---|---|---|---|
| 1 alone | 11 | 21,335 | 0.24 | 526 / 275 |
| 2 experience as text | 807 | 803,644 | 8.1 | 3,032 / 187 |
| 3 practice | 807 | 779,285 | 12.7 | 586 / 279 |
| 3b practice_text | 807 | 778,669 | 10.9 | 584 / 279 |
| 4 restored | 7 | 143,438 | 1.6 | 568 / 280 |

- These seconds are CPU `ref.py` time and say nothing about GPU cost. The real comparison is the
  measured `total_seconds` on the GPU.
- **Text token counts in both tables are the stub's chars/4 approximation and undercount.**
  With a real Qwen tokenizer, condition 2's prompt (the 800-move logs) is **~5.8–6.7k tokens**
  (measured), about 2× the ~3.0k shown, because coordinates tokenize poorly. Real runs count
  with the tokenizer (`text_token_count: "tokenizer"` in `summary.json`).
- Per-mechanic success (n and Wilson CIs) is in `summary.json` (`per_mechanic`). With the stub,
  key+door is near 0 for 1/2 only because the stub can't plan around a key.
- 3b equals 3 here because the stub replays the printed route exactly. Real Qwen may not.

## Response to the review (E3-1 … E3-7)

| Finding | Status | What changed |
|---|---|---|
| E3-1 condition 2's real interactions left out the 800 log moves | **fixed** | One accounting for every condition: `real_interactions = experience_moves + act_calls`; condition 2's log moves are experience. Condition 4 reports `inherited_experience_moves`. |
| E3-2 keyword scoring rewards copying firmware words | **fixed** | Added symbol→mechanic pair scoring (the world's own symbol and the mechanic in one clause), a firmware-copy flag, a separate score for the firmware's own explanation, and a blind grading export (`explanations_blind.jsonl`, condition hidden; key apart). Blind grading is the primary score for real runs; keyword recall is kept but labeled weak. |
| E3-3 condition 3's success is the tabular policy's | **addressed** | Documented as the system's success. Added condition **3b `practice_text`**: `act(skill)` blocked, Qwen plays from the skill as text. Qwen-side evidence = 3b, the explanations and 4. |
| E3-4 cost must be comparable and measured the same way | **fixed in the harness** | Condition 2's logs are now produced by the backend's own `practice(log=1)` (checked equal to the spec each time); its trace tokens and seconds are charged to it (`total_trace_tokens`, `total_seconds`). Text is split into prefill and decode. On the GPU these become measured wall-clock. If condition 3 turns out to cost much more than condition 2, the report must say so. |
| E3-5 default glyphs are guessable | **fixed** | The random-glyph bank is the primary build and the harness default, fully verified (220 worlds). Plain is kept as secondary, also fully verified. |
| E3-6 uneven mechanic counts | **fixed** | New held-out split testb (60): held-out one-way n = 48, lava n = 50. Per-mechanic results carry n and Wilson 95% CIs. |
| E3-7 uint16 budget could wrap | **already guarded; now tested** | `e3.c` dispatch refuses budget > 20,000 and dreams > 100 before they reach the header. Commented, and `verify_ref.py` tests a 70,000 budget: refused 220/220. |
| E3-8 scope: the conditions' tools run on the CPU, not the circuit | **stated** | `GPU_PLAN.md` has a scope table. The write-up must say "practice on the compiled circuit (exact); interaction tools on `ref.py` / its bit-exact mirror (every call replayed on `ref.py`); Qwen alongside". In-model episodes only if stage C is done. |
| E3-9 skill blocks from `ref.py` RAM, not read back from the circuit | **added** | `circuit_tap.py` (E5's mapping) reads the skill block straight out of the executor's state; `gpu_practice.py` compares the longest row per batch with `ref.py`'s. CPU self-test on the **budget-3 dry-run program** run to HALT (3 practice moves, 53,551 tokens, 19 non-zero skill-block words; not an 800-move practice): read-back equals `ref.py` on all 8,192 RAM words, skill block included. This needs both RAM value blocks (columns 2–33 for `sw`, 34–65 for `sb`/`sh`); block A alone gets 15 words wrong (`circuit_tap_selftest_blockA_only.json`). The 800-move skill-block read-backs come from GPU stage A (`circuit_readback` per batch). |
| E3-10 cost: batch share vs B = 1 | **both reported** | `gpu_seconds` (share of a B = 32 batch, ≈ 26 s/world estimated) and `gpu_seconds_alone` (trace × B = 1 rate measured on 2 worlds, ≈ 2.5 min estimated); both are carried per episode. |
| E3-11 batched decoding isn't bit-identical | **fixed layout, logged** | `harness.py --batch-size N`: each condition in id order, fixed chunks; `[chunk, row]` per episode; model setup logged; no mixing of batch 1 and batched within a condition. Reproducibility checked on CPU (tiny model, same layout twice: identical). |

## Scope (for the write-up)

Practice (the skill) runs on QwenPU's compiled circuit in GPU stage A, checked on every token and
by a direct read-back of the skill block. The interaction tools in conditions 1–4 run on the CPU:
the bit-exact mirror, with every call replayed on `ref.py` (`replay_ref.py`; on the stub run,
see `harness_stub_mirror/replay_ref.json`). Qwen runs alongside in transformers. Only the optional
stage C runs whole episodes inside the merged model.

## Episode rule (all conditions, from the stage B relaunch on)

Each episode lasts **until the first success or k = 3 failed attempts**, the same for every
condition. The explanation question is asked right after that point (after the first success,
or after the last failed attempt). A backstop cap of `52 × k + 20` turns exists but shouldn't
bind. The pilot ran under the older rule (episodes could continue after success) and with a
400-token per-turn cap. It is **plumbing only: its condition rates are invalid as a comparison**
(the cap ended most failures in the reasoning conditions). Pilot
explanations are kept but unscored.

## Caveats and open items

- **Not done (needs the GPU stage):** any Qwen run; reading the skill block back from, and writing it
  into, the chip state on the executor; condition 5.
- **The deciding comparison is untested:** condition 2 vs 3/3b on real Qwen. The stub's
  condition-2 log reader is crude.
- **Practice is expensive:** ~0.77M trace tokens per practice; with the new accounting,
  condition 2 carries the same experience cost. `load_skill` and `save_skill` are heavier than
  needed (byte-wise FNV over 4.8 KB).
- **The pair score is a heuristic.** Use blind grading for the real numbers.
