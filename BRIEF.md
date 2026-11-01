# Brief: Dreamputer experiments

You are picking up a research project called **Dreamputer**. Read this whole brief before doing anything. It tells you what is already known, what to build, how to measure it, what has already gone wrong for us, and when to stop and ask the human.

## 1. The idea in one paragraph

Qwenputer and QwenPU (by Divyansh Agrawal) compile an exact 32-bit RISC-V computer into the weights of Qwen3.5-4B. Qwen3.5's Gated DeltaNet layers are used as exact RAM, and none of the computer's weights are trained. Dreamputer runs a **learning program** on that inner computer. The model practices a task inside its own recurrent state, learns a small exact skill, can explain it, and saves it as state that can be restored later. The long-term research question, and the reason the project exists:

> **Can a language model's own layers learn to use a skill that the compiled computer wrote into memory, without the skill passing through text?**

If yes, skills become loadable "cartridges" that shape the model's behavior directly, with no fine-tuning per skill and no context tokens. If no, Dreamputer is still a self-contained, sealed skill engine, which is useful but modest. Your job is to find out, honestly.

## 2. Sources (read these first)

- QwenPU repo: https://github.com/divagr18/QwenPU (`README.md`, `docs/vx.md`, `docs/rv32.md`)
- Qwenputer repo: https://github.com/divagr18/qwenputer (branches `npu` and `rv-store` for the in-weights filesystem)
- Qwenputer blog: https://divagr.com/blog/qwenputer
- Oversight follow-up (in-weights monitor, planted "answer key"): https://divagr.com/blog/building-oversight-tools-into-a-models-weights.md
- Models on Hugging Face: `divagr1925/QwenPU`, `divagr1925/Qwen3.5-4B-Qwenputer`, `divagr1925/Qwen3.5-4B-Qwenputer-Filesystem`
- Phase-1 code and results: `dreamputer-phase1.zip` (supplied with this brief). Read its `README.md`.

Key files in the QwenPU repo:
- `chipformer/rv/ref.py`: the reference RV32 machine. It is the spec the compiled circuit is checked against token for token. `Machine.from_program(elf.program(path)).run()` gives the exact trace, and `ref.trace_stats` gives token counts.
- `chipformer/rv/chat.py` (`RvChat`): decoding with Qwen and the chip layers. Chip tokens run only the chip layers and are **invisible to Qwen's layers**.
- `chipformer/rv/tritonexec.py` (`Executor2`): the GPU executor (one CUDA graph per token; takes B rows).
- `chipformer/rv/firmware.py`, `chipformer/rv/hf.py`: loading a program snapshot into the chip layers' DeltaNet state.
- `chipformer/rv/env/`: `rom.ld`, `crt0.S`, `rt.h`, and `calc/calc.c` (the `calc` tool firmware, built with `-DBRIDGE`).

## 3. What is already known (phase 1, CPU only)

All numbers below come from the phase-1 zip. Re-run them before you rely on them.

- **Machine contract:** RAM at 0x0–0x8000 (32 KB, stack at the top), read-only data at 0x20000, code at 0x40000. `ecall` a7=1 is putchar(a0) and a7=93 is exit(a0). RV32IM + Zba, no FPU, no libc (provide your own `memset`/`memcpy`).
- **Learner:** Dyna-Q in fixed point (Q12) on three gridworlds (cliff walk 12×4, lava maze 8×5, lava maze 12×8). It learned in 450/450 native runs (3 worlds × 5 dream settings × 30 seeds). Code is 5.6 KB; learned state is about 3 KB for 96 states.
- **Exact cost** on the reference machine (median of 8 seeds): 134k–2.6M trace tokens to learn a skill, at about 1.6–1.75 tokens per instruction. That is 0.7–13 minutes at 3,300 tokens/s, QwenPU's published L4 executor speed. These are *projections*; nobody has measured them on a GPU yet.
- **Dreaming:** cuts real steps 3–6×, but **does not save compute** when the environment is simulated by the same CPU. A real step costs about 108 instructions and a dream update about 36. Dreaming pays only when real steps are expensive, for example when Qwen chooses moves in text (one text token is about 62 ms on an L4 vs about 0.3 ms per trace token).
- **Persistence:** learn, copy the fixed state block (0x5000), load it into a fresh recall-only program, and it solves immediately (3,793 trace tokens on the reference machine). Controls passed: an empty block reports no skill; a skill from the wrong world fails.
- **Checks that held:** the RV32 build's output is byte-identical to the native build; the instruction counts from the phase-1 emulator and the reference machine are identical; skipping per-episode evaluation does not change learning (evaluation never touches the RNG).

## 4. Rules for how you work

1. **Never fabricate or round up a result.** Every number you report must come from a run you did, with the seed and command logged. If something fails, report the failure. Negative results are valuable here.
2. **Verify against the reference.** Anything run on the compiled layers (executor or checkpoint) must be checked against `ref.py` (token-for-token where the repo's tools allow it). Report mismatches immediately; do not work around them.
3. **Baselines are mandatory.** Every claim of "Dreamputer helps" needs the baselines listed in each experiment. The most important one is **Qwen given the same experience as text in its context**. Without it, a skeptic will rightly say "you just gave it more information."
4. **Label every skill file** with a header: world or task ID, format version, target computer build. Refuse to load a mismatch. (Phase 1 showed a wrong skill fails silently.)
5. **Keep the human in the loop on spend.** Ask before any single job over 4 GPU-hours, any total spend over $50, or renting anything larger than one 80 GB GPU.
6. **Credit and license.** QwenPU/Qwenputer code is MIT; the weights are Apache-2.0 as a modification of Qwen. Credit Divyansh Agrawal's work clearly in everything you write.
7. **Run downloaded code carefully:** clone into its own directory and run Python from your own scripts' directory, with `python -I` where practical.

## 5. Experiments, in order

Each experiment has a goal, method, measurements and a pass bar. Do them in order; later ones depend on earlier ones. Stop after any experiment that fails its pass bar and report before continuing.

### E1. Validate phase 1 on the real compiled layers (24 GB GPU, about 1–2 hours)

- **Goal:** confirm the learner runs exactly on the compiled circuit and measure real speed.
- **Method:** set up QwenPU (`uv sync --extra hf`). Load the phase-1 learner ELF (8×5 lava maze, 10 dreams/step, one fixed seed) into the chip layers using the repo's firmware/snapshot path. Run it free on the GPU executor and check every step against `ref.py`. Then do the same for the 12×8 maze.
- **Measure:** exact match (yes/no and first mismatch, if any); trace tokens; wall-clock tokens/s; minutes to learn. Compare to the phase-1 projections.
- **Pass:** exact match on both runs; measured speed within 2× of projection.

### E2. Batching (same GPU, about 1 hour)

- **Goal:** find out how many learners can run side by side.
- **Method:** run B = 1, 8, 32, 64 independent learners (different seeds) with `Executor2`'s batch dimension, if the repo supports it for this program; otherwise document why not.
- **Measure:** total tokens/s and per-learner tokens/s for each B; exactness for each row.
- **Pass:** a clear throughput curve. No pass/fail; this informs the later experiments.

### E3. The "let me practice" demo with hidden rules (40–80 GB GPU)

- **Goal:** show Qwen gains a skill by practicing that it could not get by reasoning.
- **World:** a family of gridworlds with **hidden mechanics**. Qwen sees the map and the goal but is not told the rules. Mechanics: ice (slide until blocked), one-way doors, teleporter pairs, lava, a key that opens a door. Generate many random instances and keep a held-out test set.
- **Interface:** reuse the `calc`-style bridge pattern (`env/calc/calc.c`, `-DBRIDGE`). Qwen calls tools such as `practice(world_id, budget)`, `act(move)`, `explain_skill()`, `save_skill(name)` and `load_skill(name)`, and the firmware answers in text. This is the middle-column setup: skills reach Qwen only as text, which is expected for now.
- **Conditions, each on the same test worlds:**
  1. **Qwen alone:** reasons from the map, gets k attempts with success/failure feedback.
  2. **Qwen + experience as text:** the same real interaction budget the inner learner uses, given to Qwen as episode logs in context. **This is the key baseline.**
  3. **Qwen + practice:** the inner learner practices, then Qwen acts via the learned policy and explains it.
  4. **Restored skill:** fresh session, load the saved skill, act with no practice.
  5. **After sleep (optional):** LoRA-tune Qwen on trajectories from the learned policies, wipe the state, test on the *same* worlds and on *new* worlds.
- **Measure:** success rate, steps to goal, real interactions used, total tokens (text and trace separately), wall-clock time, and correctness of Qwen's explanation (does it name the hidden mechanics?).
- **Pass:** condition 3 beats condition 2 by a clear margin on held-out worlds, at comparable cost. If it doesn't, say so plainly.
- **Models:** start with Qwen3.5-4B (the existing QwenPU/Qwenputer checkpoints). Optionally repeat with a larger model run alongside the computer; see section 7.

### E4. Learning a person's preferences (CPU first, then GPU)

- **Goal:** show exact, fast, inspectable preference learning.
- **Simulated user:** a hidden preference table over situations (e.g. recipient: manager/teammate/client/friend × urgency: normal/urgent) and styles (formal/casual × short/long × bullets/prose). Acceptance is noisy (e.g. 85% for the preferred style, 20% otherwise). At interaction N/2 the user's preferences **drift** for one situation.
- **Learner:** a contextual bandit (Beta counts with Thompson sampling, or UCB) in fixed point on the RV32 machine, with optional decay of old evidence.
- **CPU stage:** run it on the reference machine against the simulated user. Measure acceptance rate over time, interactions to reach 80% of the oracle, recovery after drift, and trace tokens per decision.
- **GPU stage:** Qwen turns each request into situation codes and writes drafts in the chosen style. A user model reads drafts and accepts, rejects or edits. Qwen turns edits into style signals.
- **Baselines:** random style; always the most common style; **Qwen with text memory notes** (it keeps a free-text "user preferences" note and updates it); oracle.
- **Pass:** the bandit reaches 80% of the oracle in fewer interactions than the text-memory baseline and recovers from drift faster.

### E5. The frontier: skills read directly from state (the core research question)

Do this only after E1 passes. Use a **small model (Qwen3.5-0.8B or 2B)**.

- **Goal:** test whether Qwen's layers can be trained once to use skill state the computer writes, then generalize to skills and worlds never seen in training.
- **Suggested design** (you may propose a better one; justify it):
  - Have the compiled computer write a fixed-size **skill readout** for the current situation (e.g. the learned action values for the agent's current state) into a small set of reserved residual dimensions at each text token. The QwenPU exit currently keeps 23 chip dims for text tokens (output code, tau, mu); this adds K more.
  - Add a small trainable projection from those K dims into Qwen's residual stream, plus a LoRA if needed. These are the only trained parameters, trained **once** across many worlds.
  - The skill content never appears as text.
- **Training data:** many hidden-rules worlds (from E3's generator), each with a skill the inner learner practiced. Train the model to act well given the readout.
- **Test conditions on held-out worlds and held-out mechanics:**
  1. No skill (readout zeroed).
  2. Correct skill.
  3. **Wrong skill** (from a different world): should *hurt* or be ignored, not help.
  4. **Shuffled skill** (right values, wrong states).
  5. Skill as text in context (the middle-column baseline).
- **Measure:** success rate per condition; whether gains hold on mechanics never seen in training; text-fidelity check against base Qwen (KL on the repo's `textcheck` prompts) to confirm normal behavior is preserved.
- **Pass:** correct skill ≫ no skill on held-out worlds; wrong and shuffled skills do not help; the gain holds at least partly on held-out mechanics. That is the result the project hinges on.
- **Report also:** the safety implication. If a state file can change behavior with no visible text, write down how such a "skill" could be misused and what a minimal signing/inspection scheme would look like.

### E6 (optional). A learning instruction for the computer

- **Goal:** cut the cost of a learning update about 10–20×, following QwenPU's vector-unit precedent (it cut stories260K from 2.43M to 53K trace tokens per story token).
- **Method:** first model a fused "TD-update" instruction in `ref.py` (or a fork of it) and in the phase-1 emulator, and measure the token savings on the phase-1 sweep. Only then consider compiling it into the circuit, which is a large job following the patterns in `docs/vx.md` and `chipformer/q35/`. Ask before starting the circuit work.

## 6. Pitfalls we already hit or expect

- **Chip tokens are invisible to Qwen's layers** in the current design. Anything Qwen needs to know from the computer must be printed as text (E3, E4) or go through the new readout (E5).
- **Dreaming is not free** on this CPU (section 3). Report it in terms of saved *real* interactions and saved *Qwen thinking*, not saved compute, unless you measure otherwise.
- **Head shapes differ across Qwen sizes.** Qwen3.5-4B has 16 key and 32 value DeltaNet heads; Qwen3.8-27B has 16 and 48. The compiler assumes the 4B layout. Porting is a project of its own; don't start it without asking.
- **Checkpoint sizes:** the merged QwenPU checkpoint is 26.7 GB (needs a 40 GB+ GPU to load whole); the chip layers alone fit on 24 GB. A larger Qwen is easier to run *alongside* the computer than merged into it, because text tokens see only Qwen's embedding plus a few kept dims.
- **Fixed point:** the phase-1 learner uses Q12 values in int16. Larger rewards or longer horizons can overflow; check ranges.
- **Batched decoding** of Qwen's text is not bit-identical to batch-1 (the repo documents this). The circuit is still exact; don't confuse the two.
- **Skill labels:** a skill loaded into the wrong world fails silently unless the header check refuses it.

## 7. Hardware and budget guide

| Stage | Hardware | Rough cost (Nov 2026 list prices) |
|---|---|---|
| CPU work (E4 CPU stage, E6 modelling) | Any machine | $0 |
| E1, E2 | One 24 GB GPU (L4 or RTX 4090) | ~$0.34–0.59/h, a few hours |
| E3, E4 GPU stage with Qwen3.5-4B | One 40–80 GB GPU | ~$1–2/h |
| E3 with Qwen3.8-27B alongside the computer | One 80 GB GPU (A100/H100) | ~$1.1–2/h |
| E5 with Qwen3.5-0.8B/2B | One 24–48 GB GPU | ~$0.3–0.8/h, a few GPU-days at most |

Prices move; check before renting, and follow the spend rules in section 4.

## 8. What to deliver

- A repository (or folder) with: all code, build scripts, the exact commands for every result, seeds, and raw result files (JSON/CSV).
- A `RESULTS.md` with one table per experiment: conditions, n, medians and spread, pass/fail against the bar above. Put failures and surprises next to the successes.
- A short write-up (2–4 pages) with:
  - what was shown;
  - what was not;
  - the answer to the core research question, as far as the evidence goes;
  - the safety notes from E5;
  - recommended next steps.
- A 30–60 second screen recording or GIF of the E3 demo if it works: Qwen fails, practices, explains, succeeds, and later restores the skill.

## 9. When to stop and ask

- After E1 if anything is inexact, or if speed is more than 2× worse than projected.
- Before any spend above the limits in section 4.
- Before porting to a different Qwen size or starting circuit work (E6).
- If a result looks too good: check the baselines and for leakage (the test worlds must not appear in training data or prompts) before reporting it.
