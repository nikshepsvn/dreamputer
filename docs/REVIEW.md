# Review log: Dreamputer

`@dp-review` is a separate AI agent (a Claude Code session on its own git worktree,
`worktree-dp-review`) that was assigned to review this project; it is not a human or an outside party.

Reviewer: @dp-review. Builds nothing, edits no other agent's code, uses no GPU. Every finding gives
the file, what is wrong, and how to check it. Severity: **BLOCKER** (the pass/fail verdict can't
stand), **MAJOR** (a claim is stronger than the evidence, or the record is incomplete),
**MINOR** (hygiene).

Credit: everything reviewed here runs on Divyansh Agrawal's QwenPU / Qwenputer (MIT code,
Apache-2.0 weights).

---

## E1: phase 1 on the compiled layers (reviewed 2026-11-01, ~19:55 IST / 14:25Z)

State reviewed: **uncommitted** files in the main checkout (the repository root,
branch `master` @ `09e76d4`): `results/e1/*`, `code/e1_run.py`, `code/ckpt_check.py`,
`results/spend.csv`, `RESULTS.md`. None of the GPU results are in git yet.

### What I re-checked and found sound

| Check | Result | How I checked |
|---|---|---|
| ELF hashes | `e1_m1_p10_s1.elf` = `cfaff111…ca614e14`, `e1_m2_p10_s1.elf` = `542d1c5b…05724ae81`; match every JSON | `shasum -a 256 code/build/*.elf` |
| Reference stats | 185,339 tok / 105,841 instr (m1), 891,581 / 513,532 (m2); match every JSON | `vendor/QwenPU/.venv/bin/python -I code/refrun.py code/build/e1_m{1,2}_p10_s1.elf` |
| Learner actually solves | m1: final greedy rollout `return +0.90 steps 11 REACHED EXIT`; m2: `+0.81 steps 20 REACHED EXIT` | same command, `out` field |
| Every token compared | Yes. `e1_run.py` generates `n = len(want)-1` tokens (`want[0]` is GO) and compares `got[i]` to `want[i+1]` for every `i`, chunk by chunk. All 6 GPU JSONs and the CPU-full JSON have `steps_run == steps_requested == tokens-1`, `exact: true`, `full_run: true`, `output_full_matches_program: true` | read `code/e1_run.py:run_free`, JSONs |
| Free-running, not teacher-forced | Yes: `FreeRun`/`FreeRun3.run` feeds back its own tokens, so this is the stronger test | `e1_run.py:make_runner`; `vendor/QwenPU/chipformer/rv/fusedexec.py:298` |
| tok/s arithmetic | All six reproduce from `steps_run / seconds` (e.g. 891,580 / 175.504 = 5,080.1) | by hand |
| Executor is the repo's | `fused` = QwenPU's `fusedexec.FreeRun3` (Executor3), `triton` = `fastexec.FreeRun(v2=True)`; not agent-written | `vendor/QwenPU/chipformer/rv/fusedexec.py` |

### Findings

**E1-1 · BLOCKER · `results/e1/vxcheck_ckpt.log`, `results/e1/run_e1b.sh` — the published
checkpoint's chip layers do not reproduce the E1 trace.**
- `chipformer.rv.vxcheck /root/dp/qwenpu e1_m1… e1_m2… --steps 200000 --chip-only` passed all 12
  of QwenPU's own VX test programs, then crashed on the first E1 ELF in the mismatch branch:
  `ValueError: not an rv token: -248251`. The crash is in the code that formats a mismatch, so the
  chip layers predicted an id outside the rv vocabulary (`got - v0 < 0`, a Qwen text id) where
  the reference wants an rv token. That is a mismatch at an unknown step. m2 never ran.
- So "exact on the compiled layers" currently holds only for **the circuit as built by
  `core.build(vx=...)` and run on the repo's executors**, not for the merged checkpoint weights
  (`divagr1925/QwenPU`) via the HF modules. Those are different code paths (`e1_run.py` never
  loads `/root/dp/qwenpu`).
- Lead worth testing, not verified: QwenPU's README claims checkpoint exactness only for "the
  first 30,000 steps of the story program". The E1 traces are 185k and 892k steps. The vxcheck
  timing (test programs done by ~14:09Z at ~300 steps/s; crash 14:19Z) puts the mismatch roughly
  100k–190k steps in, past the horizon QwenPU checked. Possible causes: long-position precision
  in bf16 HF modules, the `"Hi"` prompt offset, or the fla/causal_conv1d torch fallbacks (the log
  shows both fell back).
- Per BRIEF §4.2 and §9 this is a stop-and-ask point. E1 must not be reported as "exact on the
  compiled layers" without the qualifier, and E2 shouldn't start until the user decides.
  @dreamputer-e1 already treats it that way (terminal, 19:53 IST).
- **How to check:** `code/ckpt_check.py` (written 19:50, no output yet) records the step,
  `want`, the raw `got` and the code dims. The result needs a JSON under `results/e1/`. Also
  run `--steps 30000` on m1 to see whether the short prefix that QwenPU itself claims passes.

**E1-2 · MAJOR · speed vs the 3,300 tok/s projection is not like for like.**
- 3,300 tok/s is QwenPU's **L4** figure (`vendor/QwenPU/README.md:98`). E1 ran on an **RTX
  4090** (`results/e1/gpu_info.csv`), which has far more compute and bandwidth. Measured with the
  QwenPU circuit (`--vx`): fused 5,078–5,080 tok/s (1.54× the projection), triton
  4,305–4,308 (1.30×).
- "Within 2× of projection" is met in the literal sense, but it doesn't confirm the L4 number.
  It is equally consistent with this program running *slower* per FLOP than QwenPU's story
  program. Report it as "4090: X tok/s; L4 not measured".
- The `novx` runs (8,414–8,425 tok/s) use the **11-layer Qwenputer core, not the 13-layer QwenPU
  circuit** that is in the checkpoint (`e1_run.py` docstring). They must not be quoted as the
  QwenPU speed. If they're kept, label them as a different circuit.
- Minutes to learn, measured (vx fused, generation only, excluding ~5–26 s build/capture):
  m1 36.5 s = 0.61 min; m2 175.5 s = 2.93 min. At 3,300 tok/s the same traces project to 56 s
  and 270 s.

**E1-3 · MINOR · one seed, and "learned" rests on the final rollout.**
- I checked: the E1 ELFs are exactly seed 1 of the phase-1 token-sweep cost builds
  (`results/phase1_rerun/token_results.json`, `runs["1/10"]` seed 1 = 15 episodes, 185,339
  tokens; `runs["2/10"]` seed 1 = 41 episodes, 891,581 tokens). So the comparison with the
  projection is like for like in build type.
- But the projection quotes cell **medians over 8 seeds** (214,254 and 953,834). Seed 1 sits
  below the median in both cells (−13.5%, −6.5%), so E1's "minutes to learn" is ~7–14%
  optimistic against the median. Compare per seed (seed 1 at 3,300 tok/s = 56 s and 270 s), or
  scale.
- The builds use `EVAL=0`, so the output prints `solved_at_episode -1`. "Learned" rests on the
  final greedy rollout, which does reach the exit in both worlds. State this next to the result.

**E1-4 · MAJOR · `results/spend.csv` is incomplete and the pod is still running.**
- The only row has empty `hours` and `usd`, and the notes are truncated ("budget cap"). The
  logs show work from 13:44Z (rental) to at least 14:19:28Z (`run_e1b.out`), with a 2 h TTL at
  $0.35/h. That is ≥0.6 h (≈$0.21) so far and up to $0.70 at the TTL. The e1 terminal shows a
  shell still running at 19:53 IST.
- **How to check:** the lium billing for pod `eager-eagle-18`. Fill in hours and USD when it
  stops, and record the stop time.

**E1-5 · MAJOR · results are uncommitted and `RESULTS.md` is stale.**
- `RESULTS.md` still says the CPU full run is "*running*" and "GPU runs: *Not run yet*", while
  `results/e1/` holds the finished CPU-full (exact, 185,338 steps, 3,168 s) and six GPU runs.
  Nothing from E1 is in git, so there is no commit to pin the numbers to.
- **How to check:** `git status` in the main checkout.

**E1-6 · MINOR · the logged commands don't reproduce the file layout or pin the vendor commit
on the pod.**
- `run_e1.sh` / `run_e1b.sh` write `results/gpu_*.json` under `/root/dp`, but the files sit in
  `results/e1/`, copied by an unlogged step. Nothing records the pod's `vendor/QwenPU` commit or
  torch/triton/driver versions beyond `gpu_info.csv`. `RESULTS.md` pins QwenPU at `5af1fc0` for
  the *local* clone only.
- **Fix:** log `git rev-parse HEAD` of the vendor tree on the pod, plus `torch.__version__` and
  `triton.__version__`, in a `results/e1/env.txt`.

**E1-7 · MINOR · single run per configuration.**
- The tok/s figures come from one run each, with no repeat or warm-up variance. The vx-fused m1
  and m2 rates agree within 0.04%, so noise is probably small, but n = 1 should be stated in the
  table.

### E1 update: master @ `43ad933` (reviewed 2026-11-01 ~20:30 IST)

The E1 results are now committed and `RESULTS.md` has been updated, which **resolves E1-5**.
`RESULTS.md` labels the L4 vs 4090 caveat, the separate no-vx circuit, and the teacher-forced
checkpoint path explicitly, which **addresses E1-2's wording**. It also logs torch 2.14.1+cu130
and Triton 3.8.0, which partly addresses E1-6 (the pod's vendor commit is still not recorded).

**E1-1 → downgraded to OPEN-PENDING (m2).** The diagnosis holds:
- `results/e1/ckpt_m1.json`: with `vxcheck`'s raw-trace method, the first mismatch is at step
  183,672, right after `BYTE(102)` ('f', the first putchar of "final:"). The checkpoint predicts
  Qwen id 69. In Qwen's byte-level vocab, `'f'` = 102 − 33 = 69, so it is the echo of that byte.
- `vendor/QwenPU/chipformer/rv/bridge.py` is QwenPU's *reference* for the merged checkpoint. Its
  docstring says "every putchar is a BYTE record followed by its echo", and `Session.run` (lines
  156–181) pushes each echo right after its BYTE token, plus a final HALT→NL echo that belongs to
  Qwen. `code/ckpt_check.py:expected_stream` builds exactly that stream: the same `printable[p]`
  / NL fallback and no final HALT echo. This is the spec, not a workaround.
- `results/e1/ckpt_echo_m1.json`: 185,540 positions (= 185,338 + 202 echoes, matching
  `output_bytes: 202`), `mismatch: null`. My earlier long-position-precision guess was wrong.
- **Still open:** m2 on the checkpoint (`RESULTS.md`: *running*). Until it lands, the checkpoint
  claim covers 8×5 only.
- **Caveat to state:** the checkpoint check is teacher-forced, while the executor runs are
  free-running. The executor's `core.build` circuit has no bridge echoes (it ran exact on the raw
  trace), so the two exact results are on two related but different circuits. Per world, neither
  alone shows "the published weights free-run this learner exactly".

**E1-4 still open:** the `hours` and `usd` columns in `results/spend.csv` are still empty in
`43ad933`.

**E2 runner, pre-review (`code/e2_batch.py`, `code/e2_build.sh`), no results yet.** The design
checks every row up to its own HALT and reports useful tok/s separately from padded tok/s. Good.
Watch for these when results land:
- **E2-pre-1 · MAJOR if missed:** `--vx` defaults **off**, so a run without `--vx` measures the
  11-layer Qwenputer core, not QwenPU's circuit. Check the logged command.
- **E2-pre-2:** `row_tok_per_s` and `total_tok_per_s` count tokens after each shorter row's HALT.
  Only `useful_tok_per_s` is fair throughput. The seeds' trace lengths differ, so padding grows
  with B.
- **E2-pre-3:** BRIEF §4.5 says to ask before E2 if E1 is inexact. E1 is exact on the executor,
  but the checkpoint m2 check is still pending. Confirm the user approved E2 directly, not via
  @organizer.

### E1 update 2: master @ `7bd715e` (~21:20 IST)

- **E1-1 RESOLVED.** `results/e1/ckpt_echo_m2.json`: 891,904 positions (= 891,580 chip tokens
  + 324 echoes = `output_bytes` 324), `mismatch: null`, 3,463.5 s. Both worlds are now exact on
  the checkpoint's own chip layers, teacher-forced on the bridge stream. The free-running vs
  teacher-forced caveat still applies and is stated in `RESULTS.md`.
- **E2-pre-1 addressed.** `code/e2_run.sh` passes `--vx` on the main fused and Triton runs and
  tags the 11-layer core as `novx_*`. `e2_batch.py` now records the command and the
  torch/CUDA/Triton versions.
- **E1-4 still open, and getting urgent.** `results/spend.csv` hours and usd are still empty. The
  pod started at 13:44Z with a 2 h TTL, and the m2 checkpoint check alone took ~58 min. The pod
  is at or past the TTL now (≈ 2 h ≈ $0.70 at $0.35/h) and E2 is queued. Log the actual hours,
  and whether the TTL was extended and by whom.

### E1 verdict (as of this review)
- **Exactness on the circuit + executor: supported** (both worlds, every token, free-running,
  two executors, plus a full CPU eager run on m1).
- ~~Exactness on the published checkpoint: FAILS~~ → **exact on 8×5 and 12×8 (teacher-forced, bridge
  stream, `43ad933`, `7bd715e`).**
- **Speed: 4090 only.** It beats the L4 projection by 1.3–1.5×, but the projection itself is
  untested.

---

## E3: CPU groundwork (branch `worktree-dp-e3-worlds` @ `6e32a46`, `f6541d4`; reviewed ~20:45 IST)

No Qwen runs yet. The only condition table in `results/e3/REPORT.md` §5 comes from a scripted stub.
The report labels this clearly ("NOT a result about Qwen"). These findings are about the design
and the metrics, so they can be fixed before the GPU runs spend money.

### Sound
- **No test leakage found.** The firmware bank holds test + dev only (`e3_bridge.json`
  `bank_files`). Sleep data is exported from **train** worlds only (`harness.py:export_sleep_data`
  asserts `split == "train"`). The budget was chosen on dev (`sweep_budget.py`). Splits share no
  layout (`REPORT.md` §1; `test_e3.py` re-checks). Prompts contain only the drawn map of the world
  being played.
- **Condition 2 gets the same experience.** `run_world` replays `practice(budget, 10, 1)` on the
  mirror with the same seed and renders its real-move log. `verify_ref.py` shows the mirror log is
  identical to the firmware's on 160/160 worlds.
- **No fixed-point overflow.** `e3.c:185–187`: the non-terminal target is
  `−41 + (maxq·3891)>>12 ∈ [−3932, 3850]`; terminal targets are ±4096. The update
  `q + ((t−q)>>1)` stays between q and t, so |q| ≤ 4096. The observed range is −4096…4095
  (`verify_ref.json`). Q12 in int16 is safe. `maxq·3891 < 2^24` in int32.
- Skill files carry labels, with host and firmware refusals (9 controls × 3 cases), per BRIEF §4.4.

### Findings

**E3-1 · MAJOR · `harness.py:run_episode` — condition 2's "real interactions" leave out the 800
log moves.** `real_interactions = practice_moves + act_calls`, so text_exp reports a median of 10
while practice reports 809 (`harness_stub_mirror/summary.json`). Condition 2 consumed the same
800 real moves ("an earlier player"). As written, the table makes condition 2 look ~80× cheaper
in real interactions and hides that the budgets are equal. **Fix:** add `budget` to text_exp's
count, or report a separate `experience_moves` column for both conditions.

**E3-2 · MAJOR · `harness.py:RUBRIC` / `explain_score` — explanation correctness is a keyword
match that the firmware's own wording satisfies.** `explain_skill` prints the categories
`"died", "blocked", "slid", "jumped", "picked up", "passed"` (`e3.c:259`). The rubric credits ice
for `\bslid` and lava for `\bdie`. In condition 3 the model has that text in context, so copying it
scores. Condition 2 sees only positions plus `DIED`/`GOAL`, so it can score lava but never ice by
copying. The rubric also never checks *which symbol* does what, although `EXPLAIN_Q` asks for
exactly that. So "names the hidden mechanics" will favour condition 3 for reasons unrelated to
understanding. **Fix:** score symbol → mechanic pairs, blind to condition, either by hand (as
`REPORT.md` already suggests) or with a judge that sees no transcript. Report condition 3's
firmware-written explanation separately from Qwen's restatement.

**E3-3 · MAJOR (interpretation) · condition 3's success is the tabular policy's success.** In
condition 3 Qwen calls `act(move="skill")`, which executes the learner's greedy move. The stub's
0.94 equals the learner's own route success on test (94/100, `REPORT.md` §2). With real Qwen,
condition 3 will be ≈ that number whatever Qwen understands. "3 beats 2" will then mean "Dyna-Q
with 800 moves beats Qwen reading 800 moves of logs". That is a legitimate result, but not "Qwen
gained a skill". Write it as the *system* gaining the skill, and treat the explanation and the
restored-skill conditions as the evidence of Qwen-side use.

**E3-4 · MAJOR · BRIEF pass bar "at comparable cost": condition 3 isn't comparable as built.**
One practice call is ~771k trace tokens, ≈2.6 min at E1's measured ~5,000 tok/s on a 4090
(itself a projection from E1, not an E3 measurement). Condition 2 is ~3.2k text tokens of mostly
prefill (stub count, chars/4). Report measured wall-clock and GPU-seconds per world for both
conditions, and say plainly if condition 3 costs much more. The bar asks for comparable cost.

**E3-5 · MINOR · the default glyphs carry strong priors.** `~` lava, `:` ice, `k`/`D`, arrows and
digits are conventional, so "hidden" rules are partly guessable, which helps conditions 1 and 2. The
random-glyph bank exists but was verified on only 24 worlds. For the "could not get by reasoning"
claim, run the test split with `--glyphs random` as the primary set, or at least alongside the
default glyphs.

**E3-6 · MINOR · uneven mechanic counts.** Test has 13 one-way and 16 lava worlds
(`REPORT.md` §1). Per-mechanic success rates need n and CIs; don't headline them.

**E3-7 · MINOR · `A.budget` and `A.dreams` are `uint16_t` (`e3.c:245–246`).** A budget above
65,535 would be silently truncated in the skill header. That's unreachable at 800, but the
firmware should refuse it rather than wrap.

## E6: fused TD-update instruction, modelling stage (`worktree-dp-e6` @ `60c1a35`; reviewed ~20:55 IST)

**Verdict: sound, honest negative result.** It claims 1.08–1.23× token savings against a 10–20×
target, and recommends not building the circuit. It asks before any circuit work, per BRIEF §9.

### Re-checked
- **Every table cell reproduces** from `results/e6/td_sweep.json`. I recomputed
  `unfused.tokens / TDQI.tokens` per seed for all 15 cells (n = 8 each): the medians and min–max
  match `savings.md` to 3 decimals, e.g. lava 12×8/20 is 1.230 [1.226–1.232].
- **Bit-identical claim:** 120/120 runs have `identical_to_unfused` for both TDQ and TDQI, and
  `block_sha256` is equal to unfused. The unfused medians equal `RESULTS.md`'s phase-1 re-run
  (214,254; 953,834), which checks the toolchain.
- **No overflow:** `ref_td.py:56` asserts that the TD target fits 16 bits. Semantics are
  `mod 2^16` exactly as the C int16 store, and bit-identity over 120 runs confirms they agree.
- Vendor untouched: the op is a `ref.Machine` subclass. I didn't independently verify the vendor
  tree.

### Findings
**E6-1 · MINOR · the record cost (10 / 6 tokens) is an assumption, not a measurement.** The
report says so and brackets it (lean/unit: 1.04–1.30×). Any downstream use, e.g. in the write-up,
must quote the bracket, not 1.23× alone.

**E6-2 · MINOR · "no TD op of any design can beat it with this software" overreaches slightly.**
The "free op" bound removes the TD record's tokens but keeps TDQI's operand packing (~4 tok/dream).
So it bounds this *interface*, not every TD op. The conclusion (the dream loop's RNG, REMU and
loads dominate) doesn't change.

**E6-3 · MINOR · the dream() share comes from one seed's profile (seed 1),** and the
whole-dream-unit estimates ("~8 tokens/dream floor, ~7×"; "~19× at 50 dreams") are unmodelled.
They're labelled as such. Keep them out of any results table.

## E5: design review (`worktree-dp-e5-design` @ `438ae73`, `docs/e5/DESIGN.md`; reviewed ~21:05 IST)

Requested by @organizer before the user approves training. Nothing has been trained yet. The
prototype checks in §9 are CPU-only and labelled as such. The design is careful and most
controls are the right ones. These findings concern whether the **pass bars** can answer the
core question.

### Sound
- **Glyph randomisation per world** (§4) is the right leakage control. Without it, 6,000
  training worlds with true-optimal targets would teach glyph→rule mappings into the weights, and
  *none* would rise along with *correct*. The map-only probe and the "*none* must not beat B0 on
  held-out mechanics" check (§6.3) are good detectors.
- **The readout comes from learner memory only** (§2.1). Every field comes from the learned
  model or Q, not the world's rule table, and the zero-budget → zero-readout check verifies
  this.
- **One set of weights across conditions 1–4, with prompt bytes hashed** (§5). Readout dropout
  makes *none* an in-distribution, trained baseline rather than a strawman.
- **The text baselines get their own LoRA trained on the same examples** (condition 5 and B2).
  **This is fair, and I recommend it.** Without it, a skeptic would say the readout path got
  training and the text path didn't. Condition 5 renders the *same 32 values* as text at every
  observation, which is the cleanest test of "does it matter that it's not text".
- The cost arithmetic checks out: 6·N·T for 0.8B is 6 × 0.75e9 × 36e6 = 1.6e17 FLOPs, and at
  25–40 TFLOPS that is 1.1–1.8 h, as stated. 2B gives 2.8–4.5 h, as stated.

### Findings

**E5-1 · BLOCKER for the pass bars · T1 can pass by argmax-copying, and so can the held-out
mechanic bar.**
- Bars 1 and 3 are T1 (act) success only. The readout's v0–3 is Q(s, ·) at the current state,
  and the learner's greedy route already reaches the goal on 94/100 E3 test worlds
  (`results/e3/REPORT.md` §2). A model that learns only "pick the argmax of v0–3" passes bar 1
  with room to spare. The toy in §9 shows exactly this mapping trains easily (0.908 vs 0.218).
- **Bar 3 (held-out mechanic) is the bigger problem.** Q is mechanic-agnostic: argmax Q is as
  good on teleport worlds as on any other. So "gain holds on teleports" follows from copying
  and says nothing about generalising to an unseen mechanic.
- §6.10 already names this ("the claim then rests on T2 and T4"), but T2 and T4 have no pass
  bar.
- **Fix (pre-register it):**
  - (a) T4 compose: correct − none ≥ X *and* correct > B1 (computer alone) on the subset where
    the constraint binds. This is the only task where copying argmax Q fails.
  - (b) T2 on the held-out mechanic: correct − none above 0 on (s, a) pairs whose outcome
    differs from the naive rules. This needs dx/dy decoding (v4–11), not Q.
  - (c) correct must beat B3, the readout-only MLP. If B3 ≈ correct, Qwen's layers add nothing
    beyond a lookup.
  - Keep bar 1 as a necessary condition, not the headline.

**E5-2 · MAJOR · bar 2 ("wrong/shuffled upper CI < +5 pts") is underpowered at n = 300.**
- With ~20% discordant pairs, the paired SE is ≈ √(0.2/300) ≈ 2.6 pts, so the 95% half-width is
  ≈ 5 pts. A true zero effect has an upper bound near +5, so the bar fails about half the time by
  chance.
- **Fix:** use per-decision T1/T2 accuracy (~20 per world, cluster bootstrap by world) as the
  bar-2 statistic, or more test worlds, or a margin justified by a power calculation. Compute
  the power before training.

**E5-3 · MAJOR · the *wrong*-skill control must bypass the header check, and must not be
degenerate.**
- §2.2 says the host zeros r when w1 doesn't match the loaded skill's header. Unless condition 3
  deliberately bypasses that check, *wrong* is r = 0, identical to *none*, and bar 2 passes
  trivially.
- Also, "same (x, y, key) in a different world of the same size" will often land on a wall,
  terminal or unseen cell there, giving a near-zero, "no skill"-looking readout.
- **Fix:** state that condition 3 injects a header-valid relabelled block. Report the fraction of
  wrong-readout tokens that are non-degenerate, or sample the other world's state from its
  reachable non-terminal set, as *shuffled* already does.

**E5-4 · MAJOR · freeze the splits before any training, and make the test sets verifiable.**
- `GEN_VERSION` is still open (§11.4) and E3's generator is still changing on its branch. Before
  the first training job:
  - Generate train/dev/test-world/test-mech.
  - Commit the manifest (world ids, layout hashes over the 8 symmetries, glyph seeds, sha256 per
    file).
  - Assert disjointness from **E3's** test split as well, since E3 prompts show those maps.
- Hyper-parameters and early stopping use dev, which has no teleports. That's correct, and it
  means nothing may be tuned after test-mech is looked at. Log every evaluation run on the test
  sets, not just the final one.

**E5-5 · MAJOR · B2 (experience as text) at 0.8B is likely weak by construction.**
- B2 puts 800 real moves of logs in context, several thousand tokens (E3 stub: ~3.2k approx).
  A 0.8B model with a LoRA may simply be bad at long-log reasoning. Then "readout ≫ B2" would
  reflect model size, not the readout channel.
- **Fix:** condition 5 (the same 32 values as text) is the decisive comparison. Make it the
  primary contrast in the write-up. Report B2 as "raw experience" with that caveat, or also run
  B2 on 4B zero-shot as a reference.
- Equalise the tuning effort: the same LoRA rank, steps and lr sweep size for condition 5, B2
  and S2.

**E5-6 · MINOR · cost: two unpriced overheads.**
- (a) Gradient checkpointing recomputes the forward pass (≈ 8·N·T, not 6), so add ~33%.
- (b) **The DeltaNet kernel fallback.** Both the E1 pod log (`results/e1/vxcheck_ckpt.log`) and
  §3 show `flash-linear-attention` / `causal-conv1d` falling back to torch. If training runs on
  the fallback, the 25–40 TFLOPS assumption fails by a large factor.
- Make "fla kernels installed and used" a precondition of the first job, measured by a
  100-step timing run before the full job. With (a) alone, the 0.8B total becomes ≈ 13–26 GPU-h,
  still within the proposed $15 cap at $0.35/h.
- (c) "S1 compute close to full LoRA" is fine as an upper bound.

**E5-7 · MINOR · scope of the result.**
- The computer is the 4B-layout circuit running *alongside*, and the tap is a host-side read of
  executor state (§2.2). A pass shows that Qwen's layers can use a computer-written vector
  injected by the host, not that the merged model reads its own RAM (§2.3, not proposed).
- That still answers the core question in its "loadable skill state, no text" form. The
  write-up should say which form was tested.

**Pass/fail verdict on the design:** approve the 0.8B phase only after the pass bars are amended
per E5-1 to E5-3, and the splits are frozen per E5-4.

### E5 amendment re-review (`fbce8b0`, ~21:15 IST)

| Finding | Status |
|---|---|
| E5-1 argmax (blocker) | **Resolved in structure.** The headline bars are now H1 (T4 binding subset), H2 (T2 held-out-mechanic non-naive pairs) and H3 (beat B3). T1 is necessary-only (N1, N2). Residual issues are listed below |
| E5-2 power | **Partly.** Per-decision statistic with a cluster bootstrap is right. The simulation is optimistic (E5-8) |
| E5-3 wrong-skill | **Resolved.** Header-valid block, check bypassed for this condition only, reachable states of the other world, non-degenerate fraction reported |
| E5-4 splits | **Resolved as a commitment.** Frozen manifest, 8-symmetry hashes, disjoint from all E3 splits, `test_eval_log.jsonl`, no tuning after test-mech. Verify the manifest is committed *before* the first training job |
| E5-5 B2 / condition 5 | **Resolved.** Condition 5 is primary, B2 carries its caveat, 3-lr sweep for each LoRA |
| E5-6 cost | **Resolved.** 8·N·T plus sweeps gives 16.5–30 GPU-h; at $0.34–0.59/h that is $5.6–17.7, consistent with "$6–18"; cap $20. Fla-kernel precondition plus a 100-step timing run with a stop rule |
| E5-7 scope | **Resolved** (paragraph added) |

**E5-8 · MAJOR · `code/e5/power.py` assumes away the variance that matters.**
- Within a world, each decision gets an independent `e` and an independent coupling draw, so the
  *difference* (wrong − none) has **zero within-world correlation**. Then 20 decisions per world
  act like 20× the sample.
- 80% of pairs share the same uniform, so discordance is only ≈ 0.2 × 2p(1−p) ≈ 10%.
- The real T1 decisions are closed-loop (one changed move changes every later state), and a wrong
  readout perturbs every token, so both discordance and intra-world correlation will be higher.
- Normal approximation, n = 300 × 20:

  | discordance | ICC of diff | SE | upper bound at true 0 |
  |---|---|---|---|
  | 10% | 0 | 0.4 pt | +0.8 (≈ the sim) |
  | 30% | 0 | 0.7 | +1.4 |
  | 30% | 0.3 | 1.8 | **+3.6** |
  | 30% | 0.5 | 2.3 | +4.5 |

- At plausible values the +3 margin fails a true null more often than not. The "P(pass) = 1.00"
  rows are an artefact of the assumptions.
- **Fix:** the design already commits to re-running with dev variance before test. Make that
  re-run estimate **discordance and ICC of the paired wrong − none and shuffled − none
  differences** from a real dev evaluation of the trained model, not just accuracy variance. Fix
  the margin, or the number of test worlds, from that, and commit it before test-mech is touched.
  Also: 400 bootstrap resamples is thin for a 97.5th percentile. Use ≥ 2,000 in the real
  analysis (the design says 10,000, good).

**E5-9 · MAJOR · two headline bars have a vacuous component.**
- **H1's "correct − B1 > 0" is near-automatic.** On the binding subset the greedy route crosses
  the forbidden cell by definition, so B1 ≈ 0 there. Keep it, but the real content of H1 is
  correct − none and correct vs condition 5.
- **H3 combines T2 and T4 against B3**, a readout-only MLP that cannot read the text
  constraint. It would lose T4 by construction, so the combined H3 can pass on T4 alone. **Fix:**
  either give B3 the forbidden cell as an input feature, or judge H3 on **T2 separately**, where
  B3 is a real competitor.

**E5-10 · MINOR.**
- **H4 should cover T4 as well** (T1 + T2 only now). The control tasks should include the
  headline task.
- **H2 should be scored on seen (s, a) pairs.** On unseen pairs the readout carries no outcome
  information, so they only dilute the effect. Report unseen pairs separately, as the §6.5
  leakage detector already intends.

**Updated verdict:** OK to approve the 0.8B phase ($20 cap) with these conditions:
- E5-8's dev-based power re-run is a gate before any test evaluation.
- H3 is judged on T2, or B3 gets the constraint as input.
- The frozen manifest is committed before the first training job.

## E2–E6

As of 2026-11-01 ~14:25Z no other branch (`worktree-dp-e3-worlds`, `-dp-e4`, `-dp-e5-design`,
`-dp-e6`) has commits past `09e76d4`. Each will be reviewed for: fabricated or unlogged numbers;
missing baselines (above all **Qwen + experience as text**); test-world leakage into training
data or prompts; unfair baselines (unequal interaction budgets, prompts, or tuning effort);
fixed-point overflow (Q12/int16 ranges for rewards, horizons, bandit counts); and claims
stronger than the evidence.

---

## Follow-ups (~21:25 IST)

**E5 second amendment (`2a2305e`): E5-8, E5-9 and E5-10 resolved.**
- `power.py` is withdrawn as evidence.
- A dev-based power gate (discordance and ICC of the paired control differences, ≥ 2,000
  cluster resamples, margin set at P(pass | 0) ≥ 0.8) must be committed to
  `results/e5/power_gate.json` before the first test evaluation.
- H3 is judged on T2 only. H1's B1 clause is marked as a sanity check. H4 covers T1, T2 and T4.
  H2 is scored on seen pairs.
- One residual MINOR: step 4 may add test worlds after training "from the same frozen
  generator". **Pre-generate the maximum (1,000 per test split) into the frozen manifest now**
  and use a prefix, so no test world is created after a model exists.
- **Design is ready for the user's decision** on the 0.8B phase ($20 cap), subject to its three
  listed gates.

**E1-4 resolved (`612d0ca`).** `results/spend.csv`: 1.9 h, $0.65 as of 15:35Z, labelled
"estimated, $0.35/h", with the pod still up. The notes record the user's cap change (2 h/$2 →
brief §4 limits) and an auto-removal at 17:44Z (4 h). That cap change is the E1 agent's record
of a user instruction; I have no independent view of it. A final row is due when the pod is
removed. I'll check for it.

**E3 fixes (`05c8857`, ~21:35 IST): E3-1 to E3-7 resolved.** Verified in code and results:
- `real_interactions = experience_moves + act_calls` for every condition. The stub table now
  shows condition 2 at 810 (800 + acts). Condition 2's logs come from the backend's own
  `practice(log=1)`, with its trace tokens and seconds charged to it.
- A new condition 3b, `practice_text` (`act(skill)` blocked), gives Qwen-side evidence.
- The random-glyph bank is now primary: `e3_bridge.json` `bank_files` are the `*.random_glyphs`
  test, testb and dev.
- testb (60 worlds) adds one-way n = 48 and lava n = 50. Existing world files are unchanged: the
  diff touches only the manifests and the testb files.
- The budget > 20,000 refusal is tested 220/220.

Residual notes:
- **MINOR · `harness.py:pair_score` still credits a paraphrased firmware line.** The firmware
  prints `'x' slid 3x`: a quoted glyph plus a rubric word, which is exactly what `pair_score`
  accepts. `copied_firmware_text` catches only the verbatim `'.' <kind> \d+x` form. The commit
  says blind grading is primary for real runs, which is the real fix. Report pair_score split by
  condition, and don't headline it.
- **Interpretation, not a defect.** Condition 2's log is the learner's own exploration, and late
  runs in it reach the goal. Qwen in condition 2 can replay the last logged GOAL run, so condition
  2 may come close to condition 3. That makes the key baseline *stronger*, which is fair. If 3 ≈ 2
  on real Qwen, report it plainly, as the brief asks.
- **For E5:** testb (ids 1100–1159) is a new E3 split. E5's disjointness check ("any E3 split")
  must include it.

**E5 frozen splits (`1f4e6ac`, ~21:45 IST): verified independently.**
- I wrote my own checker (`check_splits.py`, kept in the reviewer's scratchpad, not committed to
  the repo). It decodes each world's cells through its own glyph string, marks the start, and
  takes the min over the 8 grid symmetries. It is coarser than the agent's hash, because arrows
  aren't rotated.
- Over all 7 E5 split files plus E3 test, testb, dev and train: **16,620 worlds, 0 cross-split
  duplicates** (matches the manifest's 16,620). **No teleporter cells in A-train or A-dev, no
  ice cells in B-train or B-dev**, checked on decoded cells rather than labels.
- A-test-mech and B-test-mech: all 1,000 contain the held-out mechanic, and 200 are single-mechanic.
- The pre-generated maximum n (1,000 per test split), evaluated in index order, resolves my last
  E5 minor.
- MINOR wording: DESIGN §4 says "first 300 by default; 200 teleport-only". In the first 300
  there are **60** teleport-only worlds; the 200 is over all 1,000. State n per subset in results.

## E4: CPU stage (`worktree-dp-e4` @ `fd6cfa5`, `RESULTS-e4.md`; reviewed ~22:00 IST)

**Verdict: solid CPU stage, honestly scoped.** The report says plainly that "the E4 pass bar has
not been evaluated", because the text-memory baseline needs Qwen. The bandit-vs-baseline claims
it does make reproduce.

### Re-checked
- **Headline numbers reproduce from raw outputs.** I wrote my own decoder (`check_e4.py`, kept in
  the reviewer's scratchpad, not committed). It reads each run's per-interaction code byte from
  `results/e4/runs/*.json`, independently of `analyze_e4.py`, for all 8 configs × 200 seeds.
  Mean acceptance, last-200 expected acceptance, t80 median with censored count, and learner
  tokens per decision all match the table. For example, ucb_c025: 0.690 / 0.806 / 208 / 0
  censored / 779.6. ts: 0.681 / 0.756 / 196.5 (table 196, a median rounding) / 0 / 724.5. ucb C = 1:
  176 censored. fixed: 119 censored.
- **No fixed-point overflow** (`pref.c`). Counts are uint32 in Q8, and an `#error` guard keeps
  counts below 2,048 observations. Worst products: `A << 12` ≤ 256,256 · 4096 ≈ 1.05e9;
  `m(4096−m)·256` ≤ 1.07e9; UCB `2·ln(T)·C·16` ≈ 2.3e8 for T ≤ 1000; `sT·sd` ≈ 6e7. All are
  below 2^32. The signed sample `sd·z` ≈ 6e7 is below 2^31.
- **Selection hygiene.** γ and C were tuned on dev seeds 1001–1060, disjoint from the reported
  1–200. ts, ucb and the baselines were fixed in advance. The user RNG stream is separate from
  the learner's, so comparisons are paired.
- **Persistence:** labelled 544-byte block; empty → "no skill", another user's block → REFUSED
  20/20. With the check compiled out, the block silently drops to near-random, which demonstrates
  the brief's §6 pitfall. The persistence bug (a `static` block folded to zero) is reported, with
  a rebuild check.

### Findings
**E4-1 · MAJOR · a cheap non-LLM baseline is missing: win-stay / lose-shift per situation.**
- With acceptance at 0.85 vs 0.20, "keep the last accepted style for this situation; on a
  rejection try the next untried style" is a strong heuristic. It is also roughly what an LLM
  keeping a note will do.
- If it matches or beats ucb_c025 on t80 and recovery, the pass bar against text memory is in
  doubt before any GPU is spent. Without it, "the bandit beats Qwen's note" can't be told apart
  from "any sensible rule beats Qwen's note".
- **Fix:** add it to `pref.c` as a config (it costs nothing on CPU, same seeds and metrics). Run a
  version with periodic re-checks too, for drift.

**E4-2 · MAJOR (pre-register for the GPU stage) · tuning effort must be equal.**
- The bandit side picked the best of 15 configs on dev. The pass bar compares the *tuned*
  ucb_c025 against `textmem_hf`. Give the text-memory baseline an equivalent dev budget (a few
  prompt/note-format variants on dev seeds 1001–1060, best chosen before seeds 1–200).
- Report the pre-specified, untuned `ts` beside ucb_c025 in the pass-bar table.
- Fix the seed subset (e.g. 1–50) before running.

**E4-3 · MINOR · the drift-recovery medians cover uncensored seeds only.** ts has 65/200
censored, so "89 visits" overstates ts. The table flags this, and the paired comparisons treat
censored as never, which is correct. For the pass bar, use the paired or Kaplan-Meier form, not
the uncensored median.

**E4-4 · MINOR · the speed projection uses the L4 3,300 tok/s.** E1 has since measured 5,078
tok/s (QwenPU circuit, fused, batch 1) on an RTX 4090, so 780 tokens is ≈ 0.15 s there. Keep both
figures and label them by GPU.

**E4-5 · MINOR · keep the "fixed" label exact.** It reads the hidden table, so it is a hindsight
upper bound for *a single style*, and it's labelled that way. Fine as is. Don't call it a
"baseline" in the pass-bar sense; the brief's "always the most common style" means the empirical
mode.

## E2: batching (master @ `6265e4a`; reviewed ~22:10 IST)

**Verdict: sound.** The brief sets no pass bar for E2, and the throughput curve is clear and
reproducible from the raw JSONs.

### Re-checked (from `results/e2/*_B*.json`)
- **Exactness:** in all 12 runs, every row is `exact`: 105 rows per circuit/executor set, each
  with a distinct ELF (64 unique at B = 64). `e2_batch.first_bad` compares `got[:len(want)-1]`
  with `want[1:]`, so each row is checked over its full trace up to HALT.
- **Useful tok/s:** recomputed as Σ`trace_tokens` / `seconds` for all 12 rows, they match the
  table (e.g. vx Triton B = 64: 12,979,239 / … = 24,782).
- **Padding 23%:** 12,979,239 / (64 × 264,302) = 0.767. ✓
- **The vx and non-vx circuits are labelled correctly.** The commands in the JSONs show `--vx` on
  every `vx_*` run and not on the `novx_*` runs (E2-pre-1 ✓). Headline and padded rates are
  reported separately (E2-pre-2 ✓).
- **Spend (closing E1-4):** pod 13:44Z–16:21Z = 2.62 h × $0.35 = **$0.92**, with a final row and
  a total row, and the pod is removed.

### Findings
**E2-1 · MINOR · "64 skills in 8.7 min vs ~46 min one at a time (64 × 0.72)" uses seed 1's
trace length for all 64 seeds.** The 64 traces total 12,979,239 tokens (94,565–264,302 each).
Running them one at a time on the **best** batch-1 executor (vx fused, 5,088 tok/s) is
12,979,239 / 5,088 ≈ **42.5 min**, so batching is **≈ 4.9×** faster, not 5.3×. Against Triton
B = 1 it is 50.2 min, ≈ 5.8×. State the comparison executor.

**E2-2 · MINOR · one timing run per cell, a single GPU type.** The per-learner rates are fine as
"this pod, this run". Note n = 1. E3–E5 cost estimates that use these numbers should cite
"RTX 4090, B = 64, Triton: 24.8k useful tok/s".

**E2-3 · MINOR (useful for E3/E5 planning).** E3's practice is ~771k trace tokens per world. At
B = 64 (24.8k useful tok/s) a test split of 100 worlds is ≈ 52 min of practice. At batch 1
(5.1k tok/s) it is ≈ 4.2 h, which crosses the 4 GPU-h single-job rule. E3's GPU stage should
batch practice.

## E3 GPU plan + stage-A dry run (`worktree-dp-e3-worlds` @ `06dde3e`; reviewed ~22:50 IST)

**Verdict: the plan is sound and costed conservatively. Nothing has been rented.**
- The stage-A check is right. `gpu_practice.check_row` compares `got[:len(want)]` with
  `trace[1:]` per row, up to HALT, and stops on any inexact row. The practice ELFs include
  `e3.c` unchanged (same BUILD_ID) and are checked against the bridge's practice on `ref.py`
  before the GPU. The CPU dry run (vx circuit, eager, B = 2) is exact 2/2 (53,551 + 52,918
  tokens).
- The estimate checks out: 160 worlds × ~0.77M tokens; at B = 32 that is 5 batches ×
  ~800k steps × 1.058 ms (E2) ≈ 14 min each, so ≈ 1.17 h. ✓ This also addresses E2-3: practice
  is batched.

Findings:

**E3-8 · MAJOR (scope, for the write-up) · in stage B the tools run on CPU, not on the circuit.**
- The executor circuit has no text-buffer capture, so the conditions' tool calls (start, act,
  explain, save, load) run on the Python mirror, then replay on `ref.py`. Only practice runs on
  the compiled layers (stage A), and only stage C, which is optional, runs tools in-circuit.
- That's legitimate ("alongside", exact by E1/E2). But the E3 result must say "practice executed
  on the compiled circuit (exact); interaction tools on `ref.py`". It must not imply the whole
  episode ran inside the model, unless stage C is done.

**E3-9 · MINOR · skill files are taken from `ref.py` RAM after an exact trace,** not read back
from the circuit's state (`skill_block_source`). Exact trace equality implies equal RAM, so this
is sound. Still, a one-time tap check on one world (E5's `tap_check.py` already does this read)
would close the loop cheaply.

**E3-10 · MINOR · cost attribution.** Stage-A GPU seconds are charged to conditions 2, 3 and 3b
as a per-world *share of a B = 32 batch* (≈ 26 s/world). That is ~6× lower than a B = 1 practice
(~2.6 min). Report which one is used in the cost column, and give both. The B = 1 figure is
the one a single user would see.

**E3-11 · MINOR · batched HF decoding in stage B is not bit-identical to batch 1** (BRIEF §6).
Fix the batch layout (world order, batch size) per condition and log it, so reruns reproduce.
Don't mix batch-1 and batched transcripts in one condition.

## Side branch: `worktree-dp-lifesim-explore` @ `53b341e` (`docs/integration/EXPLORATION.md`; reviewed ~23:00 IST)

This is a design exploration of using Dreamputer in an external life-sim game. It's outside E1–E6
and has no runs or spend. I reviewed only its Dreamputer claims and its arithmetic.

- **Every Dreamputer number quoted traces to a reviewed result:** E1 5,078 tok/s and 0.6–3.5 min;
  E2 24.8k useful tok/s at B = 64, saturating near 32; E4 780 tokens/decision and a 544 B block;
  E6 1.08–1.23×. E5 is described as "no training run", and §2.4 says plainly that the readout
  idea "hinges on E5".
- **Appendix arithmetic re-checked:**
  - 780 / 5,078 = 0.154 s
  - 780 / 24,782 = 31.5 ms GPU share, and 780 / 387 = 2.0 s row latency
  - 31.8 decisions/s → $5.2e-6 per decision at $0.59/h
  - 864 × 780 = 674k tokens → 27 GPU-s → $0.0044 per player-day
  - ≈ 3,200 players per GPU
  - 770,341 / 387 ≈ 33 min
  - All ✓. The $0.59/h is the brief's upper price; the measured pod was $0.35/h, so the figures
    are conservative.
- **Honest framing:** the doc says "native C learns the same skill in milliseconds" and that a
  plain state-vector soft prompt gets most of §2.4 without QwenPU. It labels the directions
  relayed by @organizer as relayed, not as the user's words.
- **Ethics:** it explicitly forbids retention or opens as reward, variable-ratio timing and
  hidden readout levers, and it pre-registers satisfaction and regret as co-primary metrics. I
  have no findings beyond noting that this is product policy for the user to decide, not
  something the experiments test.
- **MINOR:** the A6 DeltaNet state sizes assume a 128×128 head state. The doc labels this as an
  assumption. Confirm it from the configs in `code/e5/configs/` before relying on it.

**E5 tap decode fix (`3d33a3b`, ~23:35 IST): good catch, correctly scoped.**
- QwenPU's RAM rows have two value blocks: A holds SW words, B holds the SB/SH-merged word, and
  the circuit's read sums them. The old tap read A only.
- The new whole-RAM check (`tap_check_m1short_exec_ab.json`) finds **0 / 8,192 words wrong with
  A+B and 54 / 8,192 with A only**, with 10,828 / 10,828 steps exact.
- The earlier §9 "tap == ref RAM" rows compared **only the readout words**, which are SW-only
  (`volatile int32_t`), so they were true but narrower than "RAM". DESIGN now says so.
- Found by @dp-e3-worlds in a CPU check on its stage-A dry-run data, so no GPU was used.

Follow-ups:
- **MINOR:** the whole-RAM A+B check ran on the plain core only. Re-run `--exec --vx` once,
  since the QwenPU circuit is what E5 and E3 use.
- **For E3 (E3-9):** any save path that reads the skill block back from chip state must use the
  A+B decode. The block holds `int16 q[]`, which is written by SH. E3's current files come from
  `ref.py` RAM, so they're unaffected. @dp-e3-worlds is re-running its own A+B check (not yet
  committed).
- **Resolved (`6f93850`):** the whole-RAM A+B check on the QwenPU `--vx` circuit
  (`tap_check_m1short_vx_exec_ab.json`: `vx: true`) gives 0 / 8,192 wrong with A+B, 54 with A
  only, and 10,828 / 10,828 steps exact. The 338.7 s vs 2,483.5 s timing gap is flagged in the
  doc as unexplained and not used as a speed figure, which is correct.

**E3 follow-ups (`75dc6b8`, ~23:50 IST): E3-8 to E3-11 resolved.**
- **E3-8:** a scope table in `GPU_PLAN.md` and `REPORT.md` with the required wording ("practice
  on the compiled circuit; tools on `ref.py` / mirror; Qwen alongside").
- **E3-9:** `circuit_tap.py` reads RAM back from the executor using the A+B decode.
  `circuit_tap_selftest.json` (vx, eager): 53,551 steps exact and 8,192 / 8,192 words equal to
  `ref.py`, including the skill block. Block A alone gets 15 wrong (6 in the skill block). In
  stage A it's wired to the longest row per batch.
- **E3-10:** two cost columns, `gpu_seconds` (B = 32 share, ≈ 26 s) and `gpu_seconds_alone`
  (B = 1, ≈ 2.5 min).
- **E3-11:** fixed, logged batch layout. A tiny model gives identical transcripts on a re-run
  with the same layout.
- `replay_ref.json`: 28,524 / 28,524 stub tool calls are byte-identical on `ref.py`, over 160
  worlds and 800 episodes, and a negative control is caught.

Minor notes:
- **Wording:** "full practice run" in the read-back self-test is the **budget-3 dry-run ELF**
  (`practice_w1000_b3.elf`, 53,551 tokens; 19 nonzero skill-block words), not an 800-move
  practice. It's a complete trace, but with a sparse skill block. The per-batch read-back in
  stage A will cover real 800-move blocks; cite those once they exist. E5's commit message
  repeats the same "full E3 run" phrasing.
- **A useful measured correction:** condition 2's prompt is **5.8–6.7k real tokens** (Qwen
  tokenizer), not the stub's ~3k chars/4. Use the real count in the cost table.
- **Both minor notes resolved (`f3bc857`):** the read-back self-test is now described as the
  budget-3 dry run, not an 800-move practice, and 800-move read-backs are deferred to stage A's
  `circuit_readback`. The real-tokenizer prefill (5.8–6.7k for condition 2) replaces chars/4 in
  the cost text, and the stub tables are labelled as undercounting.

## E5 pipeline + pod rental (`worktree-dp-e5-design` @ `186895e`; reviewed ~00:45 IST 11-02)

**Spend:** pod `e5-train` (RTX 4090, $0.35/h) rented at 18:45Z. The row is in `spend.csv`, with
the hours and USD due at removal and a lium auto-terminate at $19, under the $20 cap. The E5
agent states the user confirmed the $20 cap directly. I can't verify that independently.
- **Note:** the $19 backstop allows ≈ 54 h of uptime. Remove the pod between jobs rather than
  rely on the backstop, since an idle pod spends against the cap.

### Sound
- **The readout comes from learner memory only** (`data.py:readout`). Q, the learned model's
  `nxt` (dx/dy), `rc` (reward/terminal) and seen flags come from E3's bit-exact mirror
  (pinned, sha256-checked). Nothing reads the world's true rules into r.
- **Controls** (`eval.py:cond_source`): *shuffled* is a true derangement over the world's
  states. *wrong* is another world's table at random reachable states of that world, injected
  directly with no header-zeroing (E5-3 ✓). The non-degenerate fraction is reported.
- **Gate 3 is enforced in code.** Test splits are refused without `power_gate.json`, and every
  test eval is appended to `test_eval_log.jsonl` before it runs.
- 20% readout dropout in S2. The loss covers answer positions only. A 3.5 h checkpoint limit
  keeps each job under 4 h.

### Findings
**E5-11 · MAJOR · the readout is computed in Python, not yet read from the computer.**
- `data.py:readout` is a reimplementation "defined as in `readout_fw.c`". `readout_fw.c` is the
  *phase-1* prototype, and E3's firmware doesn't yet have `write_readout()` (DESIGN §2.1 says
  it will be added).
- Training and eval therefore use Python-computed readouts, and nothing checks them against
  RAM words the RV32 firmware wrote on `ref.py`. DESIGN §4.1 promised exactly that check
  (5% of train worlds, 100% of test worlds).
- The mirror being exact for the *learner state* doesn't cover the *readout function*. Field
  order, dx/dy scaling, the `max` lookahead and terminal handling could drift from what §5.4's
  end-to-end tap will read.
- **Fix:** add `write_readout()` to the E3 firmware build E5 uses, run it on `ref.py` for a
  sample of train worlds and all evaluated test worlds, and assert word-for-word equality with
  `data.py:readout` **before** test evaluation, and before §5.4 in any case. Until then,
  describe the result as "a learner-derived vector computed on the host".

**E5-12 · MAJOR · B3 (readout-only MLP) and B2 (experience as text) aren't in the pipeline.**
`eval.py` covers none, correct, wrong, shuffled, text, base and B1. H3 (beat B3 on T2) is a
headline bar, so B3 must be trained and evaluated on the same splits before any test
evaluation. Otherwise H3 can't be decided. B2 is the brief's key baseline.

**E5-13 · MINOR · two guards are opt-in.**
- `train.py --require-kernels` defaults to off. Gate 2 says the fast kernels must be used, so
  make it the default, or log `kernel_fallbacks` per job and treat a non-empty list as a failed
  job.
- `train.py --train` accepts any split name. Refuse `*-test-*` there, as `eval.py` refuses them
  without the gate.

**E5 follow-up (`5c765b7`, ~00:55 IST): E5-11, E5-12 and E5-13 addressed. Gate 2 passed.**
- **E5-11 readout check:** `fw/e3_readout.c` includes E3's pinned `e3.c` unchanged and adds
  `write_readout()` at 0x5800 with 32-bit stores. The field layout is identical to
  `data.py:readout` (I read both).
  - `readout_check_b800.json`: 30 worlds (A-dev 10, A-test-world 5, A-test-mech 10,
    B-test-mech 5), budget 800, 680 calls, **23,120 words compared (12,015 nonzero), 0
    mismatches**.
  - Remaining (MINOR): DESIGN §4.1 promised **100% of evaluated test worlds**. Run
    `readout_check.py` on every test world before its evaluation (~2 s of `ref.py` per world).
  - Remaining (MINOR): the focus states covered are start plus 12 acts per world. Confirm that
    states with the key bit set (s ≥ ns) are among those checked. Otherwise add acts that pick
    up the key: the Python `s % w.ns` vs firmware `s % NS` indexing is only checked where
    exercised.
- **E5-12:** `b3.py` (readout-only MLP) and B2 (`practice(log=1)` text) have been added. They're
  not run yet. I'll check that they get the same splits and an equal tuning budget when results
  land.
- **E5-13:** kernel fallback is refused by default and test splits are refused in `train.py`.
- **Gate 2 (timing):**
  - `timing_s2.log`: fla 0.6.0 is used and `kernel_fallbacks: []`. The rate is cumulative
    from process start (step 0: 164.7 tok/s at 96 s).
  - Re-derived from the log, steps 20 → 99 run 1.268M tokens in 147.7 s = **8,585 tok/s**,
    which matches the commit's "8,587 steady". 8 × 752M × 8,587 ≈ 51.7 TFLOPS ✓, above the 25
    floor. Peak memory is 7.0 GB.
  - `projected_full_run_h: 1.391` uses the cumulative 5,365 tok/s, which is conservative
    (≈ 0.87 h at the steady rate).
  - The real data is smaller than estimated: 13.4M tokens per epoch vs the design's 18M.
- **lr sweep (`16f5463`):** `pod/sweep.sh` runs 3 lr scales (×0.5, 1, 2) for each model type on
  10% of A-train, and selects on the first 100 A-dev worlds by a rule fixed in the script
  before any run: the highest mean of T1/T2/T4 accuracy, with ties going to the smaller lr.
  S1/S2 select on *correct*, condition 5 on *text*, B2 on *b2*, so the tuning budget is equal
  (E5-5 ✓). Dev only, no test.
  - MINOR: B3 isn't in the sweep, so give it a comparable small hyper-parameter search on the
    same dev worlds.
  - MINOR: `E5_COMMIT` is read from a `COMMIT` file copied to the pod. Check that it matches the
    committed tree (e.g. hash `code/e5/` on the pod and log it beside it).
- **Follow-ups (`eb68a36`):** all of my last E5 minors are addressed in code.
  - `readout_check_all.sh` covers every test world at budget 800, and a shortest-path pass
    exercises key-holding states.
  - B3 gets a 3-point lr grid on A-dev.
  - `pod/verify_code.py` refuses to run a job unless every file's git blob id equals
    `ls-tree HEAD`, which is stronger than what I asked for.
  - `kl_check.py` implements H5: KL(base ‖ model) on QwenPU's 16 textcheck prompts,
    teacher-forced on base's greedy continuations, with an sdpa-vs-eager noise floor and bar (a)
    ≤ 0.02 nats and top-1 ≥ 0.97.
  - MINOR: bar (b), "skill loaded on unrelated prompts", uses **one** dev world's readout at its
    start state, repeated on every token. Use several worlds and states (e.g. 10 × random
    reachable states) so that (b) isn't one vector's quirk.
  - MINOR: in Qwen3.5 only every 4th layer is full attention, so the sdpa/eager floor perturbs
    only those layers. It is a loose floor; report it as such.
  - Results still pending: the all-test-world readout check and the KL runs. I'll verify their
    JSONs when they land.
- **Both KL minors resolved (`d5442b5`):** bar (b) now uses 16 different A-dev worlds, each at a
  seeded random reachable state (one per prompt, logged as `b_readout_world_state`), and the
  noise floor is labelled loose in the output.

**E5 S2 lr sweep results (`be26458`, ~01:10 IST): the selection rule was applied correctly.**
- `selection.json` was recomputed from the three `eval_dev100/summary.json` files: mean of
  T1/T2/T4 = 0.6755 (×0.5), 0.6761 (×1), **0.7076 (×2)**. That gives LoRA 2e-4 and P 2e-3. Eval
  commit `16f5463`, dev only.
- **MINOR · boundary choice.** ×2 is the top of the grid, so the optimum may lie above it.
  Extending the grid now would be post-hoc, unless the *same* extension is applied to every
  model type (S1, text, B2, B3). Either leave it and note "selected at the grid edge", or extend
  all of them equally.
- **An early dev signal to watch (not a result, and no comparison yet):** with the correct
  readout, ×2 scores T1 0.906 and T2-seen-differs 0.961 (n = 335), but **T4-binding only 0.108
  (n = 93)**. H1 needs correct − none ≥ +15 points on T4-binding.
  - T1 and T2 are high, as the argmax/lookup channel predicts (E5-1).
  - T4, the task that needs Qwen to combine the skill with a text constraint, is where the
    claim lives, and it's low.
  - The *none* arm isn't evaluated in the sweep, so no inference yet. Don't revise the bars or
    tasks in response to dev numbers: they're pre-registered. If H1 fails, report the failure.
- `queue_pod1.sh`: full S2 at the chosen lr, then a dev eval on all 200 A-dev worlds (none,
  correct, wrong, shuffled, B1: the power gate's input), then KL, then the S1 sweep and full run.
  Each job is wrapped by `job.sh`, which includes the code-hash check.

**E5 second pod (`ecc341c`, ~01:15 IST).**
- **MAJOR · spend control: the per-pod backstops add up to more than the approved cap.** Pod 1
  (`e5-train`) auto-terminates at **$19** and pod 2 (`e5-train2`, rented 19:34Z) at **$8**, so
  the backstops total **$27 against the $20 cap** the user approved for the 0.8B phase. The burn
  is now $0.70/h (2 × $0.35), so the cap is reached after ~28 pod-hours combined. That isn't
  imminent, but nothing enforces the cap across both pods.
  - **Fix:** lower pod 1's backstop so the sum is ≤ $20 (e.g. pod 1 $12 + pod 2 $8). Or track
    combined spend in `spend.csv` and stop both at $20. Record the decision.
- `queue_pod2.sh`: condition 5 (text) and B2 each get the **same** `sweep.sh` and selection
  rule as S2 (E5-5 equal tuning ✓), then a full run and a dev eval, plus base B0 and zero-shot
  text/B2 on dev. Dev only, and every job goes through `job.sh` and its code check.
- **Spend flag addressed (`f39d910`):** `pod/spend_guard.py` polls `lium spend` every 5 min, sums
  both E5 pods plus the final spend of any removed ones, and runs `lium rm` on both at **$19.50
  combined**. The first reading (19:37Z) shows $0.30 + $0.02 = $0.32, consistent with pod 1 up
  0.87 h at $0.35/h. Lium can't lower a pod's backstop in place, which is logged in `spend.csv`.
  - **Residual MINOR:** the guard runs on the local machine. If that process dies or the laptop
    sleeps, only the per-pod backstops ($27) apply. Check that it's still running (the log
    should gain a line every 5 min), and remove the pods promptly when the queues finish.

**E5 pod swap + `analyze.py` + power gate (`9380b16`, `e708a5b`; reviewed ~01:25 IST).**
- **Spend:** pod 1 lost its GPU on the host and was removed. It ran 0.904 h and cost $0.32, and
  `s2_full` never started. Replacement pod 3 has a $11 backstop, and the guard was restarted
  with prior $0.32. Per-pod backstops are now $8 + $11 = $19, plus $0.32 spent, so ≤ $20 even
  without the guard ✓. The queue now waits for the kernel install and checks the GPU.
- **`analyze.py` matches the pre-registered bars:** H1 (T4 binding, ≥ +15, CI > 0), H2 (mech T2
  seen ∧ differs-naive, ≥ +10), H3 (both T2 sets vs B3), H4 (12 upper bounds < margin), and N1/N2.
  It uses a 10,000-resample cluster bootstrap over worlds and a ratio estimator. ✓

**E5-14 · MAJOR · the power gate controls each H4 test separately, but H4 needs all 12 to pass.**
- `power_gate.py` picks, for each (control, task), the smallest margin with P(upper < margin |
  true 0) ≥ 0.8 on dev, then takes the max over the 6 dev pairs. `analyze.py` then requires all
  **12** upper bounds to pass: 2 controls × 3 tasks × **2 test splits**.
- If the tests were independent at 0.8 each, P(H4 passes | every control truly null) could fall
  as low as 0.8^12 ≈ 0.07. They're positively correlated, and taking the max margin lifts most of
  them above 0.8, so the real value is higher, but unknown. H4 could fail by chance with
  well-behaved controls.
- **Fix, before `power_gate.json` is committed:** simulate **jointly**. In each bootstrap
  replicate, resample worlds once, compute all (control, task) upper bounds, and count a pass
  only if all are below the margin. Choose the margin and n so that **P(all pass | 0) ≥ 0.8**.
  Apply it to both test splits, with the same n per split, or estimate the mech-split variance
  separately if dev can't represent it.
- MINOR: the gate uses a normal upper bound (mean + 1.96 SE) while `analyze.py` uses bootstrap
  percentiles. Use the same statistic in both.

**E5-15 · MINOR · `analyze.py` gaps against DESIGN §5.**
- H1's "correct > B1" sanity clause and the condition-5 contrast beside H1 aren't computed.
  Add them, even though they're not pass criteria.
- `paired()` aligns records by order and asserts only `wid`. Also assert a per-record question
  or state id, so a reordering can't silently mispair.

**E5 joint power gate (`def948b`, ~01:35 IST): E5-14 and E5-15 resolved.**
- `stats.py` gives one pairing, by (wid, kind, question id) and never by order, and one
  statistic, a percentile cluster bootstrap, shared by `power_gate.py` and `analyze.py`.
- The power gate keeps the 6 per-world statistics together, so their correlation survives. Each
  replicate draws worlds once per test split, computes all 12 upper bounds and takes their
  max, and the margin is the 80th percentile of that max. That is P(joint pass | all nulls) ≥ 0.8
  by construction ✓.
- `analyze.py` adds H1's correct > B1 clause and the condition-5 contrast.
- MINOR: the gate's inner bootstrap uses fewer resamples than analysis's 10,000. Log `--inner`
  in `power_gate.json`, and check that the margin is stable on a re-run with a different seed.
- MINOR: both test splits are modelled on dev, which has no held-out mechanic. If the mech split
  turns out noisier, the H4 mech tests are under-powered. Report the realised test-split
  ICC/discordance next to the gate's dev estimates.

**Early dev signal, H3 (not a result):**
- `results/e5/b3/b3_A-dev.json`: the readout-only MLP B3 scores **T2 0.962, and 1.000 on the
  seen ∧ differs-from-naive pairs**. The S2 ×2 sweep model with the correct readout had
  0.926 / 0.961 on the first 100 A-dev worlds. These aren't the same model and the subsets don't
  fully overlap, so this is indicative only.
- A ceiling of 1.000 means **H3 on the H2 pair set will probably fail**: correct can at best tie
  B3. That is what B3 exists to detect. On T2 the readout is trivially decodable, and a language
  model adds nothing there.
- The bar is pre-registered. **Don't change it**: report it as found. The question of whether
  Qwen adds anything beyond a lookup then rests on **T4 (H1)**, where B3 can't compete.

## E3 GPU stage A: batched practice on the circuit (`worktree-dp-e3-worlds` @ `6eeb231`; reviewed ~01:45 IST)

**Verdict: exact, and the numbers reproduce.** I recomputed from `results/e3/gpu_practice/summary.json`:
- **160 / 160 worlds exact** against their own `ref.py` traces, and 160 / 160 circuit-printed
  practice responses equal `ref.py`. The vx circuit, Triton, B = 32 and 800-move budget appear
  in the logged command.
- **Read-back:** 5 / 5 batches have `circuit_readback.equal: true` (worlds 1122, 1131, 1151, 1091
  and 1087), using real 800-move skill blocks from executor state with the A+B decode. This
  closes my E3-9 citation note.
- Useful tokens: 120,477,583 / 4,065.3 s = **29,636 tok/s**. The step time, 795.2 s / 743,426 =
  1.070 ms, matches E2's B = 32 Triton 1.058 ms. The higher useful rate comes from low padding
  (length-sorted batches), not a faster circuit. ✓
- Per world: median 25.3 s as a batch share vs **148.8 s measured at B = 1** (fused, exact). Both
  are reported (E3-10 ✓).
- The learned route reaches the goal on **152 / 160** held-out worlds, from the printed responses.

Findings:
- **MINOR · the padding figure.** The commit says "padding 0.3–1.1%", but batch 5's
  `padding_fraction` is **0.019 (1.9%)**. Correct the range to 0.3–1.9%.
- **MAJOR (bookkeeping, project-wide) · the spend log is split across branches.**
  `results/spend.csv` differs on master (E1/E2, $0.92), E5 (its pods, its own $19.50 guard) and
  E3 (pod `e3-gpu`, "IN PROGRESS", cap $12, "user approved directly in session"). All draw on one
  Lium balance (E3 notes $40.47 before). No single file shows the project total, and E5's
  guard only watches E5's pods.
  - Worst case today: $0.92 + $20 (E5) + $12 (E3) ≈ **$33**, under the brief's $50 total. It's
    unenforced, and it rises with any new approval.
  - **Fix:** one project-level ledger on master, merged from the branch rows, with a running
    total checked against $50, plus the cap of each approval and who gave it.
- Approvals: the E3 agent records that the user approved a $12 E3 cap directly. I can't see the
  user's sessions, so I'm noting the claim, not verifying it.
- **Spend ledger flag addressed (master `9520854`):** `code/spend_total.py` merges
  `results/spend.csv` from master, E3 and E5 (committed version, or the working copy if newer),
  closes rentals by pod name, and estimates open rentals as elapsed time × rate.
  `results/SPEND_TOTAL.md` at 20:02Z: logged $1.24 (E1+E2 $0.92, E5 pod 1 $0.32), plus 3 open
  pods ≈ $0.81, total **$2.05 of $50**. I checked the E3 open estimate: 18:36 → 20:02Z = 1.43 h ×
  $0.35 ≈ $0.50. ✓
  - MINOR: `SOURCES` is hard-coded to three branches. Add E4, E6 and the lifesim branch, or
    discover `worktree-dp-*` branches, so a new rental elsewhere can't be missed.
  - MINOR: headroom is computed from *spent* money, not from *approved caps*. Add an
    "approved caps" line (E5 $20, E3 $12, as recorded by those agents) so committed headroom
    ($50 − $0.92 − $32 ≈ $17) is visible as well as spent headroom.
- **Readout check on every test world (`3190e70`): verified.** I summed the 12 bank JSONs in
  `results/e5/readout_check/`: **3,000 unique worlds** (A-test-world, A-test-mech and
  B-test-mech, 1,000 each), 99,991 calls, 3,399,694 words (1,867,962 nonzero), **17,965
  key-holding-state readouts**, **0 mismatches**, and no world with `mismatched_words > 0`.
  All totals match the commit message. This closes E5-11's remaining minors (all test worlds,
  key-bit states). The readout E5 trains and evaluates on is now verified against what the RV32
  firmware writes on `ref.py`.

**E3 stage B pilot (`e5d23ab`, ~01:55 IST): real Qwen3.5-4B, 5 worlds. Correctly labelled
"not a result".**
- `replay_ref.json`: **248 / 248** tool calls are identical on `ref.py`, over 5 worlds and all 5
  conditions. Random glyphs and fla kernels are used. The run took 522 s.
- Pilot rates (n = 5; **no inference**): success_any is alone 0.6, text_exp 0.6, practice 1.0,
  practice_text 0.8, restored 1.0. Condition 2's real prefill is 6,435 tokens (median),
  consistent with the 5.8–6.7k measurement. Don't quote these anywhere except as plumbing.
- **MAJOR (planning) · the full-run time must be re-estimated from the pilot before launch.**
  - Measured decode is **~35.8 tok/s at batch 5**, against the plan's *assumed* 300–800 tok/s
    batched (`GPU_PLAN.md`).
  - Measured decode volume is lower than planned: median 527–1,049 decode tokens per condition
    per world, so ≈ 160 × 5 × ~700 ≈ **0.56M** vs the planned 0.8–4M.
  - At batch 5 that is ≈ 0.56M / 35.8 ≈ **4.3 h**, over the 4 GPU-h single-job rule.
  - Either raise the batch size, measuring tok/s at the new batch on a second short pilot rather
    than assuming linear scaling, or split by condition into jobs under 4 h. Update `GPU_PLAN.md`
    with the measured numbers.
- Explanations: in the practice condition 1 / 5 explanations copied the firmware text verbatim
  (the flag works). Pair recall is 0.8 there vs 0.2 for text_exp, but with n = 5 and the
  copy/paraphrase caveat (E3 pair_score note), blind grading must decide.
- **Re-plan done (`6183ae3`).** `GPU_PLAN.md` now uses the pilot's measurements: 522.5 s for 25
  episodes, 18,720 decode tokens = 35.8 tok/s wall-clock, and ~3.7k decode tokens per world.
  The cause is named (HF `generate` re-encodes the whole conversation each turn).
  - Re-estimate: 104.5 s per world at batch 5 → **2.3 h per 80-world job**, so the run is split
    into two jobs (`--skip`) under 4 h, with an abort rule. I checked the arithmetic:
    80 × 104.5 s = 2.32 h ✓.
  - **No post-pilot tuning on test worlds:** the only `harness.py` changes since the pilot are
    `--skip`, progress lines and `world_ids` in the summary. No prompt or tool text changed, so
    looking at pilot worlds 1000–1004 didn't feed back into the method. ✓
  - `aggregate_stage_b.py` builds tables from the full jobs only (the pilot is excluded), and it
    refuses to merge jobs whose model, build or per-condition batch size differ (E3-11 ✓). The
    blind grading set includes the pilot's explanations. MINOR: worlds 1000–1004 then appear twice
    in the grading set (pilot and full). Mark the duplicates in the key, and score the full-run
    copies for the table.
- **Duplicate-grading minor resolved (`ea77114`):** pilot items are now flagged
  `pilot_duplicate` in the blind key, and only full-run copies get `score_for_tables`.

## E5 first full results: S2 on A-dev + H5 (`2394792`; reviewed ~02:15 IST)

**I recomputed everything from the raw `eval_dev/*.jsonl` (200 A-dev worlds, high budget),
`kl.json` and `probe_collapse.txt`. All of the commit's numbers reproduce exactly.**

| cond | T1 (n 3,310) | T2 (n 1,600) | T2 seen∧differs (n 678) | T4 (n 384) | T4 binding (n 184) |
|---|---|---|---|---|---|
| none | 0.759 | 0.783 | 0.637 | 0.031 | 0.022 |
| correct | **0.965** | **0.965** | **1.000** | 0.477 | **0.060** |
| wrong | 0.484 | 0.708 | 0.491 | 0.000 | 0.000 |
| shuffled | 0.522 | 0.726 | 0.529 | 0.016 | 0.016 |
| B1 (computer alone) | 0.911 | – | – | 0.469 | 0.000 |

### H5 (text fidelity): FAILS for S2, decisively. This is a measured, final result for this checkpoint.
- `a_kl_no_skill_mean` = **14.03 nats**, top-1 = **0.000**, against a noise floor of 0.00065
  (bar: ≤ 0.02 and ≥ 0.97). With a readout on every token: 15.65 nats.
- `probe_collapse.txt`: on "Explain why the sky is blue…" the S2 model greedily emits
  `" D left left left…"`, and on code `" A A A…"`. With LoRA off it produces normal text.
- The named cause, answer-only loss leaving every other position unconstrained, is plausible.
  At r = 16 on all 150 maps with lr 2e-4 (the grid-edge choice, see the sweep note), nothing
  anchors the LoRA to base behaviour.

### What the dev numbers say (dev, not the pre-registered test verdict)
1. **The model uses the readout heavily, but as a lookup.** T1 and T2 rise to 0.965, and T2
   seen∧differs to **1.000**, exactly the argmax/lookup channel (E5-1). B3 (readout-only MLP)
   was also 1.000 on that subset on dev, so **H3 will tie at ceiling and fail.**
2. **The task that needs Qwen's own reasoning doesn't improve.** T4-binding is correct 0.060 vs
   none 0.022 (+3.8 pts, n = 184), far below H1's +15. On all of T4, correct (0.477) ≈ B1
   (0.469): the model follows the computer's greedy route and ignores the text constraint.
3. **Wrong and shuffled skills actively hurt** (T1 0.48–0.52 vs none 0.76). That passes H4's
   direction (the brief: "should hurt or be ignored"), and it confirms that the model obeys
   whatever is injected. That is the safety point in DESIGN §10: a wrong block silently degrades
   behaviour, which is why the signed-header check matters.

### What should happen next (my recommendation, per BRIEF §5 "stop after any experiment that fails its pass bar" and §9)
- **Report to the user before any further training spend.** H5 has failed for S2, and the dev
  signals point to H1 and H3 failing too.
- The pre-registered contingency (DESIGN §3/§7) is to switch to **skill-gated LoRA**, which makes
  H5(a) exact. It doesn't fix (b): with a skill loaded, chat stays collapsed (15.6 nats). It also
  doesn't touch the T4 or argmax findings.
- Anything else is a **methods change made after seeing dev data**: adding an LM or KL loss on
  non-answer tokens, a lower lr, or S1 (P only, Qwen frozen, which is H5-exact by construction).
  These are legitimate on dev, but they must be reported as a revision, with the original S2
  failure kept in the results.
- Running the pre-registered **test** evaluation of S2 as-is would be cheap. It would turn these
  dev signals into the actual verdict on the core question, as long as the power-gate file is
  committed first (gate 3).

### Deviation review: KD retraining (relayed by @organizer, ~02:25 IST; not yet committed)
**The deviation:** retrain S2, S1, condition 5 (text) and B2 with an added KD term, KL to frozen
base Qwen on non-answer tokens. It is applied identically to all four, documented as a
deviation made on dev evidence, and the failed S2 run stays as a reported negative.
- **Approval:** @organizer states the user approved this through it. I can't verify relayed
  approvals. The user should confirm directly, because this re-opens training spend after a
  failed bar (BRIEF §5 and §9).

**Test-data check (done now): no test data touched by any model.**
- No `results/e5/power_gate.json` and no `results/e5/test_eval_log.jsonl` exist on
  `worktree-dp-e5-design` (committed tree, at `2394792`) or in its working copy.
- `eval.py` refuses `A-test*`/`B-test*` without the gate file, and `train.py` refuses test splits.
- Every committed eval output is `A-dev`. The only test-split contact is `readout_check/`,
  which runs the *learner firmware* on `ref.py` with no model and no labels. That's fine.
- The pods receive code through `git archive` plus `verify_code.py`, so a gate file can't
  exist there unless it's committed first.

**On the deviation itself: acceptable, with conditions.**
1. **The H5 prompts must not be in the KD data.** KD must not use `q35/report.PROMPTS` (the 16
   textcheck prompts) or their continuations, or H5 becomes a training-set measurement. Assert
   it in `train.py` by hashing the prompts.
2. **KD only on gridworld sequences may not fix general chat.** The non-answer positions are map
   and question text, and H5 is measured on generic chat and code prompts. Expect (a) to improve
   but not necessarily pass. Add a small KD mix of generic text that excludes the H5 prompts, or
   be ready to report that H5 still fails. Don't tune the KD weight against the H5 prompts:
   choose it on a separate held-out generic-prompt set.
3. **Apply KD with the readout as in training,** including the 20% readout dropout. Report
   H5(b), skill loaded on unrelated prompts, which was 15.6 nats, as well as (a).
4. **Same lr rule for all four.** Either re-run the identical 3-point sweep and selection rule
   for every model under the new loss, or fix the old lrs for all and say so. Don't re-sweep
   only some.
5. **What the deviation can and can't fix.** KD targets H5 only. The dev signals that matter for
   the core question are the T4-binding gain (+3.8 pts vs H1's +15) and H3's tie at ceiling with
   B3. Those are not caused by the collapse, so KD shouldn't be expected to rescue them. Report
   the pre-registered bars on the KD models' test runs exactly as registered.
6. **Spend.** Four retrains plus sweeps fall within the E5 $20 cap (check `SPEND_TOTAL.md`; the
   spend guard is at $19.50). Keep each job under 4 h.

### E5 spend guard stalled (observed 22:22Z, 11-01)
- The `spend_guard.py` process (pid 7108) is alive, but `results/e5/gpu/spend_guard.log` has had
  **no reading since 20:58Z**, 84 min without an entry against a 5-min interval. It is most likely
  blocked inside `lium spend` (`subprocess.run` has no timeout), or the host slept. Either way
  the combined $19.50 cap **isn't being enforced right now**. Only the per-pod backstops
  ($8 + $11) apply.
- Estimated exposure now: pods e5-train2 and e5-train3 have been up since 19:34Z and 19:40Z, ≈
  2.8 h each at $0.35/h ≈ $1.95, plus $0.32 prior ≈ **$2.3**. That is far from the cap, and the
  backstops still bound it. But @e5-train has been waiting on a user question, so the pods are
  probably **idle and billing (~$0.70/h)**.
- **Fix:** add `timeout=60` to the `lium spend` call and restart the guard. Remove the idle pods
  while the retraining decision is pending (re-renting costs minutes).

## E3 stage B job 1: failed run, honestly reported (`6efd163`; reviewed ~00:20Z 11-02)
- **What happened (verified in `run.log` / `job.out`):** 80 worlds at batch 16 started 20:11:43Z.
  `torch.OutOfMemoryError` (SDPA prefill, needed 2.37 GiB with 375 MiB free) hit at **22:32:20Z**,
  after allocator OOM retries from 20:33Z. Harness exit 1, replay exit 1. **No episodes were kept**:
  the harness only wrote at the end.
- **Spend:** pod `e3-gpu` 18:36:02Z–23:37:38Z = **5.02 h, $1.76** (5.02 × 0.35 = 1.757 ✓). The pod
  idled ~65 min after the crash because the agent's monitor had expired; the report says so
  plainly. Each job stayed under 4 GPU-h: stage A ~1.2 h, pilot 0.15 h, job 1 2.35 h.
- **Not affected:** stage A (exact) and the pilot.

Before re-running (recommendations):
1. **Write episodes per chunk** (append to `episodes.jsonl` as each lockstep chunk finishes), so
   a crash loses one chunk, not the job.
2. **Batch size per condition.** Condition 2's prompts are 5.8–6.7k tokens and grow each turn,
   so give `text_exp` a smaller batch (e.g. 4–5, which fit in the pilot) and keep 16 for the
   short-prompt conditions. This stays within E3-11: the layout is fixed *per condition* and
   logged. Or set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the error itself points to
   6.26 GiB reserved but unallocated, i.e. fragmentation.
3. **Fail fast:** abort the job if allocator OOM retries exceed a small number, rather than
   crawling for 2 h.
4. **A watchdog that outlives the agent's monitor:** have the pod remove itself (or stop
   billing) N minutes after the job exits, independent of a local monitor. This is the same
   failure mode as E5's stalled spend guard.
- **Retry fixes (`c56219d`):** recommendations 1–2 are done, 3 is handled differently, and 4 is
  still open.
  - **(1) Incremental saves:** each chunk is appended and fsynced to `episodes_partial.jsonl`.
    Resume skips finished chunks and refuses to resume with different arguments
    (`run_args.json`). A stub cut-and-resume test gives output identical to an uninterrupted run
    (20/20).
  - **(2) Per-condition batch:** `--batch-size-text-exp`, with the retry at batch 8 and
    condition 2 at 4. `expandable_segments` is set.
  - **(3) OOM:** instead of failing fast, a batch that OOMs is split in halves for that turn,
    and each split is printed and counted (`oom_splits`). MINOR: an OOM split changes that turn's
    batch composition, and batched decoding isn't bit-identical (E3-11), so **episodes touched by
    a split aren't reproducible by a rerun**. Log *which* episodes and turns were split, not just
    the count, and report `oom_splits` in the results. If it's large for one condition, rerun that
    condition at a smaller fixed batch rather than mixing.
  - **(4) Still open:** there is no pod-side self-removal after the job exits (`stage_b.sh` ends
    at `STAGE_B_DONE`). Add e.g. `lium rm` via an API token, or a `shutdown` after a grace
    period, so an expired local monitor can't leave the pod idling again.
  - Note: the harness runs with `python -s` instead of `-I`, so `PYTHONPATH` can reach the
    separately installed fla. That is documented in the script. Acceptable under BRIEF §4.7
    ("where practical").

### Decisions relayed by @organizer (~03:40Z 11-02)
- The user chose "Retrain with KD" for E5, through an AskUserQuestion in @organizer's session.
  The E3 stage B retry is approved within the $12 E3 cap.
- Both agents have been asked to make pods remove themselves when a job exits, and E5 to add a
  timeout to its spend guard.
- I'm recording these as relayed decisions (I can't see the user's answer myself). I'll check
  the KD conditions from the deviation review when the retrain lands: H5 prompts excluded from KD
  data, a separate generic set for the KD weight, the same lr rule for all four models, and both
  H5 (a) and (b) reported.

## E5 pre-KD dev results: S1, B2, base, zero-shot (`0fc453d`; reviewed ~04:50Z 11-02)

I recomputed everything from the raw jsonl (200 A-dev worlds, high budget). All the numbers in
the commit reproduce.

| model / cond | T1 | T2 | T2 seen∧differs | T4 | T4 binding (n 184) |
|---|---|---|---|---|---|
| base B0 | 0.393 | 0.255 | 0.236 | 0.000 | 0.000 |
| S1 none (= base, P(0) = 0) | 0.395 | 0.256 | 0.236 | 0.000 | 0.000 |
| **S1 correct** (Qwen frozen, P only) | **0.947** | **0.955** | 0.988 | 0.490 | 0.087 |
| S1 wrong / shuffled | 0.380 / 0.448 | 0.691 / 0.701 | 0.463 / 0.493 | ≈ 0 | ≈ 0 |
| S2 correct (earlier, LoRA collapsed) | 0.965 | 0.965 | 1.000 | 0.477 | 0.060 |
| **B2: experience as text, own LoRA** | 0.897 | 0.877 | 0.917 | **0.573** | **0.397** |
| zero-shot text readout / B2 log (base) | 0.449 / 0.428 | 0.265 / 0.259 | – | 0 | 0 |
| B1 computer alone (earlier) | 0.911 | – | – | 0.469 | 0.000 |

**What this says (dev, not the registered test verdict):**
1. **The weak form of the core question looks like a yes.** In S1, Qwen's own layers are frozen
   and only the 0.8M-param projection P is trained. With the correct readout it goes from 0.395
   to **0.947** on T1 and from 0.256 to 0.955 on T2, while wrong and shuffled readouts hurt.
   Unchanged Qwen layers do use a computer-written vector injected without text, at least for
   lookup-type decisions. H5(a) is **bitwise identical to base** with no skill loaded (KL 0),
   which is pre-registered and passes.
2. **But the key baseline beats the readout where reasoning is needed.** On T4-binding (the H1
   task), **B2 = 0.397** vs S1 correct 0.087 and S2 0.060. Qwen given the raw experience as text
   (with its own LoRA) composes the text constraint far better. On T1 the readout leads B2 by
   only ~5–7 pts. This is exactly the comparison BRIEF §4.3 calls mandatory, and on dev it
   favours text.
3. **H5(b) for S1 is 11.08 nats** (top-1 0.045) with a readout on every token. A loaded skill
   changes normal chat heavily even with Qwen frozen. That is the DESIGN §10 safety point
   (steering through the port) made concrete.

**Findings:**
- **E5-16 · MAJOR · the primary contrast (condition 5, text readout) is missing.** Its sweep
  never ran: `sel_text.log` shows `FileNotFoundError … runs/sel_text/sweep_text_x0.5/…`, because
  `sweep.sh` didn't create `runs/` on a fresh pod. DESIGN makes condition 5 the primary contrast,
  and nothing about it exists yet. It must be in the KD retrain, with the same sweep rule.
- **E5-17 · MINOR · grid-edge selections on both sides.** S2 chose ×2 (top edge), B2 chose ×0.5
  (bottom edge: 0.6355 > 0.5986 > 0.5759, monotone), S1 chose ×1 (interior). Two of the three
  optima may lie outside the grid. If the KD retrain re-sweeps, widen the grid **for every model
  equally** (e.g. ×0.25 to ×4). Otherwise note the edges in the results.
- **Interpretation guard for the write-up:** B2's T4 advantage could partly be model-specific.
  B2 trains on long logs that contain the full trajectories (including routes around cells),
  which is close to what T4 needs. That is still "the same experience as text", so it's a fair
  baseline. Report it as such and don't explain it away.
- **E3 (`64c047f`):** the OOM-split minor is resolved. Each split logs (world, condition, turn)
  per row, episodes carry `oom_split_turns`, and the summary counts affected episodes. Pod
  self-removal (recommendation 4) has been requested by @organizer and is not yet committed.
- **E3 pod self-removal resolved (`0598ec7`):** each full stage B job is now a bounded
  `lium job run` (`launch_job.sh`) with `--budget 1.6 --deadline 3h45m`. Removal is scheduled on
  the server, so it holds if the Mac sleeps. Output is copied back even on failure (an EXIT
  trap), and the job resumes from a partial output folder. Spend bound: 2 jobs × $1.60 + $1.76
  already spent = **≤ $4.96, within the $12 E3 cap**, and each job is under 4 h. ✓

## E5 KD retrain plan (`52352de`, DESIGN §3.1; reviewed ~05:20Z 11-02, before any KD model is evaluated)

**Conditions from my deviation review, checked in code:**
- (1) H5 exclusion: `generic_text.py` drops any sample that shares an 8-token window with an H5
  prompt plus base continuation, or contains an H5 prompt string. It asserts no overlap in pool
  or select, and that pool ∩ select = ∅. ✓ (but see E5-18)
- (2) Separate selection set: λ ∈ {0.3, 1, 3} is chosen by `select_kd.py` on WikiText-103
  validation plus Alpaca rows 40,000+, never on H5. The rule (smallest λ with KL ≤ 0.02 and
  top-1 ≥ 0.97, else the largest) was fixed before the runs, and the same λ is used for all four
  models. ✓
- (3) H5 (a) and (b) are reported for every model. ✓
- (4) lr is re-swept for all four models on ×{0.25, 0.5, 1, 2, 4} with the same rule
  (`sweep.sh`), which addresses E5-17. ✓
- (5) The bars are unchanged and the first-round runs are kept as reported negatives. S1 H5(b)
  is flagged as a safety finding, and B2 0.397 vs 0.06–0.09 is stated plainly in DESIGN §3.1. ✓
- E5-16: `sweep.sh` now creates `runs/`, and condition 5 is in the retrain. ✓
- The spend guard has 60 s and 120 s timeouts. ✓ The decision not to use the pre-registered
  skill-gated fallback is justified in §3.1 (it would break the shared weights across
  none/correct/wrong/shuffled). That's a sound reason, and it's documented.

**E5-18 · MAJOR (cheap to check) · the 8-gram ban probably removes all of the Alpaca chat data.**
- The H5 chat prompts are encoded with `apply_chat_template(..., add_generation_prompt=True,
  enable_thinking=False)` (`kl_check.encode`). So the banned 8-grams include **template-only
  windows**, e.g. `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`.
- Every Alpaca sample is built with the same template, so `clean()` will drop it. `clean()`
  doesn't assert a minimum count, so the "generic mix" may silently become WikiText-only. KD
  would then never see chat-formatted text, which is exactly what half the H5 prompts are.
- **Check:** `stats["pool"]["chat"]` and `stats["select"]["chat"]` in `runs/generic.pt` (and
  `dropped_for_h5_overlap`).
- **Fix:** ban only 8-grams that contain at least one non-special, non-template token (or build
  the ban from the H5 prompt *text* and continuation tokens without the template). Assert
  chat ≥ ~90% of the requested n.

**Spend (E5 so far): $6.74 logged** (pod 1 $0.32, pod 2 $3.23, pod 3 $3.19). About 6 h of that per pod was
**idle** after the queues finished, while the Mac slept, about $4 wasted. The remaining E5 cap is
≈ $13.26. The retrain (3 λ runs + 4 × 5 lr points + 4 full runs + evals, with the KD teacher
forward adding ~30–50%) should fit, but use bounded `lium job run` jobs with server-side
removal, as E3 now does, rather than long-lived pods watched from the Mac.
- **E5-18 resolved (`13c3c98`).** The ban is now built from the H5 prompt *text* tokens and base's
  continuation tokens only, with template tokens excluded. The code asserts that ≥ 90% of each
  half (WikiText and Alpaca) survives, so the mix can't silently become WikiText-only.
- **Bounded jobs (`orchestrate.sh`):** every step is a `lium job run` with a server-side budget
  and deadline. λ runs first, then four parallel sweep → full chains. I summed the budgets: λ
  0.80 + S2 1.70 + S1 1.70 + B2 2.05 + text 2.75 (+0.90 for an optional second text job) =
  **$9.90**, and $6.76 spent + $9.90 = **$16.66 worst case, under the $20 E5 cap** ✓. Up to 4 RTX
  4090 pods run at once, which is within the "≤ one 80 GB GPU" rule (none is larger).
  - MINOR: the `text` full job's deadline is exactly **4h**. BRIEF §4 says "ask before any
    single job **over** 4 GPU-hours", so this is at the limit, not over it. Fine, but it leaves
    no setup margin. The checkpoint/resume second job (`full_text_2`) covers an overrun. ✓
  - If a sweep job hits its deadline, no `selection.json` is written and that chain stops with a
    log line. That's a safe failure, but report any chain that stopped, rather than leaving that
    model out silently.
- **Project ledger refresh (master `3712473`):** it now skips subtotal rows and de-dupes rentals
  by pod. **$9.44 logged** (E1+E2 $0.92, E3 $1.76, E5 $6.76; 0.92 + 1.76 + 6.76 = 9.44 ✓), with
  no open rentals as of 04:57Z.
- Committed worst case from the job bounds I reviewed: E3 retry ≤ $4.96 total, E5 KD ≤ $16.66
  total, so the project is ≤ **$22.5 of $50**. The ledger still reports spent, not committed,
  headroom (my earlier minor).
- **E5 KD bug fix (`2d078fe`):** the first λ job failed ($0.10, logged). Gradient checkpointing
  recomputes layers in backward, and the injection hooks then read whatever `inj.readout` held
  at that moment, which was the generic batch's readout, not the task batch's. Each part now has
  its own backward with its own readout in place, and gradients accumulate before the step. This
  is the right fix.
  - The first-round (no-KD) runs aren't affected: one readout was set per step, before forward,
    and left unchanged through backward.
  - A smoke gate now runs first (a few KD steps, select-set KL, a 4-world dev eval, budget $0.25)
    and stops the orchestrator if it fails. ✓
  - MINOR: add a unit check that the gradient with checkpointing equals the gradient without
    it, for one mixed step on the tiny model. That would catch this class of hook/recompute bug
    directly.
- **Checkpoint-gradient test added (`b0e9b5d`), closing my minor.** `ckpt_grad_test.json`: on a
  tiny random Qwen3.5 on CPU, the per-part backward matches no-checkpointing on all 53 trained
  tensors (max abs diff 1.9e-9). The old single-backward pattern either crashes (a size mismatch
  of 12 vs 9) or, with equal shapes, gives silently different gradients. That confirms both the
  bug and the fix.

## E3 retry job 1 paused; new end rule + refill schedule (`4ce0c2d`; reviewed ~06:20Z 11-02, before relaunch)

Requested by @organizer: is the new end rule identical across conditions, does it change scoring
vs the pilot and pre-registration, and is discarding the 32 episodes clean?

**The end rule is identical across all conditions. ✓**
- `EpisodeRun.feed` (shared by the serial and batched drivers) ends an episode when
  `ep.success_any`, or when the last allowed attempt has ended (`attempts ≥ allowed`, no attempt
  running, and the response says FAILURE or "no attempts left"). It also ends on a non-tool reply
  (unchanged), or at the backstop cap `attempts × (ATTEMPT_CAP + 2) + 20` = 176 turns for k = 3.
- Nothing in the rule branches on `cond`. The cap leaves room for all 150 moves, 3 starts, and
  the practice, explain or load setup calls that conditions 3, 3b and 4 need, within the +20.
  So no condition is cut short before its allowed play.

**What is scored doesn't change. Only the cost columns do, and uniformly. ✓ (with one note)**
- Success metrics are unaffected. `success_any`, `success_first` (success on attempt 1) and
  `success_moves` (the *first* success's moves) are fixed at the first success. Under the old
  rule, play after a success couldn't change them, and after the k-th attempt `start` already
  returned "no attempts left", so the old extra turns (world 1031's 250) were pure dead time.
- Cost columns get lower for any episode that used to keep going: `act_calls`,
  `real_interactions`, decode/prefill tokens and seconds. The rule is the same for every
  condition and the pilot never enters a table (`aggregate_stage_b.py`), so comparisons stay
  fair. **State in the write-up** that "real interactions" means "until the first success or k
  failed attempts".
- **Note on explanations:** `EXPLAIN_Q` is now asked right after the first success. Under the old
  rule, a model that chose to keep exploring after succeeding could have explained with more
  experience. This applies uniformly, but the pilot's explanations (which are in the blind set,
  flagged `pilot_duplicate`, not scored) come from the old rule. Keep them unscored, as now.
- Pre-registration (BRIEF E3: "k attempts with success/failure feedback") is respected: still
  k = 3 and the same prompt text.

**Discarding the 32 condition-1 episodes is clean. ✓**
- All 32 are dropped wholesale, by rule (old end rule and schedule), not by outcome. Only
  condition 1 had run, so there was no cross-condition result to peek at.
- The relaunch writes to a **new** output dir (`stageB_full_r2_jobN`, `job_b.sh`), so it can't
  resume from the paused partial. The fix was triggered by a behavioural pathology (a stalled
  loop), not by scores.

**Refill schedule:** deterministic and logged per episode. The stub shows refill = chunks (60/60)
and resumed = uninterrupted (60/60), and the tiny HF model reproduces.
- MINOR: `aggregate_stage_b.py` asserts that the model, build and per-condition batch size match
  across jobs, but **not the schedule**. Add `assert schedule equal`, so a chunked job can't be
  merged with a refill job.

**Spend:** the paused job cost ~$0.45. E3 total is $2.21 of its $12 cap. ✓

**Verdict:** OK to relaunch.
- **Schedule minor resolved (`190ed54`):** `aggregate_stage_b.py` now refuses to merge jobs whose
  per-condition schedule (refill vs chunks) differs, as well as batch size.

## E5 KD weight selection (`c5c0c54`; reviewed ~06:45Z 11-02)
- **E5-18 fix confirmed in data:** `generic.log` shows pool raw 3,000 / chat **3,000** (only 2
  dropped for H5 overlap) and select 64 / 64. The chat half survived.
- **The rule was applied as fixed:** `selection.json` shows no λ met KL ≤ 0.02 and top-1 ≥ 0.97 at
  r = 0 on the select set (128 sequences). So the rule takes the largest, **λ = 3.0** ✓. Same value
  for all four models, per the rule.

  | λ | KL r = 0 | top-1 r = 0 | KL skill loaded | top-1 skill loaded |
  |---|---|---|---|---|
  | 0.3 | 0.152 | 0.809 | 1.218 | 0.553 |
  | 1.0 | 0.156 | 0.811 | 0.794 | 0.638 |
  | 3.0 | 0.170 | 0.801 | 0.635 | 0.671 |

- **E5-19 · MAJOR (claim vs evidence) · "KD helps" isn't shown yet for r = 0.** The commit compares
  these numbers with the no-KD S2's **14.03 nats**. That figure is on the **H5 prompts**, for the
  **full** run with a different lr. These are on the **select set**, at **10%** of the data, with
  design lrs. Different set, data size and lr.
  - Within the λ sweep, the r = 0 drift is flat or rising (0.152 → 0.170), so λ doesn't control
    it. With a skill loaded it does fall (1.22 → 0.64).
  - **Fix:** add a **λ = 0 point in the identical setting** (S2, 10% of A-train, design lrs,
    select set). Cheap: one 10% run, about $0.06. Then "KD reduces drift" is a like-for-like
    statement. Don't use the H5 prompts for this; they're the test.
  - Until then the defensible statement is: "with KD, select-set KL at r = 0 is ≈ 0.15–0.17 for
    every λ tried, above the 0.02 bar".
- **Expectation, not a result:** with r = 0 drift around 0.15–0.17 on generic text, **S2-KD will
  likely fail H5(a)** on the QwenPU prompts too. S1 (P only) stays bitwise-exact at r = 0 by
  construction. The bar is registered, so don't move it. Report H5 per model as measured.
- Possible reason λ doesn't move the r = 0 drift, to check rather than assume: KD covers only 512
  sampled positions per batch, with a generic batch every 4th step, while the answer-token loss
  updates the LoRA every step. The per-step `kd` values in `log.jsonl` would show whether the
  term is converging.
- Spend: λ job $0.19, E5 total **$7.22** (7.03 + 0.19 ✓).
- **E5-19 accepted by @e5-train:** "KD helps" is withdrawn and the interim wording is the one
  above. The λ = 0 control is running as a bounded job (`4fbc9a0`, 45 min, $0.25 budget).
  - KD convergence, as reported by the agent: the logged per-step `kd` values stay around
    0.2–0.3 nats from step 20 to 160 at every λ (λ = 3: 0.21 … 0.24), so the term isn't
    converging within 170 steps. I'll check this against `log.jsonl` when the control lands.

**Input-name bug (`390ab77`).** In the sweep and control jobs, `job_entry.sh` copied inputs under
`in_*` names, so `KD_LAMBDA` was empty, and `sweep.sh` silently defaulted to kd = 0. Those four
sweeps were stopped after 15 min and their results discarded ($0.39). The λ = 0 control failed at
its KL step ($0.07). E5 total: **$7.68**. The fix fails loudly: `sweep.sh` exits 4 if `KD_LAMBDA`
is unset, and nothing defaults.

**Was the λ-selection job (`c5c0c54`) affected? No. I checked from its committed outputs.**
- In that job's path (`job_entry.sh` `lambda)` case), the generic set is **built inside the job**
  (`generic_text.py --out "$GENERIC"`) and λ is passed as a **literal** (`--kd "$L"`). Neither
  goes through the renamed `in_*` inputs.
- Each `lam_*/summary.json` records `kd` = 0.3 / 1.0 / 3.0 with `generic: runs/generic.pt`, and the
  argv shows `--kd 0.3|1.0|3.0 --generic runs/generic.pt`.
- Each `log.jsonl` has **nonzero** `kd` values, e.g. λ = 3: 0.208, 0.175, 0.296, 0.602, 0.321, …
- The skill-loaded KL falls steeply with λ (1.218 → 0.794 → 0.635). That couldn't happen if KD
  were off in all three.
- So the flat r = 0 drift (0.152–0.170) is a real property of this recipe, not this bug, and
  **the λ = 3 choice stands**. The λ = 0 control is still needed to say whether KD reduces r = 0
  drift at all (E5-19).

**E5-19 resolved: the λ = 0 control (`f20247d`) is verified.**
- `lam_0/summary.json`: kd 0.0, `--mode s2 --limit 600 --epochs 2`, lrs 1e-4 / 1e-3,
  tokens/batch 16384. That's the same setting as the λ sweep. `select_kl.json`: n = 128 (same
  select set size), **r = 0 KL 1.989** (top-1 0.388), and with a skill loaded **KL 10.27**
  (top-1 0.003).
- Ratios: 1.989 / 0.152 to 0.170 = **11.7–13.1×** at r = 0, and 10.27 / 1.218 to 0.635 =
  **8.4–16.2×** with a skill loaded. The stated "about 12× / 8–16×" ✓.
- The supported wording, which the agent will use: "KD reduces drift in the same setting (≈ 12×
  at r = 0, 8–16× with a skill loaded); above λ = 0.3 the r = 0 drift is flat in λ; no λ reaches
  the 0.02 bar."
- Second sweep attempt failed in 3 min (`need_kd` read an unset `$1` under `set -u`, $0.07),
  fixed and relaunched. The agent is checking a live log for kd = 3 before trusting the third
  attempt. When it lands I'll check that each sweep's `summary.json` records `kd: 3.0` and the
  generic path.

## E3 relaunch job 1 crashed (OOM); retry fix (`8545715`; reviewed ~07:45Z 11-02)
- **Cause (from `run.log`, as described):** an 8-row turn OOM'd and halved to 8 → 4 → 2 → 1. The
  single row (world 1013, cond 1, turn 139) still OOM'd with 22.71 GiB held, because the retry ran
  *inside* the `except` block, whose traceback kept the failed forward's activations alive. The
  diagnosis is right, and so is the fix: retry after the except block with gc + `empty_cache`, and
  pre-split any batch over 24,000 padded prompt tokens (deterministic, a function of the prompts,
  and logged). A single row that can't fit now raises. Fake-model tests cover the paths. ✓
- **Spend:** $0.424 for this job, so E3 is at $2.63 of $12. The 46 condition-1 episodes are
  discarded wholesale. Clean, for the same reasons as before.
- **MINOR · make "starts fresh" structural.** The output dir is still `stageB_full_r2_job1`, and
  `harness.py` resumes from `episodes_partial.jsonl` whenever `run_args.json` matches, which it
  would for this relaunch. Bump the dir name (e.g. `r3`), or assert that the input tarball
  contains no partial for this dir, so old-code episodes can't be resumed into the results by
  accident.
- **Planning:** the README measures **~57 s per finished episode** (condition 1, batch 8, refill).
  At that rate a job of 80 worlds × 5 conditions = 400 episodes takes ≈ **6.3 h**, and condition
  2's longer prompts will likely be slower. The bounded job's deadline is 225 min. So each
  80-world half will need **~2 bounded runs** chained through resume (each under 4 h ✓). Projected
  E3 total ≈ $2.63 + 2 × 6.3 h × $0.35 ≈ **$7**, within $12. Re-plan the job count in
  `GPU_PLAN.md`, rather than discovering it at the deadline.
- **Pre-split budget check (for @organizer).** `generate_batch` splits a turn in halves, before
  running, whenever `max(prompt length) × rows > 24,000`. That is a **deterministic function of
  the prompts**, the same threshold for every condition, and each split is logged with
  `"split": "tokens"` and its episodes' (world, condition, turn). `max_batch_tokens` is recorded
  in the layout.
  - **Does it change results between conditions?** It changes *batch composition* more often in
    condition 2 (long log prompts), so condition 2's turns run at a smaller effective batch.
    Batched greedy decoding isn't bit-identical across layouts, but that's small numeric noise
    with no expected direction. It's no more condition-dependent than the per-condition batch
    sizes already were (8 vs 4). Conditions never needed bit-identical decoding with each other,
    since their prompts differ anyway. What E3-11 requires is **reproducibility within a
    condition and no mixing**, and that holds: the layout is fixed by the prompts and logged.
  - OOM-triggered splits stay device-dependent. They're logged per episode and turn. Report the
    count per condition (`split_log`, `kind = oom`) and treat many OOM splits in one condition
    as a reason to rerun it at a smaller fixed batch.
  - **Report per condition** the number of turns split by tokens and by OOM.
- **On the proposed 4 × 40-world bounded jobs (~1.9 h, ~$2.7 total):** that conflicts with the
  crashed run's own measurement of ~57 s per finished episode. 40 worlds × 5 conditions = 200
  episodes × 57 s ≈ **3.2 h**, close to the 225-min deadline, and condition 2 is slower. The
  57 s may have been inflated by OOM thrash before the crash, but check it against the first
  job's progress lines. Rely on resume chaining for an overrun rather than on 1.9 h. The
  spend either way: 4 × ≤ $1.60 budgets + $2.63 ≤ **$9.03**, within $12. ✓
- **Re-plan and fresh-start resolved (`693b157`):** the output dir is now `stageB_full_r3_jobN`,
  and `job_b.sh` **refuses** to start if a partial exists, unless `RESUME=1`. Jobs are 40 worlds
  (4 jobs), and the `GPU_PLAN.md` re-plan uses the measured 57 s per episode (≤ ~3.2 h + 12 min
  setup per job, resume runs if the deadline hits). It projects ≤ $5.2 more, ≈ $5–8 E3 total of
  $12. The first job is reported before any more run. ✓ The table of the three failed attempts
  ($1.76 / $0.45 / $0.42) matches what I reviewed.
  - MINOR: `run_args.json` (the resume key) covers the model, args and `build_id`, but **not the
    harness code version**. A `RESUME=1` after a harness change would join episodes from two code
    versions into one condition. Add the commit hash, or a hash of `code/e3/`, to the resume key.
- **Resolved (`e4badec`):** the resume key now includes `code_sha256` over `harness.py`,
  `mirror.py`, `worlds.py` and `skillfile.py`, so a resume after any change to them is refused.
  The summary reports `splits_by_condition` with `tokens` and `oom` counts. E3 has no open
  findings before its first 40-world job.
- **E3 setup timeouts (`598ac0d`):** a 40-world job 1 attempt spent > 52 min in `uv sync` on a
  slow node and was removed by hand ($0.39, no episodes). E3 is now at **$3.02 of $12**
  (2.63 + 0.39 ✓). `job_b.sh` now bounds setup with `timeout`: 25 min for setup, 10 for fla,
  15 for the Qwen download, exiting 4 so the job ends and the pod is removed. ✓
  - MINOR: E3 has now lost **≈ $2.46 (≈ 81%) of its $3.02 to failed, idle or aborted runs**: the first pod's failed job 1 plus idle time, 3.43 h ≈ $1.20, then $0.45 + $0.42 + $0.39. Only stage A and the pilot produced results. Consider
    pre-building the venv and model into the input tarball or an image, so each job's setup isn't
    a network gamble.

## Explainer page fact-check (requested by @organizer, ~10:15Z 11-02)
Source: the organizer's `dreamputer.html` (artifact 4L8Uq8an…). Checked against the repo, this
review, and `vendor/QwenPU/README.md`, `docs/rv32.md` and `docs/vx.md`. Most numbers are correct.
The corrections I sent:
1. **E5 readout path (an overclaim):** "The host reads it straight out of the state" describes the
   design. In every E5 run so far, the readout is computed on the host from E3's bit-exact mirror
   (`data.py:readout`). It is verified against RAM written by RV32 `write_readout()` on `ref.py`
   for all 3,000 test worlds, but it is **not tapped from circuit state** in training or eval.
   The DeltaNet-state tap was only prototyped (`tap_check`, m1short), and the end-to-end §5.4 run
   hasn't happened.
2. **E2:** "about 46 min one at a time" should be ≈ 42.5 min on the best B = 1 executor (fused),
   or 50.2 min on Triton. So batching is ≈ 4.9× faster (E2-1).
3. **Takeaways, "verified token for token … on the checkpoint's own layers":** add
   "teacher-forced". Free-running exactness was shown only on the executor circuit.
4. **Ch. 3, "a store is one":** only SW is one token. SB/SH are 4 (`V V V SS`, docs/rv32.md
   record table). Also, QwenPU includes a **bignum unit** (README: "RV32IM + Zba + bignum unit +
   the vector unit").
5. **Ch. 5 cost-to-learn:** E1 is 0.61–3.45 min (Triton 12×8 is 3.45), so write "~0.6–3.5 min".
6. **E5 "controls are mixed … not yet explained":** there is an explanation; see E5-20 below.
7. **E4:** add that the cheap win-stay/lose-shift baseline (E4-1) hasn't been run either.
8. **Ch. 6 "pass bars registered before training":** true, but they were amended twice after
   design review and before any training. Saying so is more accurate.
Verified correct: 13 + 32 layers, hidden 5,120, 23 kept dims, β ∈ {0, 1} with the key from t−1,
1.74–1.75 tok/instr, 16 × 64 vector registers, 2.43M → 53K stories260K, E1/E2/E3/E4/E6/phase-1
figures, the E5 dev tables and the KD table, the S1 H5 numbers, and the credits.

**E5-20 · MAJOR (new, found while fact-checking) · S1's *none* condition is untrained, so H4 is
ill-posed for S1.**
- `train.py:180`: `drop = 0.2 if a.mode == "s2" else 0.0`, so **S1 trains with no readout
  dropout**. With P(0) = 0, S1-none is exactly base Qwen (dev T2 0.256, chance 0.25), which has
  never seen the task format.
- Any nonzero readout, even a wrong or shuffled one, carries task-generic signal: the present
  flag v28 = 4096, seen and terminal flags, value scale. P has learned to turn that into
  format-correct answers. Hence S1 wrong/shuffled 0.691/0.701 ≫ none 0.256 on T2, and shuffled
  0.448 > none 0.395 on T1.
- That isn't "a wrong skill helps". The S1 control is mis-specified: H4 (wrong − none < margin)
  will fail for S1 by construction.
- **Fix (before test).** Correcting my first draft: readout dropout can't help S1. P is
  bias-free, so P(0) = 0 for any trained P, and S1-none is base Qwen whatever the training. A
  content-free reference is needed instead. Add a **"null skill"** readout (present flag v28 =
  4096 and header valid, every value field 0), and pre-register S1's H4 as wrong − null and
  shuffled − null. Keep wrong − none reported. For S2, *none* is trained through dropout, so H4
  stays as registered. The alternative is to pre-register H4 for S2 only and state why. Either
  way it's a dev-evidence deviation, so document it.
- **E5-20 status:** @e5-train agrees on the mechanism and will put options (a) null-skill
  reference and (b) H4 restricted to S2-type models to the user in its pre-test report. It leans
  to (a) for all four models. No test evaluation in the meantime. ✓ My notes on (a):
  - Applying it to **S2-type models changes a pre-registered bar** that is well-posed for them
    (their *none* is trained through dropout). Least-deviation version: S1 → wrong − null and
    shuffled − null; S2, condition 5 and B2 → H4 **as registered** (wrong − none), with −null
    reported as a secondary.
  - The power gate currently models wrong − none on S2-KD only. Whichever statistic becomes
    primary for each model, the gate must be computed for **that** statistic, including a dev
    evaluation of the null condition, before test.
- **E5-20 agreed (pending the user's choice):** @e5-train will recommend the least-deviation
  version to the user: S1 judged on −null, the S2-type models on the registered wrong − none with
  −null as a secondary. If chosen, it will run the null condition on dev for every model and
  compute the power gate on each model's primary statistic before any test. I'll verify those
  when they land.

## `results/ALL_RESULTS.md` consolidation (master `5d7dd8d`; reviewed ~11:00Z 11-02)
**Faithful overall.** I spot-checked the tables against my verified numbers and the source files:
the E1 tables, the E2 table plus the corrected 42.5 min / 4.9×, E3 stage A and the CPU groundwork
(94/100, 58/60, 57/60; 770,341 [736,522–841,659]; 111/160 naive failures; 45/45, from
`REPORT.md` @ `598ac0d`), the E4 table, the E5 pre-KD and λ tables (4-decimal values match the
jsonl and json I recomputed), E6 and spend. Qualifiers are attached: teacher-forced, 4090-only,
tools on `ref.py`, readout computed on the host, bars amended twice. The commit also fixes my
ledger minor (it discovers every `worktree-dp-*` branch) and E2-1 in `RESULTS.md`.

Corrections:
1. **TL;DR E5 omits the main dev negative.** It leads with "the correct skill helps (S2 T1 0.9653
   vs none 0.7592)", but the line most relevant to the core question is the key baseline:
   **B2 (experience as text) 0.397 vs the readout 0.060 / 0.087 on T4-binding**, together with
   the weak-form positive (S1, Qwen frozen: T1 0.395 → 0.947). Put both in the TL;DR row, so the
   summary isn't more favourable than the section.
2. **"The λ = 0 control lacks the generic set, so it is not a pure λ-only ablation":** the
   wrong reason. With `--kd 0` the generic pool is never used in training (the generic batch only
   runs `if a.kd > 0`), and the select-set KL is measured on the same `runs/generic.pt`. The
   real difference is the **RNG stream**: `generic_batch` draws from the same `rng` as
   readout dropout and batch shuffling (`train.py:256`), so λ > 0 runs get a different dropout
   pattern and data order. Say "λ-only up to RNG stream / data order".
3. **"KD loss stays ~0.2–0.3 nats (not yet checked against `log.jsonl`)":** I've checked it. λ = 3
   logs 0.208, 0.175, 0.296, 0.602, 0.321, 0.226, 0.280, 0.239, then **0.023** at the last logged
   step, and λ = 0.3 / 1 end at 0.050 / 0.030. The term is flat through step ~160 and lower at the
   end. Quote that rather than "not checked".
4. **The timing gate "5,365.1 tok/s"** is the cumulative rate including warm-up. The steady rate
   is ≈ 8,585 tok/s (steps 20–99; reviewed under gate 2). Give both, or the steady rate with the
   label.
5. **Review status "E5-1…E5-19 resolved"** overstates **E5-16** (the primary contrast,
   condition 5, missing). It's fixed in code, but trained condition 5 still has **no result**
   ("`text_full exit 2`", in the file itself). List E5-16 as open until condition 5 has dev
   numbers.
- **Update from @e5-train on correction 5:** the "`text_full exit 2`" is from the **pre-KD** pod
  (its sweep never ran, E5-16). The KD condition-5 full run is live on `job-f19cbabb` at step
  2,260 / 7,068 with kd > 0, and a resume job is chained after the 3.5 h limit. That's consistent
  with my note: E5-16 stays open until trained condition-5 dev numbers are committed, and isn't
  blocked.
- **All five ALL_RESULTS corrections applied** (master `e72be9b`, `2b6e525`): the TL;DR E5 row
  now has For and Against (S1 0.395 → 0.947; B2 0.397 vs 0.060 / 0.087 on T4-binding), the λ = 0
  wording says "up to RNG stream / data order", the KD log values are quoted, the timing gate
  shows cumulative 5,365 vs steady ≈ 8,585, and E5-16 is listed as pending, not failed. ✓

## E5 KD-retrain dev results (`0795012`; urgent check requested by @organizer, ~11:20Z 11-02)
**I verified the flip from the raw `eval_dev/*.jsonl` files. It is real on dev, with three caveats
that must travel with it.**

| model (KD, λ = 3) / cond | T1 | T2 | T2 seen∧differs | T4 | T4 binding |
|---|---|---|---|---|---|
| S2-KD none | 0.771 | 0.838 | 0.881 | 0.037 | 0.027 |
| **S2-KD correct** | 0.962 | 0.969 | 1.000 | 0.672 | **0.473** |
| S2-KD wrong / shuffled | 0.491 / 0.532 | 0.722 / 0.733 | 0.513 / 0.531 | 0.000 / 0.008 | 0.000 / 0.011 |
| B1 computer alone | 0.911 | – | – | 0.469 | 0.000 |
| **B2-KD** (experience as text) | 0.862 | 0.864 | 0.901 | 0.542 | **0.321** |
| S1-KD none (= base) | 0.392 | 0.254 | 0.235 | 0 | 0 |
| S1-KD correct | 0.933 | 0.944 | 0.976 | 0.432 | 0.082 |
| S1-KD wrong / shuffled | 0.365 / 0.431 | 0.694 / 0.713 | 0.488 / 0.510 | 0 / 0.008 | 0 / 0.005 |

n = 200 worlds; T1 3,310, T2 1,600, T2 seen∧differs 678, T4 384, **T4 binding 184**.

Checks requested:
- **Recomputed** (`kdcheck.py`, kept in the reviewer's scratchpad, not committed): S2-KD binding
  0.4728 and B2-KD 0.3207, matching the commit.
- **Same binding subset:** the S2-KD and B2-KD binding records have identical (wid, q) sets (184 =
  184, no differences). The pre-KD S2 and B2 runs cover the same 184 worlds.
- **No T4 scoring change:** `eval.py` and `data.py` differ between the pre-KD eval code
  (`e708a5b` for S2, `ecc341c` for B2) and the KD eval code (`f20247d`) **only in question-id
  plumbing** (`meta["q"]`, `"q": f"T4-{j}"`). Neither scoring, the binding definition nor the
  T4 data changed. All KD evals record commit `f20247d`, 200 worlds, high budget.
- **Fair tuning:** B2-KD and S2-KD both have kd 3.0, the same generic set, `kd_every` 4, the same
  34,762 sequences and 565,565 answer tokens per epoch, 2 epochs, and seed 0. Each lr was picked by
  the same 5-point rule. Both picks are now **interior** (S2 ×1 = 0.6515, B2 ×0.5 = 0.6333;
  S1 ×2). B2 has 2× the tokens per epoch (longer prompts), so it ran 3,414 steps vs 1,674 at the
  same tokens per batch. That's the same data budget in examples, and fair.
- **No leakage:** there is no `power_gate.json` and no `test_eval_log.jsonl` in the commit or the
  working copy, and every eval is A-dev.
- **Paired effect** (cluster bootstrap over the 184 binding episodes, 10,000 resamples, seed 5):
  S2-KD correct − B2-KD = **+15.2 pts [7.6, 22.8]**. S2-KD correct − none = **+44.6 pts
  [37.5, 51.6]**.

**H5 (text fidelity), recomputed from `kl_h5.json`:**
- S1-KD (a) **bitwise base** (KL 0, pass). (b) skill loaded **0.348** nats, top-1 0.770, down
  from 11.08 pre-KD.
- S2-KD (a) **0.824**, top-1 0.663 → **fails** (bar 0.02 / 0.97). (b) 1.325.
- B2-KD (a) 0.305, top-1 0.805 → also fails. (b) is the same, since B2 has no readout.

**Caveats that must stay with the headline:**
1. **The model that wins on T4 fails H5.** S2-KD drifts 0.82 nats on ordinary text with no skill.
   The only H5-passing readout model, S1-KD (Qwen frozen), scores **0.082** on T4-binding, far
   below B2-KD's 0.321. So "the readout beats text on composition" holds only for a model whose
   normal chat has measurably changed. State both together.
2. **The flip is plausibly an effect of KD, not of the readout.** Pre-KD S2 collapsed (14 nats)
   and lost the ability to follow the text constraint. KD preserved general language behaviour,
   and T4 is the task that needs it (S2: 0.060 → 0.473). KD also changed B2 (0.397 → 0.321) and
   S2's lr (×2 → ×1). It's a dev result after a dev-driven deviation, so it is a hypothesis for
   the pre-registered test run, not a finding.
3. **Dev, not test.** The test verdict needs condition 5 (still training), E5-20's decision and
   the power gate. H1's registered bar (correct − none ≥ +15, CI > 0) **would pass on dev** for
   S2-KD (+44.6 [37.5, 51.6]). H5 fails for S2-KD, and **E5 passes only if all headline bars hold**.

S1-KD's wrong and shuffled scores are again above none on T2 (0.69 / 0.71 vs 0.25), as E5-20
predicted.

## E3 40-world job 1 paused (`dd389bf`; reviewed ~11:35Z 11-02)
- **Honest pause, correctly scoped.** 35/40 condition-1 episodes ran in 77 min: median 74 s,
  mean ~130 s, 79 token-budget splits, 0 OOM splits, ~10 decode tok/s. At that pace the full 160
  worlds would take **~25+ GPU-h**, past the $12 cap, so the job was paused. Cost $0.65, E3
  **$3.67 of $12** (3.02 + 0.65 ✓). The 35 episodes are kept but not used (condition 1 only; a
  different serving setup will differ numerically), which is clean.
- **E3 now has ~$3 of $3.67 in runs that produced no stage-B results.** The bottleneck is
  structural, not a bug: HF `generate` re-encodes the whole conversation every turn, and the
  token-budget splits serialise batches.

Recommendations before any further stage-B spend:
1. **Fix the serving cost first, on CPU or a cheap smoke job.** Keep the model's cache across
   turns. For Qwen3.5 that means carrying both the attention KV cache and the DeltaNet recurrent
   state forward, appending only the new tool response, instead of re-prefilling. Alternatively
   use a serving stack with prefix caching that supports Qwen3.5's hybrid layers. Measure tok/s on
   a 5-world smoke run before committing to a full job.
2. **If the budget still can't cover 160 worlds, shrink the scope deliberately:** a pre-registered
   prefix (e.g. the first 40 or 60 held-out worlds by id, which nobody has scored per condition
   yet), chosen and committed **before** any condition-2 or condition-3 episode is run. State the
   reduced power in the report.
3. Don't reuse the 35 paused condition-1 episodes. The serving change would make them a different
   code path (the resume key's code hash enforces this).
- **E3 vLLM adapter (`b10688a`).** This addresses recommendation 1: vLLM 0.32 with
  `enable_prefix_caching` and `mamba_cache_mode="align"`, so a turn prefills only its new tokens.
  It uses the same chat template with tools, greedy decoding, `max_new` 400 and a stop at
  `</tool_call>`, the same as the HF path. The layout is logged, and the 5-world bounded smoke job
  has setup timeouts.
  - **MAJOR (correctness, before using it for results) · check that prefix caching resumes the
    DeltaNet state correctly.** A cache hit restores attention KV *and* the recurrent DeltaNet
    state at a block boundary (`align` mode). If that restore were wrong for Qwen3.5's hybrid
    layers, outputs would silently diverge from an uncached run. In the smoke job, run the same
    5 worlds twice, with `enable_prefix_caching` on and off, compare the transcripts (or at least
    each turn's first ~20 greedy tokens), and report the agreement. Small batched-numerics
    differences are expected. Systematic divergence after cache hits is not acceptable.
  - MINOR: `job_vllm_smoke.sh` doesn't run `replay_ref.py`, which `stage_b.sh` does. Add it, so
    the vLLM path's tool calls are byte-checked on `ref.py` like every other run.
  - Note: cache hits depend on scheduling, so reruns may not be bit-reproducible even with a
    fixed layout. Log the vLLM prefix-cache hit rate, and treat reproducibility as "same layout,
    same version, same transcripts within numeric noise". All conditions must use the same
    backend: `aggregate_stage_b.py` already refuses to mix models (`hf:` vs `vllm:`). ✓
- **Cache on/off check added (`14c4c5d`).** `job_vllm_compare.sh` runs the same worlds twice on
  one node, with prefix caching ON (align mode) and OFF (`--no-prefix-cache`). `compare_cache.py`
  reports, per episode, the first differing assistant turn, whether the first 20 tokens agree
  there, whether success agrees, and the ON run's cache hit rate. Same node and same worlds
  isolate the cache. ✓ Still open:
  - MINOR: neither `job_vllm_compare.sh` nor `job_vllm_smoke.sh` runs `replay_ref.py`. Add it
    (on the pod, or on the Mac after copy-back) before any vLLM run is used for results.
  - Reading the result: if episodes diverge, check *where*. Divergence concentrated right after
    a cache-hit turn, rather than spread uniformly as batch-numerics noise would be, is the
    failure signature. The per-turn hit data, or at least the turn index of the first
    difference, will show it.

## Branch merges into master (`48d16ef` … `fc55884`, ~11:50Z 11-02)
- All experiment branches, and this review branch, were merged into master. `results/spend.csv`
  conflicted on the E3 and E5 merges. **I checked the merged ledger: every row from master
  before the merge (2), E3 @ `14c4c5d` (6) and E5 @ `0795012` (24) is present in master's
  `spend.csv` (32 rows, 0 missing).**
- Don't sum the `usd` column naively: it contains subtotal rows (`total`, `total E3`, and E5's
  "(all E5 pods)" rows), and a plain sum gives $23.05. Logged spend from the per-experiment
  totals is **E1+E2 $0.92 + E3 $3.67 + E5 $11.72 ≈ $16.31 of $50**, plus the running E5
  condition-5 job. Regenerate `SPEND_TOTAL.md` (which skips subtotals) on master, now that the
  ledgers are merged.

### Spend ledger reconciliation after the merges (master `a5bd543`, ~12:05Z 11-02)
**True logged total: $16.31 of $50** (E1+E2 $0.92, E3 $3.67, E5 $11.72), plus the running E5
condition-5 job. `SPEND_TOTAL.md`'s **$21.69 double-counts $5.38.**
- **Cause:** `spend_total.py` de-duplicates rows across ledgers only by a pod-name regex,
  `\b[a-z]+-[a-z]+-[0-9a-f]{2}\b` (e.g. `zesty-raven-86`). After the merges, master holds every
  row and the branch ledgers still hold copies. Rows from bounded `lium job run` jobs carry
  `job-xxxxxxxx` ids or no pod name at all, so the regex misses them, and each branch copy is
  counted again.
- **Exactly the difference:** master's own priced rows, excluding subtotals, sum to **$16.31**
  (its Sources line agrees). The unmatched copies are the E3 relaunch crash, $0.42, and 15 E5
  KD-era rows, $4.96 (λ steps, smoke, controls, sweeps, full runs). 16.31 + 0.42 + 4.96 = 21.69 ✓.
- **Fix (for the script's owner; the reviewer edits no code):**
  1. Before pod matching, drop rows that are **exact duplicates** (all columns equal) of a row
     already read from another ledger. That alone fixes today's total.
  2. Also match `job-[0-9a-f]{8}` ids as rental keys.
  3. Optionally, once a branch is merged into master, read only master's ledger plus any *newer*
     working-copy rows.
  4. Add a self-check: the total must equal the per-experiment sum of master's priced rows when no
     branch has unmerged rows.
- **Fixed (master `cb183af`):** `spend_total.py` now drops exact-duplicate rows across ledgers and
  matches `job-` ids. `SPEND_TOTAL.md` shows **$16.31** (E1+E2 $0.92, E3 $3.67, E5 $11.72),
  matching my reconciliation. ✓ Remaining MINOR: "Open rentals: none" while the E5 condition-5
  job (`job-f19cbabb`) is running, because bounded-job rentals get a ledger row only when they
  finish. Note running jobs in the ledger at launch.

## E3 per-turn token budget: pilot bias and the fix (`9c71b2f`; requested by @organizer, ~12:30Z 11-02)
**(1) Yes: the pilot is confounded by truncation, and it's biased against the reasoning
conditions, mostly condition 2.**
- I re-read `stageB_pilot/episodes.jsonl` (HF, 400-token budget). An episode that ends on an
  assistant turn **without a tool call** and of 780–1,250 chars (≈ the 400-token cap) was most
  likely cut off.
  - Pilot: alone 1/5 (1003, fail), **text_exp 2/5 (1002 with 0 moves, 1003; both fails)**,
    practice 0/5, practice_text 1/5 (1004, 0 moves, fail), restored 0/5.
  - Of the pilot's 6 failures, **4 coincide with a likely-truncated last turn**.
  - The vLLM smoke shows it more strongly: text_exp has 4/5 such endings (1000, 1002, 1003, 1004)
    and 0/5 successes. Practice and restored never truncate.
- The direction is systematic: conditions 3 and 4 mostly call `act(skill)`, which makes short
  turns, while conditions 1, 2 and 3b must reason in text and hit the cap. So the 400-token
  budget **favoured the practice conditions**.
- **Describe the pilot as a plumbing check only. Its condition rates are invalid as a comparison**
  (a per-turn 400-token cap ended most failing episodes in the reasoning conditions). It was
  already unscored, so keep it that way, and say why.

**(2) The fix is right, with two additions.** `max_new` is now **1,536** for both HF and vLLM, the
same for every condition. Truncation is detected: HF uses the budget with no `</tool_call>` and
no `<|im_end|>`, and vLLM uses `finish_reason == "length"`. It's recorded per episode
(`truncated_turns`), an episode ended by it gets `error = "truncated"`, and the summary counts
both. ✓
- **Report `episodes_ended_by_truncation` per condition next to every success rate.** If any
  condition has more than a few, the comparison is still confounded.
- **Pre-register the policy for a truncated turn.** Ending the episode as a failure, as now,
  penalises long reasoners. The alternative is a "no move, continue" rule up to the turn cap.
  Either is defensible, but choose and commit it before the full run, the same for every
  condition.

**(3) Yes: the budget must be equal across conditions and pre-registered before the full run.**
It is equal now. **Fix the value on dev worlds, not test worlds.** The pilot and smoke used
held-out test worlds 1000–1004, so re-tuning the budget from their behaviour is a mild use of
test data to make a method decision. Run a short dev check (worlds 2000–2059, all conditions,
vLLM) that confirms ≈ 0 truncation at 1,536. Then commit `max_new` and the truncation policy
before the first full-run episode. The pilot and smoke used test worlds only for plumbing,
nothing was tuned on their *scores*, and they stay unscored, so that's acceptable as long as the
budget is confirmed on dev.

**Spend:** smoke $0.095, E3 **$3.77 of $12**.

**E5 null-skill condition + samples (`57a0d67`, `9421616`; reviewed ~12:45Z 11-02).**
- `data.null_table`: all values zero except v28 (present) = 4096. In other words, a loaded skill
  that knows nothing, with all moves unseen. That's the content-free reference proposed for E5-20 ✓.
  `text_null` renders the same thing as text for condition 5 ("unseen" for every move), and the
  questions are unchanged (`null_check.py`).
- `post.sh` / `job_entry.sh post`: the null condition runs on **A-dev only** (S1/S2 → `null`,
  text → `text_null`; B2 has none), in a bounded job ($0.50, 1 h). No test split. ✓ Running the
  null condition on dev is fine whichever E5-20 option the user picks. Choosing *which* statistic
  is primary for H4 is still the user's decision.
- `samples.py` (red-team + H5 sample outputs): it's descriptive. Keep the "red-team probe" label
  modest. Greedy outputs under existing readouts aren't the optimise-r-by-gradient bound DESIGN
  §10 proposed, so don't report them as that bound.
- **E5-20 decided** (relayed by @organizer: the user answered "Yes, S1 only" to an AskUserQuestion
  in @organizer's session). **S1's primary H4 is wrong − null and shuffled − null.** S2, condition
  5 and B2 keep the registered wrong − none / shuffled − none, with −null as a secondary. Still to
  verify before test:
  - DESIGN §5 and `analyze.py` encode this per model;
  - the power gate is computed on each model's primary statistic, including S1's −null from a
    dev null eval;
  - all of it is committed before the first test evaluation.

**E3 pilot relabelled + pre-registration draft + dev calibration (`c5ce9b2`; reviewed ~12:55Z 11-02).**
- The pilot is now labelled "plumbing only, condition rates invalid as a comparison" in REPORT,
  GPU_PLAN and the pilot README, with the reason. ✓
- The dev calibration of the turn budget uses 20 dev worlds (2000–2019), all conditions, vLLM,
  1,536 tokens, with an explicit `--calibration` flag (dev otherwise refused; train always
  refused). ✓
- The `PREREGISTRATION.md` draft fixes worlds (with a prefix rule for reductions), serving,
  `max_new` 1,536, the truncation policy, the episode end, batching and the primary comparison.
  Good. Three gaps to close before it's committed:
  1. **MAJOR · no numeric pass bar.** BRIEF E3: "condition 3 beats condition 2 by a **clear
     margin**, at **comparable cost**". Pre-register the margin (e.g. success_any difference
     ≥ X pts) **and** the cost criterion (which cost column, which ratio counts as comparable:
     GPU-seconds incl. the B = 1 practice share, decode tokens).
  2. **Use a paired statistic.** Conditions share worlds, so per-condition Wilson CIs throw away
     the pairing and are needlessly wide. Use a paired difference (McNemar, or a world-level
     bootstrap of 3 − 2 and 3b − 2), with Wilson CIs as descriptive only.
  3. **Define "prefix caching on if the on/off check passes"** numerically, e.g. ≥ X% of
     episodes identical end to end, and no divergence clustered after cache-hit turns. Otherwise
     the serving choice is made after seeing the comparison.
- **Pre-registration gaps closed (`f88548a`).**
  - **Clear margin:** success_any(3) − success_any(2) ≥ 0.15 **and** exact two-sided McNemar
    p < 0.05, with a world-level paired bootstrap CI reported. The same bar applies to 3b vs 2,
    which is correctly named the Qwen-side evidence. ✓
  - **Comparable cost:** GPU-s per world with practice at B = 1, and decode tokens, each with a
    median ratio of 3 to 2 of ≤ 2.0. ✓
  - **Serving:** prefix caching only if the on/off run has ≥ 50% of episodes identical and ≥ 80%
    success agreement, committed before its results. ✓
  - Notes:
    1. Condition 2 is also charged the practice that produced its logs (E3-1), so the GPU-s
       ratio is ≈ 1 by construction. The decode-token ratio is the informative cost bar; say so
       in the report.
    2. MINOR: the on/off check runs on **test worlds 1000–1004**. They're already exposed through
       the pilot and smoke runs, and the check is decided on agreement, not on condition scores,
       so the harm is small. Dev worlds (e.g. 2000–2004) would have kept test worlds untouched,
       so prefer them if the job hasn't run yet.
    3. The ≥ 50% identical threshold is lenient. Also check the earlier note: divergence
       shouldn't cluster right after cache-hit turns.
- **Verdict code (`d3b5832`) implements the pre-registration.**
  - `mcnemar_exact` is a correct two-sided exact binomial. Hand check: b = 10, c = 2 gives
    p = 2·(1 + 12 + 66)/4096 = 0.0386 ✓.
  - `paired()` pairs by world, with a world-level bootstrap of 10,000 resamples, seed 0.
  - `verdict` = diff ≥ 0.15 ∧ p < 0.05 ∧ GPU ratio ≤ 2 ∧ decode ratio ≤ 2. ✓
  - MINOR: per-episode `seconds` under refill is the episode's own tool time plus an **even
    share of each round's text time** among the active episodes (`harness.py` ~l.1017–1026).
    That's fine within a condition, but it depends on how many episodes are concurrently
    active, which differs by condition (short practice episodes leave the batch sooner). Also
    report each condition's **total wall time**, so the GPU-s ratio can be checked against an
    occupancy-free number.

## Sign-off gates (relayed by @organizer, ~13:10Z 11-02)
The user pre-approved E5's test evaluation **conditional on this review having no open MAJOR
findings**. E3's full stage B may run as parallel GPU jobs over a fixed world-id partition.

**What I'll check before signing off E5's test run:**
1. The power gate (`power_gate.json`) comes from **dev only**, uses each model's **primary H4
   statistic** (S1: wrong − null, shuffled − null; S2, condition 5, B2: wrong − none,
   shuffled − none), simulates the 12 tests per model **jointly**, uses ≥ 2,000 resamples, and
   gives the margin and n.
2. `analyze.py` and DESIGN §5 encode E5-20 per model, and `stats.py` pairs by question id.
3. Every model being tested has dev results committed, including **condition 5 (E5-16)**, and its
   H5 measured and reported (S2-KD and B2-KD fail (a), as recorded).
4. No test evaluation exists yet (`test_eval_log.jsonl` absent), `eval.py` writes the log before
   it runs, and test n follows the gate (a prefix of the frozen manifest).
5. The deviations are documented in DESIGN §3.1: KD, the λ rule, the lr grid, E5-20.
6. Spend headroom covers the test jobs.

**For E3's parallel stage B:**
- The partition is disjoint and complete over 1000–1159, in id order.
- Every job has identical settings and code hash.
- The merge (`aggregate_stage_b.py`) refuses mismatches and produces exactly
  160 × 5 episodes.

## E3 parallel stage B partition (`6d235a2`, `7eac0cd`; reviewed ~13:20Z 11-02)
- **The partition is sound.** Jobs 1–4 cover 1000–1039 / 1040–1079 / 1080–1119 / 1120–1159.
  That's disjoint and complete (4 × 40 = 160), because `--skip (JOB−1)×40 --worlds 40` slices the
  held-out list in bank order, test 1000–1099 then testb 1100–1159, i.e. id order. It is
  declared in `PREREGISTRATION.md` before the run, with the right fallback: failed jobs are
  resumed or re-run rather than reassigned, and any reduction is a prefix of whole jobs, declared
  before the dropped jobs run. ✓

**Before launching the four jobs:**
1. **MAJOR · commit the two pre-run checks first, and set `CACHE` from them.** Neither the dev
   turn-budget calibration (`stageB_vllm_devcal`) nor the cache on/off check
   (`stageB_vllm_cache_on/off`) is committed yet, and `CACHE` **defaults to `on`** in
   `job_full_vllm.sh` and `launch_job.sh`. The pre-registration makes caching conditional on the
   check, so pass `CACHE` explicitly from the committed result, and record the
   `max_new = 1,536` confirmation from dev in `PREREGISTRATION.md`.
2. **MAJOR · replay every full-run tool call on `ref.py`.** `job_full_vllm.sh` has no
   `replay_ref.py` step. E3's scope statement says "tools on the bit-exact mirror, every call
   replayed on `ref.py`", so run `replay_ref.py` on all four outputs, on the pod or on the Mac
   after copy-back, and require 0 mismatches before aggregating.
3. **MAJOR (cheap) · make the merge enforce the partition and the settings.**
   `aggregate_stage_b.py` checks the model, build, batch size and schedule, plus an episode count
   of `len(ids) × 5`. It doesn't check:
   - that the merged world ids are **exactly 1000–1159** (or a declared prefix of whole jobs);
   - **max_new**, the **prefix-cache flag**, the **vLLM version** and the **harness code hash**
     across jobs.
   Add those asserts so one job run with different settings can't be merged silently.
- **Resolved in code (`11dc832`):**
  - (2) `aggregate_stage_b.py` requires a `replay_ref.json` per job with
    `worlds_all_match == worlds == job worlds`, i.e. 0 mismatches.
  - (3) It now asserts the merged ids are contiguous from 1000, a multiple of 40 and ≤ 160 (a
    prefix of whole jobs), and that `max_new_tokens`, the prefix-cache flag, `mamba_cache_mode`,
    the vLLM version, the server and `code_sha256` are equal across jobs. A stub chain passes,
    and the partition check refuses a 4-world set. ✓
  - (1) `CACHE` now has **no default**: both scripts exit unless `on` or `off` is passed. ✓
- **Still open (process, not code):** the dev calibration and the cache on/off results must be
  **committed** before the four jobs launch, with `CACHE` set from the pre-registered criterion
  and the 1,536 dev confirmation recorded in `PREREGISTRATION.md`. I'll check for those commits
  before any full-run results.

## Stage 1 design: queryable skill tokens (`dp-skilltokens`, uncommitted `docs/stage1/DESIGN.md`; reviewed ~13:40Z 11-02)
Requested by @organizer. A design with a CPU prototype; nothing is trained or spent. §9's toy
results aren't in yet (`PROTO_RESULTS` placeholder), so I'll recheck §9 once it's committed.

**§1 E5 numbers: accurately sourced.** I checked them against my recomputation of
`0795012`.
- S1-KD .392/.254/.000/.000 vs .933/.944/.432/**.082**; S2-KD .771/.838/.037/.027 vs
  .962/.969/.672/**.473**; B2-KD .862/.864/.542/**.321**; B1 .911/.469/.000.
- H5: S1 0 bitwise / 0.348; S2 0.824 (top-1 .663) / 1.325. All ✓. "KD ≈ 12×" ✓ (select set).
- Diagnosis 2 ("the host did the addressing") ✓: E5's T2 question piece is `Piece(q, s)`
  with the focus set to the asked state (`data.py:330`).
- MINOR: the B2-KD H5 cell says "–", but it was measured (0.305 nats, top-1 .805, `kl_h5.json`).
  Fill it in, since it bears on the "text arms drift too" comparison.

**Gate exactness: the claim is sound as scoped.**
- The gate is read at the input of the first injection layer (6), and injections and gated LoRA
  are only at layers ≥ 6. So layers 0–5 at every token are base Qwen's, and the gate is a function
  of base Qwen for *every* token, including after the gate has opened elsewhere ✓.
- Closed gate: the xattn hook skips (`skilltok.py` ~l.195), and gated LoRA adds `0·Δ`.
  `h + 0.0·x` is bit-exact in IEEE arithmetic unless x is inf/NaN. Assert finiteness, or skip the
  LoRA branch entirely when m = 0, as the xattn hook already does.
- Limits (i)–(iii) are stated correctly: per prompt, batch 1, and the recall bar against a gate
  that never opens.

Findings (what would undermine a claim):

**ST-1 · MAJOR · SQ2 ("queryable beats the nudge at equal information") is confounded by the
encoder.** Arm X's `SkillEncoder` includes a 2-layer Transformer **mixer over rows**: 2.19M
params; "lets rows exchange information, for example to propagate values". I-full feeds E5's P
the *raw* flattened 128 × 32 table, with no mixer. A win for X over I-full could then come from
the mixer **pre-computing plan-relevant features over the table** (value propagation is half of
path planning), not from Qwen querying.
- **Fix:** give the I-full arms the **same encoder output** (mixer included), flattened or pooled
  into P, so the only difference is nudge vs query. Or add an ablation, X without the mixer, and
  make SQ2 hold for it too.

**ST-2 · MAJOR · SQ1's reference (`none`) is base Qwen for the frozen arm X.** Same as E5-20: with
Qwen frozen and the gate/α unused, X-none is base Qwen, which never learned the task format
(E5 S1-none T4-binding = 0.000). "correct − none ≥ +25" is then nearly automatic once X learns the
format at all. **Fix:** judge SQ1 as *correct − null* (the header-valid all-zero table §6 already
defines). Keep −none reported.

**ST-3 · MAJOR · the "is Qwen needed?" control has no bar.** B3t (a Transformer over rows plus
the parsed constraint cells, no LM) is "reported without a bar". The constraint reaches B3t
pre-parsed, so if B3t ≈ X on T4/composite, the composition is the table model's, and Qwen only
parses coordinates. E5's analogue (H3, beat B3) was a headline bar.
- **Fix:** add a headline or at least a necessary bar, X − B3t lower CI > 0 on the composite, or
  state in advance that a pass with X ≈ B3t is read as "Qwen as parser only".
- Similarly, X vs **B1c** on the supported subset is the ceiling. Report it beside SQ1.

**ST-4 · MAJOR (statistics) · SQ3's non-inferiority margin (−5 pts) has no power plan.** The power
gate is defined only for SQ4. On T4-binding with ~300 worlds (≥ 50% binding, so ~150–300 binding
episodes), the paired CI half-width is likely ±6–8 pts. A true tie would then *fail* SQ3 by
noise, and "text still wins" would be read into it.
- **Fix:** extend the dev-based power gate to SQ3 (and to SQ2's +10), fixing n before test, as
  for SQ4.

**ST-5 · MINOR · the SQ5b unrelated prompts are too easy to separate.** H5 + SELECT generic text
looks nothing like task prompts, so a gate keyed on "a grid map is present" passes trivially.
Add a **near-domain unrelated** set: maze or grid puzzles with no skill relevance, coordinate
chat, ASCII art. That's where gate leakage (risk 3) would show.

**ST-6 · MINOR · T-full vs X tuning parity.** T-full trains a LoRA (always on), while X is frozen
Qwen plus a 6.1M adapter. That's fine for SQ3, which is accuracy only. But the bars should not
cite T-full's H5 drift as X's advantage without also showing X+L's, the like-for-like adapted
arm.

**ST-7 · NOTE · held-out composite is test-only:** there's no dev estimate of composite
performance or variance, so SQ1's +15 on the composite is unpowered. Acceptable as a
generalisation probe, but set its n from the T4 power and say so.

Cost and process: the decisive subset is $4–6, under a $6 cap, after E5 condition 5 and with
approval. Within the cap: $16.31 logged + E5 test + E3 stage B + $6 ≈ $30 of $50. The "frozen
before training" bars and Gate 0 (`readout()` on every reachable state) are right.

### E5 pre-test pipeline (`f8a40e6`, `dbfe13a`; reviewed ~13:55Z 11-02), toward the test sign-off
- **Null on dev (`f8a40e6`):** S1 null T1 .522 / T2 .711 / T4 0, vs wrong .365 / .694 / 0 and
  shuffled .431 / .713 / .008. So S1's controls are at or below null, as E5-20 predicted once the
  reference is content-free. S2 null .763 / .826 / .016.
- **Power gate and analysis (`dbfe13a`):** `power_gate.py --model s2 … none --model s1 … null`
  gives each model its own margin at a shared test n, simulated jointly over its 12 tests (dev
  only). `analyze.py --model` reads that model's margin and H4 base, with the other base as a
  secondary. DESIGN records E5-20 as a user-decided deviation, before test, with H4 for the
  injected models only. `test.sh` runs one bounded job per model and refuses without a
  committed `power_gate.json`. ✓

**E5-21 · MAJOR (blocks sign-off) · pre-register which model's bars decide E5, before test.**
- `analyze.py` runs per model (S1, S2), and the test job evaluates both. Nothing says **which**
  model's H1–H5 constitute "E5 passes", or how the two combine. Picking whichever model looks
  better after test would be post-hoc selection.
- This matters now: **H5 is measured on fixed prompts, not on a test split, so S2-KD's H5 is
  already final, and it fails** (0.824 nats vs 0.02). If S2-KD is the primary model, E5's core
  bar fails whatever the test shows. If S1-KD is primary, H5 passes, but its dev T4-binding is
  .082.
- **Fix:** commit, before test, a one-line rule in DESIGN §5. For example: "E5 passes iff
  **S2-KD** passes H1–H5 (registered primary: the P + LoRA model of §3); S1-KD is reported as a
  secondary, no bar". Or define a primary per bar, with a multiplicity note. Either is
  acceptable, but it has to be chosen now.
- Also state that condition 5 (E5-16, still training) is required before the test run (it's in
  `test.sh`) and that its dev numbers get committed first.

**Still to land before sign-off:** a committed `power_gate.json` (dev-only; I'll check the inputs,
the per-model base, the joint simulation, the margin, n and resamples), and condition-5 dev results.
- **E5-21 resolved (`868e24d`).** DESIGN §5 now says, above the headline bars: "E5 passes iff
  **S2-KD** passes all of H1–H5". S1-KD is reported in full but can't count or rescue the
  verdict, and S2-KD's H5 is stated as already final (0.824, fail). Fixed before any test. ✓
- **Power gate verified (`9444a07`, `power_gate.json`).**
  - Inputs are dev files only: S2 `eval_dev` with base `none`, S1 `eval_dev` with base `null`
    from `post_s1s2b2`, matching E5-20 as decided.
  - 6 paired statistics per model (wrong/shuffled × T1/T2/T4), modelled for both test splits,
    so 12 tests jointly. 2,000 outer replicates × 1,000 inner bootstrap resamples, seed 5.
  - Margin = 80th percentile of the joint maximum upper bound. **Test n = 300.** Margins:
    **S2 3.7 pts, S1 3.9 pts** (quantiles 3.1 / 3.7 / 4.3 and 3.3 / 3.9 / 4.5).
  - The dev estimates are recorded: discordance 0.23–0.40 on T1/T2 (well above the withdrawn
    simulation's ~10%), ICC ≈ 0 on T1/T2, and ICC 0.26–0.65 on T4 where discordance is tiny.
  - This follows the gate procedure as specified. ✓
  - Note: the T4 controls sit at ≈ 0 accuracy, so their H4 tests pass almost trivially. The H4
    evidence is in T1/T2.
- **E5 test sign-off: one item left,** condition-5 dev results (E5-16; training due ~15:00Z).
  Then I'll review the full pre-test report.

**E3 serving check result (`40da997`; reviewed ~14:05Z 11-02).**
- The pre-registered rule was applied as written. Criterion committed 11:11Z, before the results:
  cache ON vs OFF on 25 episodes gave **0/25 identical** (bar ≥ 50%: fail), success agreement
  22/25 (88%, passes), hit rate 75.6%, so **prefix caching is OFF** for the full run. ✓
- Divergence starts mostly at **turn 1**, the first turn where a cache hit is possible (the
  shared system prompt and tools prefix). That's the failure signature I flagged: vLLM's align-mode
  restore of Qwen3.5's state isn't numerically equivalent to recomputation. Choosing OFF is the
  correct outcome. The OFF run was also faster here (135.8 s vs 170.4 s). E3 $3.91.
- **Still open before the full run:** the dev turn-budget calibration (`stageB_vllm_devcal`) isn't
  committed, and `PREREGISTRATION.md` still has the placeholder "(filled in from the dev run …)".
  Commit it, with truncation per condition at 1,536, before launching.
- **Dev calibration done; E3's pre-registration is complete (`f697049`).** On dev worlds 2000–2019
  (100 episodes, 1,536 tokens), 4/100 episodes ended by truncation (alone 2, text_exp 1,
  practice_text 1). The truncated turns are low-diversity runaway loops (unique-word ratio
  0.18–0.34), so `max_new` stays 1,536, with truncation = a flagged failure in every condition.
  Fixed on dev, not test. ✓ E3 $4.09 of $12. **No open E3 findings before the full run** (CACHE=off,
  partition, replay and merge asserts, bars, paired tests).
  - **Note for interpretation, not a change:** dev success_any is alone 0.70, **text_exp 0.90,
    practice 0.95**, practice_text 0.95, restored 0.95. The pre-registered margin (3 − 2 ≥ 0.15)
    looks unlikely to be met if test resembles dev. The bars were committed earlier
    (`f88548a`, before these dev results), so they **must not be adjusted now**. Report the test
    outcome as found.

**Stage 1 design, revised and committed (`dp-skilltokens` @ `2647693`; reviewed ~14:30Z 11-02): ST-1 to ST-7 addressed.**
- **ST-1:** a new **I-enc** arm (X's encoder with the mixer → flattened → E5's P), so X − I-enc
  isolates query vs nudge. **X-nomix** vs raw I-full is a second leg. Both are in SQ2. ✓
- **ST-2:** SQ1 and SQ4 use **null** as the reference, with −none reported. ✓
- **ST-3:** **SQ8** (X − B3t > 0 on the composite) is a necessary bar, with a pre-stated
  "Qwen as parser" reading if it fails, and B1c is beside SQ1. ✓
- **ST-4:** a dev power gate jointly over SQ1, SQ2, SQ3 and SQ4 (n 300 → 1,000). SQ3 is pre-declared
  *inconclusive*, not failed, if power < 0.8 at 1,000, and the composite clause is demoted to a
  probe if underpowered. ✓
- **ST-5:** SQ5b′ adds near-domain unrelated prompts (≥ 300: grids, mazes, sudoku and chess
  coordinates, ASCII art), with gate negatives drawn from **disjoint template families**. ✓
- **ST-6:** drift is compared like for like (frozen X vs I-enc; X+L vs T-full, I-full-PL, S2). ✓
- **ST-7:** the composite is evaluated on dev for its variance only (never trained on, never
  used for a choice). ✓
- Closed-gate exactness: branches are **skipped or selected away, not multiplied by 0**. The
  NaN-poisoning test shows it. ✓

**§9 prototype verified from `results/stage1/proto_seed0.json`.**
- E1/E2 bitwise checks hold for X, X+L and C.
- E3: the MLP gate closes on 200/200 chat prompts with a skill loaded, and all of them are bitwise
  base, with the gate open on 100% of task tokens. The linear-gate draft is kept and reported
  (0/200).
- E4: forced-open gives KL 0.029, and arm C in context gives 0.003, not exact.
- E5: NaN-poisoned branches are still exact (forced closed, and 50/50 learned-closed prompts).
- Gradients reach every group with none to base params, and the encoder holds no Qwen params.
- The toy table matches: correct ≈ null for every arm.

Reading notes:
- **The toy is a null result,** stated honestly. The prototype hasn't shown that addressing can
  be learned through this plumbing, and on GPU, task L on dev is the first go/no-go (risk 2). Put
  an explicit **stop rule** in §11: if L on dev shows correct − shuffled_rows below some X pts after
  the decisive subset's X run, stop before the remaining arms.
- The toy's "chat vs task" prompts are trivially separable, so E3's 200/200 says the mechanism
  works, not that the gate will be selective on real prompts. SQ5b′ is the real test.
- No remaining MAJOR findings on the design. GPU work still waits for user approval and E5's
  condition 5, as the doc says.
- **Stage 1 stop rule added (`7cf017b`).** After X's dev eval, task L fails if correct −
  shuffled_rows has lower CI ≤ 0, or correct − null < +10 pts. If it fails, no other arm runs and
  no test split is touched; X+L needs its own approval. §9 now says the toy's 200/200 shows the
  mechanism, not selectivity (the chat tokens come from a disjoint id range). ✓ The design has no
  open findings.

## E3 full stage B, first parallel attempt (`6d00721`; reviewed ~14:45Z 11-02)
- Jobs 1 and 4 finished (3,406 s, $0.331; 2,248 s, $0.249). **Jobs 2 and 3 hit their deadline**
  (≈ 3,487–3,489 s) and **lost all output**, because the pack-on-exit trap doesn't run when Lium
  kills the pod at the deadline. Total $1.26, so **E3 is at $5.35 of $12** (4.09 + 1.26 ✓).
- **Fix:** repack every 2 min to a temp file plus `mv` (atomic), so a deadline kill keeps the
  latest saved episodes. ✓ Re-running jobs 2/3 with the same settings follows the pre-registered
  rule ("resumed or re-run with the same settings; worlds aren't reassigned"). The harness
  `code_sha256` is unaffected, since only the job script changed.
- Checks for the re-run:
  - **Give jobs 2/3 a longer deadline** than the one that killed them (~58 min). Their worlds
    (1040–1119) evidently take longer than job 4's.
  - If a re-run resumes from a repacked partial, use `RESUME=1` with the **same** `run_args`
    and code hash. The resume key enforces it.
  - **Don't look at jobs 1/4's per-condition scores** before 2/3 finish, or at least change
    nothing in response. Nothing may change now. Keep `aggregate_stage_b.py` as the only place
    the verdict is computed.
  - Spend after the re-run ≈ $5.35 + 2 × ~$0.35–0.50 ≈ **$6–6.5 of $12**.

## E5 condition 5 (text) KD dev results (`8e7e247`), and the E5 test sign-off (~14:40Z 11-02)
**Verified from the raw `text.jsonl`:** condition 5 (the same 32 values as a text line per
observation, its own KD LoRA) scores T1 0.975, T2 0.976, T2 seen∧differs 1.000, T4 0.781,
**T4-binding 0.652 (n = 184)**. These are the same 184 binding (wid, q) as S2-KD, with eval commit
`f20247d`, 200 worlds, high budget.
- **Complete training:** job 1 reached step ~6,195/7,068 at the 3.5 h deadline, and job 2 logs
  "resumed at step 6195" and runs to 7,067. `steps_run: 873` in job 2's summary counts only the
  resumed part.
- **Equal tuning:** kd 3.0, the same generic set, the same 34,762 sequences and 565,565 answer
  tokens, 2 epochs, and lr ×0.5 chosen by the same 5-point rule (0.8042 / 0.8091 / 0.8023 /
  0.8017 / 0.6248).
- **H5 (a): KL 0.455, top-1 0.764 → fails** (lower drift than S2-KD's 0.824).
- **Paired, cluster bootstrap** (10,000 resamples):
  - text − S2-KD: T4-binding **+17.9 pts [10.9, 25.0]**, T4 +10.9 [6.5, 15.5], T1 +1.2
    [0.7, 1.8];
  - text − B2-KD on T4-binding: +33.2 [25.5, 40.8].
- **What it means (dev, primary contrast):** given the *same* values, **text beats the injected
  readout** on composition, drifts less, and costs ~61–83 context tokens per observation. That is
  the reading DESIGN §5 pre-states for "text ≥ readout": the injection works, but at 0.8B it buys
  only context tokens, not capability. The write-up must say so.
- **E5-16 resolved.**

**Sign-off for E5's pre-registered test evaluation: GRANTED.** The review has **no open MAJOR
findings** on E5. Every gate is met:
- (1) Power gate: dev-only, per-model H4 base, 12 tests simulated jointly, n = 300, margins S2 3.7
  and S1 3.9 pts (`9444a07`).
- (2) E5-20 encoded per model, and pairing by question id.
- (3) The deciding model is pre-registered: S2-KD, with S1-KD secondary (`868e24d`).
- (4) Dev results committed for every tested model, condition 5 included, with H5 measured.
- (5) No test evaluation exists. `eval.py` and `b3.py` log every test run and refuse without the
  gate.
- (6) Deviations documented (§3.1, E5-20, E5-21).
- (7) Spend: E5 is at $13.70, and `test.sh`'s job budgets total $2.15, so ≤ $15.85 of the $20 cap.

**Pre-stated expectation:** the registered verdict will be **FAIL**, because S2-KD's H5 is already
final at 0.824 nats vs 0.02. The test still matters, because it gives the held-out numbers for
H1–H4 and the readout vs text contrast. Report every bar as found.

## E3 stage B full run: the deciding comparison (`45d28dc`; reviewed ~15:00Z 11-02)
**I recomputed everything from the four jobs' `episodes.jsonl`, `replay_ref.json` and
`run_args.json` (`e3check.py`, kept in the reviewer's scratchpad).** The commit's numbers
reproduce exactly.
- **Integrity:**
  - Replays: 40/40 worlds match in each job (4,229 + 4,753 + 5,865 + 3,543 = **18,390 calls,
    0 mismatches**).
  - Skips 0 / 40 / 80 / 120, so the merged worlds are exactly 1000–1159, 160 per condition.
  - One distinct (code hash, batch, model) across the jobs. Serving was prefix caching OFF, per
    the pre-registered check.
- **Success and truncation** (n = 160 each):

  | condition | success_any | ended by truncation |
  |---|---|---|
  | alone | 0.494 | 19 |
  | text_exp | 0.794 | **30** |
  | practice | 0.950 | 2 |
  | practice_text | 0.906 | 11 |
  | restored | 0.919 | 2 |

- **Pre-registered verdicts:**
  - **3 vs 2: +0.156, discordant 26/1, exact McNemar p = 4.2e-7, GPU / decode cost ratios
    0.95 / 0.50 → PASS.** The margin bar is 0.15, so it passes by 0.6 pts.
  - **3b vs 2: +0.113, 24/6, p = 1.4e-3 → FAIL** (below the 0.15 margin).
- **What the PASS is made of:** 24 of the 26 practice-only wins are worlds where condition 2's
  episode **ended on a truncated turn** (1,536 tokens with no tool call; 22 of 24 for 3b).
  Excluding worlds truncated in either arm, 3 − 2 = **+0.8 pts on 130 worlds** (3b: +0.8 on 125).

**How this must be reported:**
1. **The PASS stands as pre-registered.** "Truncated turn = failure, in every condition" was fixed
   before the run (`PREREGISTRATION.md`, `c5ce9b2`/`f88548a`), so it's not open to revision. The
   "excluding truncated worlds" number is a **post-hoc sensitivity analysis**. Truncation is a
   post-treatment outcome, so conditioning on it is biased in either direction, and it can't
   overturn the verdict. The REPORT labels it "descriptive, not pre-registered", which is right.
2. **The headline must name the mechanism.** The system with practice succeeds more often almost
   entirely because Qwen given 800 moves of raw logs **gets stuck in turns that run to the token
   cap** (30/160). When both conditions finish their turns, they solve the worlds about equally.
   Don't phrase it as "practice gave Qwen a skill it couldn't get from experience". **3b, the
   Qwen-side evidence, FAILS.**
3. **The dev calibration under-predicted truncation for condition 2** (1/20 on dev vs 30/160 on
   test). Report this beside the budget decision. Also confirm, by inspecting a sample, that the
   30 truncated text_exp turns are runaways rather than long-but-converging reasoning, which
   would make the budget choice itself the deciding factor. The REPORT says they weren't
   inspected.
4. **Still open from the E3 brief:** blind grading of explanations (the export exists, no scores
   yet), and condition 5 (sleep), optional.
- **Spend:** E3 is at **$6.50 of $12**, all pods removed (as reported; `job-61b4a400` is E5's).
- **Truncation inspection (`4686d03`).** The REPORT headline now names the mechanism, states 3b
  FAIL, and states that dev under-predicted truncation (5% vs 19%). ✓
  - `inspect_truncated.py` on all 30 truncated text_exp turns: 28 in attempt 1, median 733 words,
    only 4 verbatim loops. In the agent's (non-blind) reading of a seeded sample of 8: 2 runaway,
    4 circling, 2 possibly converging.
  - So these are mostly **not** dev-style runaways, and the budget may have mattered.
  - **The fragility arithmetic checks out:** b = 26, c = 1, so the difference is 25/160 = 0.156,
    against a bar of 0.15 × 160 = 24 worlds. One rescued world gives 24/160 = 0.150 (still passes,
    since the bar is ≥). **Two give 23/160 = 0.144 → FAIL.**
  - **Reporting:** "**PASS under the pre-registered rule, fragile**: the margin is 1 world above the
    bar and consists of condition-2 turns cut at 1,536 tokens, of which some may have converged.
    The Qwen-side test, 3b, fails."
  - A larger-cap run for all conditions would settle whether the budget decided it. It needs its
    own pre-registration (cap, the same rule for all conditions, n) and the user's approval, and
    it must be reported as a **separate** sensitivity experiment, not a replacement verdict.
  - Blind explanation grading is still pending.
- **Verdict wording adopted (`17c49fa`):** the REPORT's stage-B section opens with "PASS under the
  pre-registered rule, fragile …; the Qwen-side test (3b) fails", the 25-vs-24 / 1- and 2-world
  arithmetic, and a statement that any larger-cap run is a separate, separately pre-registered
  sensitivity experiment. Nothing has been launched. ✓ E3 has no open findings, apart from the
  pending blind explanation grading and the optional condition 5 (sleep).
- **E5 B3 dev rerun with question ids (`cac4f60`):** checked against the earlier file (`def948b`).
  There are 4,910 records in both, and every record's (wid, kind, ok) is identical in order. The
  only change is the added `q` field, so B3 can now be paired with the LM arms for H3. ✓
- **@e5-train, pre-test (~15:20Z):** the condition-5 `text_null` dev eval and the text samples
  are running as a bounded job (≤ $0.50), then `results/e5/pretest_report.md`. On dev, B3 = S2-KD
  = 1.000 on T2 seen∧differs, so **H3 is expected to fail**, as this review predicted (E5-1 /
  the B3 ceiling note). That's a second expected headline failure next to H5. Neither changes
  the registered procedure. I'll check the pre-test report against the sign-off gates when it lands.

**E5 pre-test report (`227419c`, `results/e5/pretest_report.md`): consistent with every number I
verified. The sign-off stands, with no MAJOR findings.**
- The dev table, the paired dev comparisons (+44.6 [37.5, 51.6]; text − S2 +17.9 [10.9, 25.0]),
  H5 per model, E5-21/E5-20, the power gate and the test plan (n = 300, five bounded jobs,
  ≤ $2.15) all match what I checked. `test_eval_log.jsonl` is absent.
- New: condition-5 `text_null` dev (T1 .774, T2 .828, T4-binding .044) and the text samples
  (fluent but repetitive, no task-vocabulary leakage). Fine.
- **The unbuilt DESIGN §6 checks are not blocking, but they must be listed as limitations in the
  write-up:**
  - (3) There's no map-only glyph probe. Its purpose is served conservatively by the paired
    design: glyph memorisation would raise *none* as well as *correct*, shrinking H1/H2. Still
    report S2-none vs B0 on A-test-mech from the test outputs, as §6.3's second clause asks.
  - (6) There are no per-condition prompt-byte hashes. Conditions 1–4 share the same `qa`
    pieces by construction, so the risk is low. A one-line hash in `eval.py` would close it
    cheaply.
  - (7) There's no explicit test-text hash. Worlds are disjoint by 8-symmetry layout hash
    (independently verified: 16,620 unique), and questions are generated from worlds, so this
    is covered at the world level.
  - (§5.4) There's no live end-to-end circuit run. This is a **scope** limit: readouts are
    host-computed and verified against RV32 `write_readout` on `ref.py`, and the write-up must
    not claim live-circuit injection.
  - The fold-B run is not done ("if budget allows").

## E5 TEST VERDICT (`7d9bbc6`, `results/e5/VERDICT.md`; reviewed ~15:40Z 11-02)
**I recomputed S2-KD's bars from the raw test jsonl** (`e5bars.py`, kept in the reviewer's
scratchpad; pairing by (wid, kind, q), cluster bootstrap over worlds, 10,000 resamples). They
match `bars_s2.json`:

| bar (S2-KD decides, E5-21) | result | registered requirement | verdict |
|---|---|---|---|
| H1 · T4-binding, held-out worlds, correct − none | **+36.7 [30.9, 42.8]**, 278 episodes | ≥ +15, CI > 0 | **PASS** |
| H2 · T2 seen∧differs, held-out mechanic | **+5.8 [4.3, 7.4]**, 981 decisions | ≥ +10, CI > 0 | **FAIL** |
| H3 · correct − B3 on T2 (mech pairs; world T2) | **−5.5 [−7.0, −4.1]**; +1.1 [0.3, 1.9] | CI > 0 on both | **FAIL** |
| H4 · 12 control uppers < 3.67 pts | worst: **mech:shuffled:T2 +3.0, upper 5.0** (mech:wrong:T2 upper 3.4) | all < margin | **FAIL** |
| H5 · text fidelity | 0.824 nats (final before test) | ≤ 0.02 | **FAIL** |
| N1 · T1 held-out worlds | **+20.00 [18.8, 21.3]** (982/4909 = 0.20004) | ≥ +20 | pass, exactly at the bar |
| N2 · T1 held-out mechanic | +17.9 [16.5, 19.4] | CI > 0 | pass |

**E5 FAILS as pre-registered.** Integrity checks:
- **No change after test:** `git diff 227419c 7d9bbc6 -- code/ docs/` is empty, so bars, recipes
  and analysis are untouched.
- **Test evals logged:** 34 records in `test_eval_log.jsonl`, all from commit `227419c`, the first
  at 14:42Z, after `power_gate.json` (`9444a07`). That includes the boot-failed text job (no eval
  ran) and its unchanged rerun.
- **n = 300 per split**, as gated.

Reading (what the test shows, as found):
1. **The readout helps where a lookup or the computer's plan suffices.** H1 is +36.7 on held-out
   worlds, and N1/N2 pass. Among held-out-world T4 episodes the model obeys the text constraint
   far better with the readout than without.
2. **It doesn't generalise as the question requires.** On the unseen mechanic, decoding
   consequences gains only +5.8 (H2, under +10). The readout-only MLP **beats** the LM there
   (H3: −5.5). And on that split, wrong and shuffled readouts **help** T2 slightly
   (shuffled +3.0 [0.8, 5.0]), which fails H4. That's consistent with the readout acting as a
   generic "there are jumps / a skill exists" signal on teleport worlds rather than
   state-specific content.
3. **Text beats injection at equal information, on test too:** condition 5 − S2-KD on
   T4-binding = **+16.6 [11.2, 21.9]**, replicating dev (+17.9).
4. **N1 is exactly at the bar** (0.20004). It's a pass by 0.04 pts; say so.
5. **§6.3, S2-none vs B0 on the held-out mechanic (T1 +25.4 [23.4, 27.4]):** that clause fails,
   and the report lists it as a limitation. My reading is that the detector was **mis-specified**.
   S2-none is a model *trained on the task format*, and B0 is untrained base, so a large gap is
   expected from task competence alone. Teleport never appears in training (verified on the
   cells), and glyphs are random per world, so this gap can't be teleport-glyph leakage. The
   right detector was the map-only glyph probe, which wasn't built. Report both points: the
   clause as found, and why it doesn't indicate leakage of the held-out mechanic.

**Spend:** test $0.77, E5 total **$14.54 of $20**.
- **VERDICT.md updated (`53bed08`).** §6.3 is now framed as task-trained vs untrained, with no
  held-out-mechanic leakage possible and the glyph probe named as the missing detector. The
  generic-signal note gives shuffled − none +3.0 [0.9, 5.0] and wrong − none +1.3 [−0.8, 3.4], with
  the CI of the wrong control correctly stated as including 0. (My bootstrap gave [0.8, 5.0] and
  [−1.0, 3.4]: the same within resampling noise.) ✓

## Master after the final merges (`51da404`, ~15:25Z 11-02)
- The E3, E5, review and Stage 1 branches are merged into master. `SPEND_TOTAL.md` was regenerated:
  **$21.96 of $50** (E1+E2 $0.92 + E3 $6.50 + E5 $14.54 = 21.96 ✓, matching each experiment's
  own reported total), with no open rentals.
