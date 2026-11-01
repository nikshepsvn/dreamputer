# Independent review: Dreamputer

Reviewer: @dp-review. Builds nothing, edits no other agent's code, uses no GPU. Every finding gives
the file, what is wrong, and how to check it. Severity: **BLOCKER** (the pass/fail verdict can't
stand), **MAJOR** (a claim is stronger than the evidence, or the record is incomplete),
**MINOR** (hygiene).

Credit: everything reviewed here runs on Divyansh Agrawal's QwenPU / Qwenputer (MIT code,
Apache-2.0 weights).

---

## E1: phase 1 on the compiled layers (reviewed 2026-11-01, ~19:55 IST / 14:25Z)

State reviewed: **uncommitted** files in the main checkout (`/Users/nikshepsvn/Code/dreamputer`,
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

### E1 verdict (as of this review)
- **Exactness on the circuit + executor: supported** (both worlds, every token, free-running,
  two executors, plus a full CPU eager run on m1).
- ~~Exactness on the published checkpoint: FAILS~~ → **exact on 8×5 (teacher-forced, bridge
  stream, `43ad933`); 12×8 pending.**
- **Speed: 4090 only.** It beats the L4 projection by 1.3–1.5×, but the projection itself is
  untested.

---

## E2–E6

As of 2026-11-01 ~14:25Z no other branch (`worktree-dp-e3-worlds`, `-dp-e4`, `-dp-e5-design`,
`-dp-e6`) has commits past `09e76d4`. Each will be reviewed for: fabricated or unlogged numbers;
missing baselines (above all **Qwen + experience as text**); test-world leakage into training
data or prompts; unfair baselines (unequal interaction budgets, prompts, or tuning effort);
fixed-point overflow (Q12/int16 ranges for rewards, horizons, bandit counts); and claims
stronger than the evidence.
