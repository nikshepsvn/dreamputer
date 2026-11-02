# Dreamputer: all data and results so far

Compiled 2026-11-02 ~10:40Z on `master` from every experiment branch, read with `git show`
at these heads:

| Branch | Head |
|---|---|
| `master` | E1/E2 and the spend ledger |
| `worktree-dp-e3-worlds` | `598ac0d` |
| `worktree-dp-e4` | `fd6cfa5` |
| `worktree-dp-e5-design` | `f20247d` |
| `worktree-dp-e6` | `60c1a35` |
| `worktree-dp-review` | `8cdfb00` |
| `worktree-dp-lifesim-explore` | `53b341e` |

**Copy-and-cite only.** No number here is new. Each one is copied from the file named next to it,
with the commit that added it. Where `docs/REVIEW.md` corrected a number, the corrected value is
used and marked. Anything still running is marked **pending**.

Everything runs on Divyansh Agrawal's **QwenPU** / **Qwenputer** (code MIT, weights Apache-2.0),
`vendor/QwenPU` @ `5af1fc0`. The reference machine `chipformer/rv/ref.py` is the spec the
compiled circuit is checked against, token for token.

Explainers:
- https://claude.ai/artifact/4L8Uq8anHKy9NKY8mojpHq
- https://claude.ai/artifact/P7GLT88VEKH1F1tFJW1WaY (short animated version)

---

## TL;DR

| Exp | Question | Status | Headline (source) |
|---|---|---|---|
| **E1** | Does the phase-1 learner run exactly on the compiled layers, at the projected speed? | **final: PASS** | Exact on every executor, on both mazes, over full traces (185,338 / 891,580 steps). Also exact on the checkpoint's own chip layers, teacher-forced on the bridge stream. 5,078–5,080 tok/s on an RTX 4090, 1.30–1.54× the L4 projection. Not same-GPU. (`master:RESULTS.md`, `43ad933`, `7bd715e`) |
| **E2** | How many learners run side by side? | **final** (no pass bar) | 105/105 rows exact in every run. Useful tok/s saturates near B = 32: 24,782 at B = 64 (Triton). 64 skills in 8.7 min vs 42.5 min one at a time (≈ 4.9×, corrected per review E2-1). (`6265e4a`) |
| **E3** | Does practice beat the same experience given as text, on hidden-rule worlds? | **pending** | Stage A is final: 160/160 batched 800-move practices exact on the circuit, 5/5 skill-block read-backs equal (`6eeb231`). Stage B (Qwen3.5-4B, conditions 1–4): pilot only (n = 5, plumbing, not citable as rates); the first 40-world job is **running now**. The pass bar is untested. |
| **E4** | Does an exact on-machine bandit learn preferences faster than Qwen with text notes? | **CPU stage final; pass bar pending** | `ucb_c025`: 0.806 expected acceptance over the last 200 vs a 0.850 oracle, t80 208 interactions, drift recovery 112 interactions; 780 learner tokens per decision (`fd6cfa5`). The text-memory baseline (needs Qwen) has not run, so the pass bar is unevaluated. |
| **E5** | Can Qwen's layers use computer-written skill state without text? (the core question) | **pending (dev-only so far)** | Pre-KD dev only:
- **For:** the correct skill helps. S1 (frozen Qwen, P only) T1 0.3952 → 0.9471; S2 T1 0.7592 → 0.9653. Wrong and shuffled skills hurt.
- **Against:** on T4-binding, B2 (experience as text) scores **0.3967**, the readout only **0.0598** (S2) / **0.087** (S1). S2 **fails H5** text fidelity (KL 14.03 nats). S1 with a skill loaded drifts 11.08 nats. A KD retrain is under way: no λ in {0.3, 1, 3} met the KL bar, so the rule picked 3.0. No test-set result exists. The E5-20 control choice is waiting for the user. |
| **E6** | Can a fused TD-update instruction cut learning cost 10–20×? | **final (modelling)** | Bit-identical in 120/120 configs, but only **1.08–1.23×** fewer trace tokens (bracket 1.04–1.30×). Even a free TD op would give at most 1.17–1.52×. Recommendation: don't build the TD-op circuit. (`60c1a35`) |
| side | Dreamputer × life sim | exploration only | Design doc. Nothing built, run or spent. (`53b341e`) |

**Spend:** $11.77 logged of the $50 cap (E1+E2 $0.92, E3 $3.02, E5 $7.83;
`results/SPEND_TOTAL.md`). **Plus 2 Lium pods running now** with no ledger rows yet (pending, below).

**Waiting on the user:**
- E5-20: the choice of H4 control for S1.
- The review asks the user to confirm several approvals directly that it saw only as relayed: the
  E5 $20 cap, the E3 $12 cap, KD retraining, the E3 retry, the E1 cap change and E2 itself.

---

## Phase 1 re-run (CPU) — final

Source: `master:RESULTS.md`, `09e76d4`.

| Check | Result |
|---|---|
| Native learning runs vs the zip | 450/450 identical |
| Output: native vs emu vs ref, on 3 configs | identical; emu == ref instruction counts |
| Persistence | 3,763 tokens (zip: 3,793); both controls behave as expected |
| Toolchain drift | clang 21.1.5 gives 0.1–7.1% fewer trace tokens than the zip, with identical learning and the same tokens per instruction. The E1 ELFs are pinned by SHA-256. |

---

## E1. Phase 1 on the real compiled layers — **final: PASS**

**Question:** does the phase-1 Dyna-Q learner run exactly on the compiled circuit, and at what
speed? Pass bar: exact on both mazes, and speed within 2× of projection.

**Setup:**
- Lava 8×5 and 12×8, 10 dreams per step, seed 1. Cost builds (`EVAL=0`, `EPISODES = solved_ep + 4`).
- ELFs: `e1_m1_p10_s1.elf` (`cfaff111…ca614e14`, 185,339 ref tokens) and `e1_m2_p10_s1.elf`
  (`542d1c5b…05724ae81`, 891,581).
- RTX 4090 on Lium. L4s were sold out, so this is not a same-GPU comparison with the projection.
- torch 2.14.1+cu130, Triton 3.8.0. Runner: `code/e1_run.py`.

| World | Circuit | Executor | Steps | Exact | tok/s | Min to learn | Projected min (3,300 tok/s, L4) | Commit |
|---|---|---|---|---|---|---|---|---|
| 8×5 | QwenPU vx (13 layers) | fused `FreeRun3` | 185,338 | yes | 5,078 | 0.61 | 0.94 | `43ad933` |
| 8×5 | QwenPU vx | Triton `Executor2` | 185,338 | yes | 4,305 | 0.72 | 0.94 | `43ad933` |
| 12×8 | QwenPU vx | fused | 891,580 | yes | 5,080 | 2.93 | 4.50 | `43ad933` |
| 12×8 | QwenPU vx | Triton | 891,580 | yes | 4,308 | 3.45 | 4.50 | `43ad933` |
| 8×5 / 12×8 | Qwenputer, no vx (11 layers) | fused | full | yes | 8,425 / 8,414 | 0.37 / 1.77 | — | `43ad933` |
| 8×5 | QwenPU vx | CPU eager fp32 (Mac) | 185,338 | yes | 58.5 | — | — | `43ad933` |

**On the checkpoint's own chip layers** (HF, teacher-forced):

| Check | Positions | Result | Commit |
|---|---|---|---|
| QwenPU `vxcheck` test programs | 171–3,798 each | all exact | `43ad933` |
| 8×5, raw trace (`vxcheck` method) | — | mismatch at 183,672: the P3 bridge echo after `BYTE`, not the circuit | `43ad933` |
| 8×5, bridge stream (`code/ckpt_check.py`) | 185,540 | exact | `43ad933` |
| 12×8, bridge stream | 891,904 | exact | `7bd715e` |

**Open findings** (review, all MINOR):
- E1-3: one seed. Seed 1 is below the 8-seed median (−13.5%, −6.5%), so "minutes to learn" is
  ~7–14% optimistic.
- E1-6: the pod's vendor commit is not recorded.
- E1-7: n = 1 per configuration.

**Qualifiers that stay attached:**
- Checkpoint exactness is teacher-forced. Free-running exactness is shown on the executors only.
- Speed is 4090-only.
- The `vxcheck` echo gap is worth reporting upstream (not done; needs the user's OK to publish).

**What we don't know yet:** speed on an L4, and free-running on the merged checkpoint.

---

## E2. Batching — **final** (no pass bar)

**Question:** how many learners can run side by side?

**Setup:** lava 8×5, seeds 1..B, one ELF per row (seed 1 = the E1 ELF). Every row is checked
against its own `ref.py` trace up to HALT. Same 4090. Source: `master:RESULTS.md`, `6265e4a`.

| Circuit / executor | B = 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| QwenPU vx, Triton `Executor2`: useful tok/s | 4,308 | 19,878 | 24,366 | **24,782** |
| QwenPU vx, fused: useful tok/s | 5,088 | 18,988 | 21,131 | 21,540 |
| Qwenputer no-vx, fused (extra): useful tok/s | 8,419 | 36,436 | 46,921 | 47,726 |
| Rows exact | 1/1 | 8/8 | 32/32 | 64/64 |

- Throughput saturates near B = 32. Fused is fastest at B = 1; Triton is fastest at B ≥ 8.
- **64 skills in 8.7 min** (Triton, B = 64) vs **42.5 min** one at a time on the fused executor
  (≈ 4.9×), or 50.2 min on Triton (≈ 5.8×).
  - *Corrected* per review E2-1: it was "~46 min / 5.3×".
  - `master:RESULTS.md` was fixed in the same commit as this file.
- Padding is 23% at B = 32–64: traces run from 94,565 to 264,302 tokens, so useful tokens are
  77% of the steps run.

**Open findings:**
- E2-2: one timing run per cell, one GPU type.
- E2-pre-3: the user's direct approval of E2 is unconfirmed; the approval was relayed by @organizer.
- The review says not to quote the no-vx 8.4k tok/s as QwenPU's speed.

**What we don't know yet:** throughput with refill (no padding), and on other GPUs.

---

## E3. "Let me practice" on hidden-rule worlds — **pending**

**Question:** on held-out worlds, does Qwen + practice (condition 3) beat Qwen + the same
experience as text (condition 2) by a clear margin, at comparable cost? (BRIEF §5)

**Setup:**
- **Worlds:** a gridworld generator with ice, one-way, teleport, lava and key+door.
- **Splits:** test 1000–1099 (n 100), testb 1100–1159 (n 60; held out, forces one-way or lava),
  dev 2000–2059, train 10000–10999.
- **Drawing:** the random-glyph drawing is primary.
- **Interface:** RV32 bridge firmware with `practice` / `act` / `explain_skill` / `save_skill` /
  `load_skill`. Primary ELF `4f3e7827…8f3fee26`.
- **Conditions:** 1 alone, 2 experience as text, 3 practice, 3b practice played from text,
  4 restored, 5 sleep (optional).
- **Episode rule:** an episode runs until the first success or k = 3 failed attempts.
- **Scope (review E3-8):** practice runs on the compiled circuit, exact. The interaction tools
  run on `ref.py` or its bit-exact mirror. Qwen3.5-4B runs alongside in transformers.

**CPU groundwork — final** (`results/e3/REPORT.md`, `f6541d4` → `75dc6b8`):

| Check | Result |
|---|---|
| Tool responses, ref.py vs mirror (220 worlds, primary and plain builds) | 6,846 / 6,846 byte-identical |
| Learned route reaches goal, test / testb / dev | 94/100, 58/60, 57/60 |
| Budget chosen on dev (10 dreams, 60 worlds × 5 seeds) | 800 moves → 0.933 (the smallest budget with ≥ 90%) |
| Practice trace tokens (800 moves) | median 770,341 (736,522–841,659) |
| Restored skill, no practice (4 cases) | 4/4 reach the goal; 5 firmware + 4 host refusal controls all refused |
| Real-tokenizer bridge session (5 worlds) | 45/45 calls echo the mirror exactly |
| Naive map plan fails | 111/160 held-out worlds |

**GPU stage A: batched practice on the circuit — final** (`results/e3/gpu_practice/summary.json`, `6eeb231`):

| Quantity | Value |
|---|---|
| Worlds (B = 32, Triton, vx) | 160 |
| all_exact / all_outputs_match / all_readbacks_equal | true / true / true (5/5 batches) |
| Useful tokens | 120,477,583 |
| GPU seconds total | 4,065.3 |
| B = 1 calibration (fused, 2 worlds) | 142.235 s and 142.659 s, both exact |

The review corrects the commit message's padding range to 0.3–1.9%.

**Stage B (real Qwen3.5-4B, conditions 1–4):**

| Run | Outcome | Cost | Source |
|---|---|---|---|
| Pilot (5 worlds, batch 5) | done, **unscored**; old episode rule; n = 5, "plumbing only, don't quote" (review) | in the first pod | `e5d23ab` |
| Full job 1 (80 worlds, batch 16) | CUDA OOM at 22:32Z; nothing saved; GPU idle ~1 h | first pod $1.76 (5.02 h) | `6efd163` |
| Retry job 1 (batch 8) | paused: one episode looped to the 400-turn cap | $0.45 | `4ce0c2d` |
| Relaunch job 1 (refill, batch 8) | OOM at 58 min (retry inside `except`); fixed | $0.42 | `8545715` |
| 40-world job 1 (first attempt) | aborted in setup (52-min `uv sync`) | $0.39 | `598ac0d` |
| **40-world job 1 (r3), `job-557fb890`** | **running** (Lium shows $0.55 at 10:29Z) | pending | — |

Measured on the pilot, for plumbing/cost only (`GPU_PLAN.md`): 35.8 decode tok/s at batch 5.
The relaunch measured ~57 s per condition-1 episode at refill batch 8.

**Not citable** (review): the stub tables in `REPORT.md` §5 and the pilot success rates.

**Open findings:**
- `pair_score` still credits a paraphrased firmware line, so blind grading is primary.
- ≈ $2.46 of the $3.02 went to failed, idle or aborted runs.
- The review records no open blocking findings before the 40-world job (`e4badec`).

**What we don't know yet:**
- The deciding comparison, condition 3/3b vs 2 on real Qwen over 160 held-out worlds.
- Explanation quality under blind grading.
- Condition 5 (sleep/LoRA).
- Stage C (in-circuit episodes in the merged model).

---

## E4. Learning a person's preferences — **CPU stage final; pass bar pending**

**Question:** does a contextual bandit on the RV32 machine reach 80% of the oracle in fewer
interactions than Qwen with a text-memory note, and recover from drift faster?

**Setup** (`RESULTS-e4.md`, `fd6cfa5`):
- **Simulated user:** 8 situations × 8 styles; accepts the preferred style with p 0.8501, any
  other with 0.1999; drift at interaction 500 of 1000.
- **Learners:** fixed point, on `ref.py`.
- **Seeds:** tuned on dev seeds 1001–1060; reported on seeds 1–200.

| config | accept (mean) | last 200 | t80 (median) | recovery, drift-situation visits | recovery, interactions | learner tok/decision |
|---|---|---|---|---|---|---|
| oracle | 0.849 | 0.850 | 50 (floor) | 10 (floor) | 37 | 0 |
| **ucb_c025** | **0.690** | **0.806** | 208 [180–246] | **30 [21–39]** | **112 [77–163]** | 780 |
| ts | 0.681 | 0.756 | **196 [174–232]** | 89 [70–101], 65 censored | 351, 65 censored | 724 |
| ts_d99 | 0.667 | 0.760 | 224 | 59, 1 censored | 236, 1 censored | 2,470 |
| ucb (C = 1) | 0.531 | 0.637 | 451, 176 censored | 21 | 80 | 786 |
| ctxfree_ts | 0.477 | 0.468 | 154, 130 censored | 58, 169 censored | 209, 169 censored | 713 |
| fixed (hindsight) | 0.501 | 0.451 | 58, 119 censored | 10, 195 censored | 37, 195 censored | 0 |
| random | 0.281 | 0.281 | never | never | never | 21 |

- **Exactness:** native == ref for all 1,600 reported and 900 dev runs.
- **Persistence:** the 544-byte skill block was restored on seeds 1–20 for each learner.
  - `ucb_c025` accepts 848 [697–882] of 1000; `ts` 835.5.
  - Another user's block is **REFUSED** 20/20.
  - With the check compiled out, another user's block is accepted and drops acceptance to
    ~240 (about random).

**Open findings:**
- E4-1 (MAJOR): no win-stay/lose-shift baseline.
- E4-2 (MAJOR): equal tuning effort for `textmem_hf` must be pre-registered before the GPU stage.
- E4-3: recovery medians cover uncensored seeds only.
- E4-4: the speed projection uses the L4's 3,300 tok/s; E1 measured 5,078 on a 4090.
- E4-5: "fixed" is a hindsight bound, not a pass-bar baseline.

**What we don't know yet:**
- The pass bar itself: the `textmem_hf` baseline (Qwen) has not run.
- The GPU stage: Qwen mapping requests to situations and writing drafts in a style.
- Real-executor cost per decision.

---

## E5. Skills read directly from state — **pending (dev-only so far)**

**Question:** can Qwen's layers be trained once to use a skill readout the computer writes,
injected without text, and generalize to held-out worlds and mechanics?

**Setup** (`docs/e5/DESIGN.md`, `438ae73` → `52352de`):
- **Model:** Qwen3.5-0.8B (752,393,024 params).
- **Readout:** a 34-word block (2 header words + K = 32 values) written by the RV32 learner. The
  host taps it with a fixed linear map; it is computed on the host and verified against firmware,
  not tapped live.
- **P:** 32→256→d at layers {0, 8, 16}, 794,624 params. LoRA r = 16: 10,223,616 params.
- **Arms:**
  - S1: P only.
  - S2: P + LoRA, 20% readout dropout.
  - Condition 5: the same values as text, with its own LoRA. This is the primary contrast.
  - B0: base. B1: the computer alone. B2: the raw practice log as text. B3: a readout-only MLP.
- **Test conditions:** none / correct / wrong / shuffled.
- **Tasks:** T1 act, T2 consequences, T4 compose.
- **Frozen splits** (`1f4e6ac`):
  - fold A: A-train 6000, A-dev 200, A-test-world 1000, A-test-mech 1000 (teleport held out);
  - fold B: B-test-mech 1000 (ice held out).

**Pass bars** (§5, §7, amended twice before training per review):

| Bar | Requirement |
|---|---|
| H1 | T4-binding, held-out worlds: correct − none ≥ +15 pts, CI > 0 |
| H2 | T2 on seen held-out-mechanic pairs that differ from naive rules: correct − none ≥ +10 pts |
| H3 | correct beats B3 on T2 |
| H4 | wrong − none and shuffled − none each have an upper CI below the margin (provisionally +3 pts, set by the dev power gate) on T1, T2 and T4 |
| H5 | text fidelity on 16 prompts: KL ≤ 0.02 nats and top-1 ≥ 0.97 at r = 0; (b) with a readout loaded is reported |
| N1 / N2 | T1: ≥ +20 pts on held-out worlds; CI > 0 on the held-out mechanic |

**Deviations (§3.1):**
- KD retrain: λ·KL(base ‖ model) for S1, S2, condition 5 and B2, on non-answer positions plus a
  generic mix (WikiText-103 + Alpaca).
- λ rule: the smallest λ meeting the KL bar on a SELECT set; if none does, the largest.
- The lr grid is widened to ×0.25–×4.
- Sequences are length-bucketed, not packed.
- `power_bar2.json` is withdrawn as evidence.

**(a) Readout check — final** (`3190e70`): RV32 `write_readout` vs the Python readout gives
**0 mismatches** on every test split (A-test-world, A-test-mech, B-test-mech; 1,000 worlds each).
A-dev is covered by a 10-world pilot only (`5c765b7`; 23,120 words, 0 mismatches).

**(b) Pre-KD dev results — dev-only, superseded by the KD retrain, kept as a reported negative.**
All 200 A-dev worlds, accuracy. n: T1 3,310, T2 1,600, T2_seen_differs 678, T4 384, T4_binding 184.

| Arm / cond | T1 | T2 | T2_seen_differs | T4 | T4_binding | Commit |
|---|---|---|---|---|---|---|
| S2 none | 0.7592 | 0.7831 | 0.6372 | 0.0312 | 0.0217 | `2394792` |
| S2 correct | 0.9653 | 0.965 | 1.0 | 0.4766 | 0.0598 | `2394792` |
| S2 wrong | 0.484 | 0.7075 | 0.4912 | 0.0 | 0.0 | `2394792` |
| S2 shuffled | 0.5224 | 0.7256 | 0.5295 | 0.0156 | 0.0163 | `2394792` |
| B1 computer alone | 0.9109 | – | – | 0.4688 | 0.0 | `2394792` |
| S1 none | 0.3952 | 0.2556 | 0.236 | 0.0 | 0.0 | `0fc453d` |
| S1 correct | 0.9471 | 0.955 | 0.9882 | 0.4896 | 0.087 | `0fc453d` |
| S1 wrong | 0.3801 | 0.6906 | 0.4631 | 0.0026 | 0.0 | `0fc453d` |
| S1 shuffled | 0.448 | 0.7006 | 0.4926 | 0.0026 | 0.0054 | `0fc453d` |
| B2 raw log as text (trained) | 0.897 | 0.8775 | 0.9174 | 0.5729 | **0.3967** | `0fc453d` |
| B0 base | 0.3931 | 0.255 | 0.236 | 0.0 | 0.0 | `0fc453d` |
| Condition 5, zero-shot on base | 0.4489 | 0.265 | 0.2714 | 0.0 | 0.0 | `0fc453d` |
| B3 readout-only MLP | 0.8837 | 0.9619 | 1.0 | – | – | `def948b` |

Condition 5 (trained) has **no committed result yet**. The pre-KD attempt on pod 2 failed (`text_full exit 2`). The KD retrain of the text model is **running now** on Lium `job-f19cbabb`; @organizer expects it to end ~15:00Z, after a resume job. **E5-16: pending, run in progress.**

**(c) H5 text fidelity, pre-KD — final for those checkpoints** (noise floor 0.00065 nats; KL values rounded from `kl.json` / `select_kl.json`, which hold full floats):

| Model | KL, no skill (a) | top-1 (a) | KL, readout every token (b) | (a) pass | Commit |
|---|---|---|---|---|---|
| S2 | 14.03 | 0.0 | 15.65 | **fail** (LoRA collapse: outputs like `' D left left left …'`) | `2394792` |
| S1 | 0.0 (bitwise base) | 1.0 | **11.08** | pass | `0fc453d` |

DESIGN.md calls S1's 11.08 nats with a skill loaded "a safety finding in itself".

**(d) λ selection and the λ = 0 control — final** (S2, 600 A-train worlds, SELECT n = 128):

| λ | KL at r = 0 | top-1 at r = 0 | KL, skill loaded | top-1, skill loaded | Commit |
|---|---|---|---|---|---|
| 0 (control) | 1.9891 | 0.3880 | 10.2700 | 0.0026 | `f20247d` |
| 0.3 | 0.1521 | 0.80935 | 1.21781 | 0.55255 | `c5c0c54` |
| 1.0 | 0.15633 | 0.81118 | 0.79368 | 0.63814 | `c5c0c54` |
| 3.0 (chosen by rule; none qualified) | 0.17038 | 0.80066 | 0.63513 | 0.67127 | `c5c0c54` |

- Review wording: KD cuts drift "≈ 12× at r = 0, 8–16× with a skill loaded; no λ reaches the 0.02 bar".
- Do not cite "KD helps".
- The λ = 0 control is λ-only up to the RNG stream and data order: `generic_batch` shares its RNG with dropout and shuffle (review).

**Other committed numbers:**
- Timing gate (`timing_s2.log`, `5c765b7`): no kernel fallbacks. The 5,365.1 tok/s is cumulative over 100 steps including warm-up: 164.7 at step 0, still rising at step 99. The steady rate is ≈ 8,585 tok/s (review's figure).
- Checkpointing gradient test: max abs diff 1.86e-9 (`b0e9b5d`).
- The tiny-model plumbing toy is "not evidence about real Qwen".

**Pending:**
- The KD lr sweeps and full retrains of S1, S2, B2 and condition 5. Per @e5-train (live, not
  committed): S1 is finished, and S2, B2 and the text model are still training. That training runs on
  Lium `job-f19cbabb` (E5, per @organizer), which showed $0.51 at 10:29Z.
- H5 on the KD models.
- The power gate (`power_gate.json`).
- All test results: H1–H4, N1–N2, `test_eval_log.jsonl`.
- The live-circuit end-to-end run (§5.4), fold B, the red-team bound, and the 2B phase (needs
  approval).

**Open findings:**
- **E5-20 (MAJOR), agreed by the reviewer and @e5-train, waiting on the user's choice.** S1's
  "none" is untrained (base Qwen), so H4 is ill-posed for S1. The options:
  - **(a)** A null-skill reference (header-valid, all values 0); S1 is judged on wrong − null and
    shuffled − null.
  - **(b)** H4 for S2-type models only.
  - Recommendation: S1 on −null; S2, condition 5 and B2 on the registered wrong − none, with −null
    as a secondary.
- The sweep deadline can leave no `selection.json`, so a stopped chain must be reported.
- KD loss is checked against `log.jsonl` (`kd_sel/lam_*/log.jsonl`, `c5c0c54`):
  - λ = 3: 0.208, 0.175, 0.296, 0.602, 0.321, 0.226, 0.280, 0.239 at steps 20–160, then 0.023 at the last logged step (169).
  - λ = 0.3 and λ = 1 end at 0.05 and 0.03.
- DESIGN's "200 teleport-only" is 60 in the first 300 worlds.
- Power-gate details: the inner resamples, and dev has no held-out mechanic.

**Measured negatives to report as found** (dev):
- S2 fails H5.
- B2 (text) beats the readout on T4-binding: 0.3967 vs 0.0598 / 0.087.
- H3 will likely tie B3 at ceiling.
- KD at λ = 3 is still at 0.170 KL vs the 0.02 bar.

**What we don't know yet:**
- **The core answer.**
- Whether any KD model keeps task accuracy while passing H5.
- How the injected readout compares with trained condition 5 (text).
- Any held-out-world or held-out-mechanic number.
- Whether the readout works tapped live from the circuit.

---

## E6. A learning instruction (modelling) — **final**

**Question:** can a fused TD-update instruction cut the cost of a learning update about 10–20×?

**Setup** (`results/e6/REPORT.md`, `60c1a35`):
- custom-3 ops TDQ and TDQI, modelled in a `ref.py` subclass and a fork of the phase-1 emulator.
- Assumed record: 10 tokens (6 at a terminal state).
- Phase-1 sweep: 3 worlds × 5 dream settings × 8 seeds.

| World | Dreams | Unfused tok | TDQI tok | TDQI × (core) | lean × | unit × | bound: TD op free × |
|---|---|---|---|---|---|---|---|
| lava 8×5 | 10 | 214,254 | 183,032 | 1.175 | 1.232 | 1.067 | 1.404 |
| lava 12×8 | 10 | 953,834 | 802,068 | 1.188 | 1.245 | 1.078 | 1.418 |
| cliff 12×4 | 50 | 1,062,953 | 866,362 | 1.224 | 1.295 | 1.094 | 1.514 |
| lava 12×8 | 50 | 2,603,800 | 2,118,618 | 1.229 | 1.299 | 1.099 | 1.518 |
| all 15 cells | 0–50 | | | **1.08–1.23×** | | | 1.17–1.52× |

The full table is in `results/e6/savings.md`.

- **Bit-identical:** 120/120 runs for TDQ and TDQI. The native C model is identical on 450/450 runs.
- **Why the savings are small:** the TD update is ~20 of a dream's 60.5 tokens. The RNG (~17),
  `REMU` (9) and the loads (~10) dominate. TDQ with address operands is *worse* than no fusion
  (0.96–1.01×).
- **Recommendation:** do not build the TD-op circuit. Model a whole-dream unit first.

**Open findings:**
- E6-1: the record cost is assumed, so quote the 1.04–1.30× bracket.
- E6-2: "no TD op can beat it" bounds this interface only.
- E6-3: the dream() share comes from one seed, and the dream-unit estimates are unmodelled, so
  keep them out of tables.

**What we don't know yet:** the whole-dream unit's saving, and the real record cost in a circuit.

---

## Side track: Dreamputer × life sim — **exploration only**

Source: `docs/integration/EXPLORATION.md`, `53b341e`.

The doc explores how Dreamputer could plug into the life-sim game "Main Character" / Slowburn.
That game already follows "the LLM writes, Jev judges, code decides", with exact TypeScript rules.
Running that engine on QwenPU would be "about a million times slower and no more exact".

It recommends option C:
- tiny per-character learners and rule modules (E4-style bandits, E3-style off-screen practice);
- an exact native coordinator;
- a guardrail layer the coordinator can't override (ping budget, quiet hours, care mode, why-log);
- a fact log plus per-character beliefs for gossip;
- E5's direct readout as a long-shot research bet.

It says not to build per-player LoRA, QwenPU as the production engine, or anything rewarded on
retention. Verdict: "native for production; QwenPU for the demo and for the E5 research bet".

Nothing was built, run or spent. Next step proposed, not started: a CPU-only Director v0
simulator (~3–5 days, $0). It has four open product questions for the user (§8).

---

## Review status (`docs/REVIEW.md`, `8cdfb00`)

**Resolved:**
- E1-1 (BLOCKER, the bridge echo) and E1-2, E1-4, E1-5.
- E2-pre-1/2 and E2-3.
- E3-1…E3-11 and all the stage-B infrastructure findings.
- E5-1…E5-15 and E5-17…E5-19 (E5-19 by the λ = 0 control, `f20247d`). **E5-16: pending, run in progress** (KD text model on `job-f19cbabb`).
- The spend-ledger split (`9520854`, `3712473`).

**Open:** listed under each experiment above, plus two on the spend ledger:
- It now discovers every `worktree-dp-*` branch (fixed with this commit).
- It reports headroom from money spent, not from approved caps (still open).

**Validity notes to keep attached:**
- The E1 checkpoint check is teacher-forced.
- E1 speed is 4090-only.
- E3 tools run on `ref.py`, with only practice on the circuit.
- The E5 readout is computed on the host.
- The E5 bars were amended twice before training.

---

## Spend by experiment

From `results/SPEND_TOTAL.md`, regenerated with this commit. It reads all 8 ledgers, skips
subtotal rows, and dedupes rentals by pod.

| Experiment | GPU-h | USD | Cap |
|---|---|---|---|
| E1 + E2 | 2.60 | $0.92 | — |
| E3 | 8.63 | $3.02 | $12 (E3) |
| E4 | 0 | $0 | — |
| E5 | 22.19 | $7.83 | $20 (0.8B phase) |
| E6, life sim, review | 0 | $0 | — |
| **Total logged** | | **$11.77** | **$50 project cap (23.5%)** |
| **Pending: running now, not yet logged** | | Lium at 10:29Z: `job-557fb890` (E3) $0.55; `job-f19cbabb` (E5) $0.51 | |

---

## Timeline (UTC, from commit times)

| When | Branch | What | Commit |
|---|---|---|---|
| 11-01 13:05 | master | Repo set up; phase 1 re-run on CPU | `09e76d4` |
| 11-01 14:27 | review | Independent review of E1 starts | `72de3ab` |
| 11-01 14:53 | master | E1: exact on the executors; checkpoint bridge check (8×5) | `43ad933` |
| 11-01 14:58 | e3 | Worlds, bridge firmware, mirror, harness; CPU verification | `6e32a46`, `f6541d4` |
| 11-01 15:02 | e6 | Fused TD op modelled: 1.08–1.23× | `60c1a35` |
| 11-01 15:23–15:46 | e5 | Design, two review amendments, frozen splits | `438ae73` → `1f4e6ac` |
| 11-01 15:33 | master | E1: 12×8 exact on the checkpoint chip layers | `7bd715e` |
| 11-01 16:14 | e4 | E4 CPU stage | `fd6cfa5` |
| 11-01 16:22 | master | E2 batching; pod removed | `6265e4a` |
| 11-01 17:23 | lifesim | Integration exploration | `53b341e` |
| 11-01 19:00–19:50 | e5 | 0.8B pipeline, readout check, baselines, power gate, S2 lr sweep | `186895e` → `def948b` |
| 11-01 20:01 | e3 | Stage A: 160 practices exact on the circuit | `6eeb231` |
| 11-01 20:05 | e5 | Readout check, all test worlds: 0 mismatches | `3190e70` |
| 11-01 20:10 | e3 | Stage B pilot (5 worlds) | `e5d23ab` |
| 11-01 20:35 | e5 | S2 full on A-dev; fails H5 (LoRA collapse) | `2394792` |
| 11-02 00:14 | e3 | Full job 1 failed (OOM); $1.76 | `6efd163` |
| 11-02 04:46 | e5 | S1, B2, base, zero-shot on A-dev (pre-KD) | `0fc453d` |
| 11-02 04:51 | e5 | KD retrain deviation (§3.1) | `52352de` |
| 11-02 06:07 | e3 | Retry job 1 paused; end rule fixed | `4ce0c2d` |
| 11-02 06:17 | e5 | λ selection: none qualifies, 3.0 by rule | `c5c0c54` |
| 11-02 06:47 | e5 | λ = 0 control | `f20247d` |
| 11-02 07:34 | e3 | Relaunch crashed (OOM in `except`); fixed | `8545715` |
| 11-02 08:52 | e3 | 40-world job setup timed out; E3 at $3.02 | `598ac0d` |
| 11-02 ~10:07 | review | E5-20 agreed, pending the user's choice | `8cdfb00` |
| 11-02 now | — | **Running:** E3 40-world job 1; E5 KD retrains (S2, B2, text model) | pending |
