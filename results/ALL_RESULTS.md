# Dreamputer: all data and results

**Final state, 2026-11-02, local `master` @ `3846705`** (every experiment branch merged; nothing
pushed). This replaces the 10:40Z snapshot, which still showed E3 and E5 as pending, and it folds
in the organizer's final hand-off.

**Copy-and-cite only.** No number here is new. Each one is copied from the file named next to it.
The E3 and E5 numbers were re-checked against `results/e3/REPORT.md`,
`results/e3/stageB_full/summary.json`, `results/e5/VERDICT.md`, `results/e5/bars_s2.json` and
`docs/REVIEW.md`. Where the reviewer's own bootstrap differs from the committed file by
resampling noise, the committed value is used.

Everything runs on Divyansh Agrawal's **QwenPU** / **Qwenputer** (code MIT, weights Apache-2.0),
`vendor/QwenPU` @ `5af1fc0`. The reference machine `chipformer/rv/ref.py` is the spec the
compiled circuit is checked against, token for token.

Explainers:
- https://claude.ai/artifact/4L8Uq8anHKy9NKY8mojpHq
- https://claude.ai/artifact/P7GLT88VEKH1F1tFJW1WaY (short animated version)

---

## Final report

**Question.** Qwenputer compiles an exact RV32 computer into Qwen's own layers. Dreamputer asks:
can skills practised on that inner computer make Qwen better than simply giving it the same
information as text?

**Answer so far: no, not at 0.8B–4B.** The inner computer runs exactly (E1, E3 stage A), and Qwen
can use what it writes (E5 H1: +36.7 pts). But text carrying the same information does as well or
better:
- On E5's hardest questions, the same 32 values as text beat injection by **16.6 pts**.
- E3's practice-vs-text win clears its bar by one world, and that margin is made almost entirely
  of text-condition turns cut off at the 1,536-token cap.

## TL;DR

| Exp | Question | Verdict | Headline (source) |
|---|---|---|---|
| **E1** | Does the phase-1 learner run exactly on the compiled layers, at the projected speed? | **PASS** | Exact on every executor, on both mazes, over full traces (185,338 / 891,580 steps), and on the checkpoint's own chip layers (teacher-forced). 5,078–5,080 tok/s on an RTX 4090, 1.30–1.54× the L4 projection. Not same-GPU. (`RESULTS.md`, `43ad933`, `7bd715e`) |
| **E2** | How many learners run side by side? | **measured** (no pass bar) | 105/105 rows exact in every run. Useful tok/s saturates near B = 32: 24,782 at B = 64 (Triton). 64 skills in 8.7 min vs 42.5 min one at a time (≈ 4.9×, corrected per review E2-1). (`6265e4a`) |
| **E3** | Does practice on the inner computer beat the same experience given as text? (Qwen3.5-4B, 160 held-out worlds) | **PASS, fragile** | 3 vs 2: 0.950 vs 0.794, +0.156 (bar ≥ 0.15), 26/1 discordant, exact McNemar p = 4.2e-7, cost ratios 0.95 (GPU-s) / 0.50 (decode). The margin is 25 worlds against a bar of 24. 24 of the 26 wins are condition-2 turns cut at 1,536 tokens; excluding truncated worlds the gap is +0.8 pts (post hoc). **3b vs 2, the test that Qwen itself used the skill, FAILS** (+0.113). (`results/e3/REPORT.md`, `17c49fa`) |
| **E4** | Does an exact on-machine bandit learn preferences faster than Qwen with text notes? | **CPU stage only; pass bar never evaluated** | `ucb_c025`: 0.806 expected acceptance over the last 200 (oracle 0.850, random 0.281). t80 at 208 interactions; drift recovery in 30 visits / 112 interactions; 780 learner tokens per decision. Exact (native == ref) on all 1,600 reported + 900 dev runs. The Qwen text-memory baseline that defines the pass bar was never run. (`RESULTS-e4.md`, `fd6cfa5`) |
| **E5** | Can Qwen's layers use computer-written skill state without text? (the core question; Qwen3.5-0.8B) | **FAIL** | S2-KD decides (E5-21), n = 300 worlds per split. H1 PASS +36.7 [30.9, 42.5]; H2 FAIL +5.8; H3 FAIL −5.5; H4 FAIL (shuffled +3.0 [0.9, 5.0]); H5 FAIL, KL 0.824 nats; N1/N2 pass (N1 exactly at the bar). **The same 32 values as text beat injection by 16.6 pts [10.8, 21.9].** (`results/e5/VERDICT.md`, `7d9bbc6` / `53bed08`) |
| **E6** | Can a fused TD-update instruction cut learning cost 10–20×? | **negative** (modelling) | Bit-identical in 120/120 configs, but only **1.08–1.23×** fewer trace tokens (bracket 1.04–1.30× over the assumed record cost). Even a free TD op gives at most 1.17–1.52×, because the RNG, `REMU` and loads dominate a dream. Don't build the TD-op circuit. (`results/e6/REPORT.md`, `60c1a35`) |
| Stage 1 | Can Qwen query the whole skill table (gated cross-attention)? | **designed, reviewed, not run** | No open review findings. CPU toy: the gate keeps chat bitwise base (200/200 prompts with a skill loaded; this shows the mechanism only), but no arm learned the lookup (correct ≈ null). Recommended shelved given E5. (`docs/stage1/DESIGN.md`, `7cf017b`) |
| side | Dreamputer × life sim | exploration only | Design doc. Nothing built, run or spent. (`53b341e`) |

**Spend:** **$21.96 of the $50 cap** (`results/SPEND_TOTAL.md`): E1+E2 $0.92, E3 $6.50 of its $12
cap, E5 $14.54 of its $20 cap. No GPUs rented, no open Lium jobs.

**Open options. Each needs the user's approval before any spend:**
1. **E3 larger-token-cap sensitivity rerun** (~$2.50). It needs its own pre-registration (the cap,
   the same rule for all conditions, n) and is reported as a separate check, not a replacement
   verdict.
2. **E3 blind grading** of the 825 exported explanations
   (`results/e3/stageB_full/blind_items.jsonl`, key kept apart).
3. **Stage 1 decisive subset** (X, I-enc, T-full, B3t; ≤ $8, with the stop rule in DESIGN §11).
   The organizer recommends shelving it given E5.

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

## E3. "Let me practice" on hidden-rule worlds — **final: PASS, fragile**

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

**Stage B: real Qwen on 160 held-out worlds — final: PASS, fragile** (`results/e3/REPORT.md`,
`results/e3/stageB_full/summary.json`, `17c49fa`; settings fixed in `PREREGISTRATION.md` before
the run; recomputed from raw episodes by the review, `docs/REVIEW.md` "E3 stage B full run")

Qwen3.5-4B bf16, vLLM 0.32.0, greedy, prefix caching **off** (it failed the pre-registered
identical-transcript check), 1,536 tokens per turn, refill batch 32, worlds 1000–1159, random
glyphs. Four bounded Lium jobs over a fixed world-id partition. **All 18,390 tool calls were
replayed on `ref.py`: 160/160 worlds match.**

| Condition | n | success_any (Wilson 95%) | success_first | ended by truncation | median decode tok |
|---|---|---|---|---|---|
| 1 alone | 160 | 0.494 (0.417–0.570) | 0.438 | 19 (+1 turn limit) | 1,781 |
| 2 experience as text | 160 | 0.794 (0.725–0.849) | 0.731 | **30** | 1,370 |
| 3 practice | 160 | **0.950** (0.904–0.974) | 0.950 | 2 | 690 |
| 3b practice, `act(skill)` blocked | 160 | 0.906 (0.851–0.942) | 0.887 | 11 | 835 |
| 4 restored skill | 160 | 0.919 (0.866–0.952) | 0.912 | 2 (+2 turn limit) | 642 |

Pre-registered comparisons (bar: diff ≥ 0.15, exact McNemar p < 0.05, GPU-s and decode ratios ≤ 2.0):

| | diff | discordant (arm / text) | McNemar p | bootstrap 95% | GPU-s ratio | decode ratio | verdict |
|---|---|---|---|---|---|---|---|
| 3 vs 2 | **0.156** | 26 / 1 | 4.2e-7 | 0.100–0.219 | 0.95 | 0.50 | **PASS** |
| 3b vs 2 | 0.113 | 24 / 6 | 0.0014 | 0.050–0.175 | 0.96 | 0.61 | **FAIL** (below 0.15) |

**Registered wording:** "PASS under the pre-registered rule, fragile: 1 world above the bar, made
of condition-2 turns cut at 1,536 tokens, some possibly converging; the Qwen-side test (3b)
fails."

What the margin is made of (descriptive, not pre-registered; `stageB_full/sensitivity.json`):
- 24 of the 26 practice-only wins are condition-2 episodes ended by a truncated turn (1,536 tokens,
  no tool call); 2 are three failed attempts.
- Excluding every world truncated in either arm: 3 vs 2 is 0.985 vs 0.977 on 130 worlds
  (**+0.8 pts**); 3b vs 2 is 0.984 vs 0.976 on 125 worlds.
- Fragility: the margin is 25 worlds against a bar of 24 (0.15 × 160). One rescued condition-2
  world gives 0.150 (still passes); two give 0.144 (fails).
- The 30 truncated condition-2 turns (`stageB_full/truncated_text_exp.json`): 28 in attempt 1,
  median 733 words, only 4 verbatim loops. In a seeded, non-blind reading of 8: 2 runaways,
  4 circling with no plan in sight, 2 possibly converging. So the cap may have decided the result.
- The budget was fixed on dev, and dev under-predicted condition-2 truncation: 1 of 20 episodes on
  dev, 30 of 160 here (5% vs 19%).
- By split, 3 vs 2: test 0.94 vs 0.77 (100 worlds), testb 0.967 vs 0.833 (60 worlds).
- Explanations (heuristic pair recall, **not** blind-graded): practice 0.525, practice_text 0.537,
  text 0.052, alone 0.126.

**Runs and spend:** the full run cost $2.41. Earlier attempts (OOM, a paused retry, a crashed
relaunch, a setup timeout, two jobs lost at their deadline and re-run) are logged in `REPORT.md`
and `docs/REVIEW.md`. **E3 total: $6.50 of the $12 cap.**

**Open:** no review findings. Not done: blind grading of the 825 explanations; a larger-cap
sensitivity rerun (separate pre-registration and approval); condition 5 (sleep, optional);
stage C (in-circuit episodes in the merged model).

---

## E4. Learning a person's preferences — **CPU stage final; pass bar never evaluated**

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

## E5. Skills read directly from state — **final: FAIL**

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

Condition 5 (trained) was later retrained with KD and evaluated on dev (E5-16, resolved, `8e7e247`); its dev and test numbers are in (e).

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

**(e) Test verdict — final: E5 FAILS as pre-registered** (`results/e5/VERDICT.md`,
`results/e5/bars_s2.json`, `7d9bbc6` / `53bed08`; recomputed from the raw test jsonl by the review)

Rules: under E5-21, S2-KD must pass H1–H5. H4 for S1 is judged against a null skill (E5-20).
Paired differences, 95% cluster bootstrap over worlds (10,000 resamples), **n = 300 worlds per
test split**. Integrity: `git diff 227419c 7d9bbc6 -- code/ docs/` is empty (bars, recipes and
analysis untouched after the test), and all 34 test evals in `test_eval_log.jsonl` come from
`227419c`, logged after the power gate.

S2-KD (decides E5):

| bar | result | value [95% CI] | needed |
|---|---|---|---|
| H1 T4 binding, held-out worlds, correct − none | **pass** | +36.7 [30.9, 42.5], n = 278 | ≥ +15, CI > 0; and correct > B1 (+38.1) |
| H2 T2 held-out mechanic, seen&differs | **FAIL** | +5.8 [4.3, 7.4], n = 981 | ≥ +10 |
| H3 correct − B3 | **FAIL** | held-out-mechanic pairs −5.5 [−6.9, −4.1]; held-out-world T2 +1.1 [0.3, 1.8] | both CI > 0 |
| H4 wrong/shuffled − none, 12 tests | **FAIL** | mech:shuffled:T2 +3.0 [0.9, 5.0] | every upper CI < 3.67 |
| H5 text KL at r = 0 | **FAIL** | KL 0.824 nats, top-1 0.663 | ≤ 0.02 and ≥ 0.97 |
| N1 T1 held-out worlds | pass | +20.004 (982/4909) [18.7, 21.3], exactly at the bar | ≥ +20 |
| N2 T1 held-out mechanic | pass | +17.9 [16.5, 19.4] | CI > 0 |

**Headline, reported beside H1 with no bar:** condition 5 (the same readout as text, its own LoRA)
minus S2-KD on T4 binding, held-out worlds = **+16.6 [10.8, 21.9]** (`bars_s2.json`
`correct_minus_text` = −0.1655 [−0.2194, −0.1079]; the review's own bootstrap gave [11.2, 21.9]).
Dev showed the same: 0.652 vs 0.473, +17.9 [10.9, 25.0].

S1-KD (secondary, not counted): H1 FAIL +7.6 [4.7, 10.8]; H2 pass +28.8 [24.1, 33.2]; H3 FAIL
−1.3 [−3.2, 0.5]; H4 FAIL (3 of 12 over the margin, all T2); H5 pass (bitwise base at r = 0);
N1 +51.8, N2 +40.0.

Test accuracies, held-out worlds / held-out mechanic:

| model / cond | T1 | T2 | T2 s&d | T4 binding |
|---|---|---|---|---|
| S2 correct | .964 / .878 | .973 / .710 | .999 / .498 | .381 / .283 |
| S2 none | .764 / .699 | .842 / .562 | .866 / .439 | .014 / .072 |
| Condition 5 text | .975 / .933 | .978 / .768 | .999 / .586 | .547 / .555 |
| B2 (practice log as text) | .853 / .770 | .879 / .659 | .923 / .438 | .320 / .331 |
| B3 (readout MLP) | .885 / .820 | .963 / .752 | 1.0 / .553 | – |
| Base Qwen | .417 / .445 | .248 / .262 | .247 / .252 | .004 / .003 |

**Reading:**
- The injected state carries usable, state-specific information on held-out worlds (H1 +36.7;
  wrong and shuffled readouts hurt there).
- It transfers poorly to the held-out mechanic (H2), never beats a small MLP reading the same
  numbers (H3), and on teleport worlds acts partly as a generic "a skill exists" signal
  (shuffled − none +3.0; wrong − none +1.3 [−0.8, 3.4]).
- Writing the same readout as text works better and is simpler.
- At this scale (0.8B, LoRA r16, KD λ = 3) the LoRA damages ordinary text (H5). Samples: injected
  skills steer unrelated chat ("Move 1, Move 2…"); S2-none and B2 say "the capital of Canada is
  Toronto"; repetition loops (`results/e5/pretest_report.md`).
- S1 (projection only, frozen Qwen) keeps chat exact and transfers to the new mechanic (H2 +28.8)
  but barely helps planning (H1 +7.6).

**Limitations (stated in VERDICT.md):**
- §6.3: S2-none beats base on the held-out mechanic (T1 +25.4 [23.4, 27.4]). This compares a
  task-trained model with untrained base, and teleport never appears in training with glyphs
  random per world, so it can't be held-out-mechanic leakage. The proper detector, the map-only
  glyph probe, was not built.
- No live circuit run (§5.4): readouts were computed on the host and checked against RV32
  `write_readout` on `ref.py`. This result says nothing about live-circuit injection.
- Not built: per-condition prompt-byte hashes (§6.6); test-text hashes beyond the world-level
  layout hash (§6.7). Fold B (held-out ice) was not run.

**Spend:** test $0.77; **E5 total $14.54 of the $20 cap.** No open review findings.

---

## Stage 1. Queryable skill tokens — **designed and reviewed, not run**

Source: `docs/stage1/DESIGN.md` (`7cf017b`), review in `docs/REVIEW.md` ("Stage 1 design").

- **Idea:** instead of E5's constant nudge of the current state's 32 values, put the whole learned
  table in front of Qwen as rows it can attend to: one row per reachable state (A-dev: median 39
  rows, max 76), via gated cross-attention. The gate keeps chat bit-identical to base when the
  skill isn't relevant.
- **Controls at equal information:** I-enc (X's encoder feeding E5's projection), I-full, T-full
  (the whole table as text, median 2,949 tokens), B1c, B3t.
- **CPU toy (`results/stage1/proto_seed0.json`):** with the gate closed or no skill, logits are
  bitwise base. After training, the MLP gate stays closed on 200/200 chat prompts with a skill
  loaded, all bitwise base. Those chat tokens come from a disjoint id range, so this shows the
  mechanism, not real-prompt selectivity. Forced open, KL is 0.029. **No arm learned the lookup
  task** (correct ≈ null): a null result for addressing.
- **Stop rule (§11):** after X's dev eval, task L fails if correct − shuffled_rows has a lower CI
  ≤ 0, or correct − null < +10 pts. If it fails, no other arm runs and no test split is touched.
- **Cost:** decisive subset (X, I-enc, T-full, B3t) ≈ 15–22 GPU-h ≈ $5–8; full plan ≈ $12–17.
  Nothing has run. Recommended shelved given E5.

---

## E6. A learning instruction (modelling) — **final: negative**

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

## Review status (`docs/REVIEW.md`, final at `e5100a0`)

**No open findings blocking any verdict.** Resolved since the 10:40Z snapshot: E5-16 (condition 5
trained and evaluated), E5-20 (S1's H4 judged against a null skill), E5-21 (S2-KD decides E5),
and every E3 stage-B finding. The Stage 1 design has no open findings (`7cf017b`).

**Still open, non-blocking:**
- E4-1…E4-5 (listed under E4); they matter only if E4's GPU stage is ever run.
- E6-1…E6-3 (listed under E6).
- The spend ledger reports headroom from money spent, not from approved caps.

**Validity notes to keep attached:**
- The E1 checkpoint check is teacher-forced, and E1 speed is 4090-only.
- E3's interaction tools run on `ref.py` / its bit-exact mirror; only practice ran on the circuit.
- E3's explanations are not blind-graded; the pair score is a heuristic.
- The E5 readout is computed on the host, not tapped live from the circuit.
- The E5 bars were amended twice before training, and KD retraining was a documented deviation
  (§3.1), all before any test evaluation.

---

## Spend by experiment

From `results/SPEND_TOTAL.md` (`code/spend_total.py`; reads every ledger, skips subtotal rows,
dedupes rentals by pod and job id).

| Experiment | GPU-h | USD | Cap |
|---|---|---|---|
| E1 + E2 | 2.60 | $0.92 | — |
| E3 | 18.94 | $6.50 | $12 (E3) |
| E4 | 0 | $0 | — |
| E5 | 41.29 | $14.54 | $20 (0.8B phase) |
| E6, Stage 1, life sim, review | 0 | $0 | — |
| **Total** | | **$21.96** | **$50 project cap (43.9%)** |

No open rentals. Headroom $28.04.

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
| 11-02 10:35 | e5 | KD retrain (λ = 3): S1, S2, B2 full runs | `0795012` |
| 11-02 12:04 | stage1 | Stage 1 design: stop rule added; no open findings | `7cf017b` |
| 11-02 14:28 | e5 | Condition 5 (text) KD run and dev eval (E5-16) | `8e7e247` |
| 11-02 14:30 | e3 | **Stage B full run, 160 worlds: 3 vs 2 PASS (narrow), 3b vs 2 FAIL** | `45d28dc` |
| 11-02 14:33 | e3 | Truncation inspection; verdict wording "PASS, fragile" adopted | `4686d03`, `17c49fa` |
| 11-02 14:42 | e5 | Pre-test report; test evals start after the power gate | `227419c` |
| 11-02 15:20 | e5 | **Pre-registered test verdict: E5 FAILS** | `7d9bbc6`, `53bed08` |
| 11-02 15:23 | master | All branches merged; spend $21.96 of $50 | `51da404`, `e5100a0` |
| 11-02 16:21 | master | Final merge of the review branch | `3846705` |
