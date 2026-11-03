---
title: "Just Write It Down: Pre-registered Tests of Whether a Language Model Gains from Skills Learned on an Exact Inner Computer"
author: "nikshepsvn"
date: "Draft, 2026-11-03"
---

**Status: working draft.** Every number is copied from a committed result file in this repository
(`results/ALL_RESULTS.md` indexes them). Nothing here is new data.

## Abstract

Recent work compiles an exact RV32IM CPU into the weights of a pretrained language model
(Qwenputer: Qwen3.5-4B, with RAM held in Gated DeltaNet state). We ask whether skills *learned* on
such an inner computer make the language model better than simply giving it the same information
as text. We run small learners (tabular Dyna-Q, bandits) as firmware on the compiled circuit and
test two routes from the computer to the model, each under a pre-registered pass bar.

(1) **Practice vs experience-as-text** (Qwen3.5-4B, 160 held-out gridworlds with hidden
mechanics). Practising on the inner computer beats the same interaction budget given as episode
logs: 0.950 vs 0.794 success, +0.156 against a bar of +0.15, exact McNemar p = 4.2e-7. The pass is
fragile. The margin is one world above the bar, 24 of the 26 discordant wins are text-condition
turns cut off at the 1,536-token cap, and excluding truncated worlds the gap is +0.8 points. The
control that isolates the model's own use of the skill fails (+0.113).

(2) **Latent injection vs text** (Qwen3.5-0.8B, 300 held-out worlds per split). A 32-value skill
readout written by the computer is projected into the residual stream (plus LoRA, with a KD term
for text fidelity). The injected state is used: +36.7 points on a constraint-composition task
[30.9, 42.5]. But the pre-registered test fails on four of five headline bars, and **the same 32
values written as text beat injection by 16.6 points [10.8, 21.9]**.

The inner computer is exact throughout (every trace and every tool call matches the reference
machine). What does not hold up, at this scale, is any advantage for a non-text channel. Total
compute cost: $21.96.

## 1. Introduction

A transformer can be made to run an exact program: Tracr compiles RASP programs into weights,
looped transformers can emulate a computer, and Percepta's transformer-vm runs WebAssembly.
Qwenputer (Agrawal, 2026) goes further. It compiles a full RV32IM CPU into a *pretrained* model,
Qwen3.5-4B, keeping RAM in the Gated DeltaNet recurrent state, and lets the model call the CPU
through its ordinary tool-call format. It reports exact arithmetic with no post-training.

An exact inner computer invites a stronger idea than calculation. The computer could *learn*:
run a small reinforcement learner on a hidden-rule task, keep the learned table in its RAM, and
hand the result to the language model. If the hand-off avoided text, for example by reading the
learned state directly into the model's activations, the model might gain a skill without the
cost and lossiness of describing it.

We test this idea and find little support for it at 0.8B–4B. Our contributions are:

1. **Firmware learners on a compiled CPU, verified exact.** Dyna-Q and contextual bandits run as
   RV32 firmware on Qwenputer's circuit and match the reference machine on every step of every
   trace (up to 891,580 steps), including 160 batched practice runs of ~770k tokens each.
2. **A pre-registered practice-vs-text test (E3).** It passes narrowly, and we show the margin
   comes almost entirely from text-condition truncation, a known evaluation confound.
3. **A pre-registered latent-injection test against an equal-information text baseline (E5).**
   It fails. The text baseline wins by 16.6 points, and injection also damages ordinary text.
   To our knowledge this is the first test of injecting an exact inner computer's state into a
   language model against the same information as text.
4. **The full process in the open:** pre-registrations, deviations, an independent review log,
   integrity checks and a $21.96 spend ledger.

## 2. Related work

**Compiled and neural executors.** Tracr (Lindner et al., 2023); looped transformers as
programmable computers (Giannou et al., 2023); Percepta, "Can LLMs Be Computers?" (2026), a
standalone WebAssembly executor whose stated next step is wiring it to an LLM; Tracr-injection
(ACL Findings 2025), which distils RASP algorithms into a pretrained model's residual stream with
no text baseline; Neural Comprehension (2023); neurally compiled libraries (Saldyt &
Kambhampati, 2024). Qwenputer is the substrate for all our experiments. Our addition is learning
firmware on top of it and controlled tests of the hand-off to the model.

**Latent vs text conditioning.** Findings are mixed. Latent channels match or beat text in
several settings: soft injection of task embeddings (arXiv 2507.20906), Cartridges (trained KV
caches; ICLR 2026), activation-vector prompt compression (arXiv 2607.08399) and Doc-to-LoRA
(arXiv 2602.15902). Text wins on fine-grained content: soft prompt compression loses numbers,
dates and multi-hop facts (Łajewska et al., EMNLP Findings 2025). E5 sits on the second side. The
format of an information-equivalent text also matters (HyperWorld, arXiv 2609.00002). We used
one text format, which is a limitation.

**Token caps as a confound.** Output-length caps can decide model comparisons: "The Coupling Tax"
(arXiv 2605.07686), "Mind the Cap" (arXiv 2608.04160; gaps swing by up to 57 points with the
cap), budget-dependent rankings (arXiv 2608.12150) and a strict output-length study at EMNLP 2025.
E3 is an instance of this confound, not a discovery of it.

**Practice and in-context RL.** In-context RL and algorithm distillation; "Yes, Q-learning helps
offline in-context RL" (RLJ 2026); PARL (arXiv 2510.21306); Cogito ergo ludo (arXiv 2509.25052);
in-context training (arXiv 2605.20477). We know of no direct comparison of practising on an inner
computer against the same experience given as text.

## 3. Setup

### 3.1 The inner computer

We use QwenPU / Qwenputer (`vendor/QwenPU` @ `5af1fc0`; code MIT, weights Apache-2.0). The
reference machine `ref.py` is the specification. The compiled circuit (13 layers in the QwenPU
"vx" variant) is checked against it token for token. Firmware is C compiled for RV32IM, and
ELFs are pinned by SHA-256.

**E1: exactness and speed.** The phase-1 Dyna-Q learner (lava mazes 8×5 and 12×8, 10 dreams per
step) runs exactly on every executor over full traces (185,338 and 891,580 steps), at 5,078–5,080
tok/s on an RTX 4090 (fused executor). It is also exact on the checkpoint's own chip layers over
the bridge stream (185,540 and 891,904 positions, teacher-forced).

**E2: batching.** All 105 rows are exact in every run. Useful throughput saturates near B = 32
(24,782 tok/s at B = 64, Triton), so 64 skills train in 8.7 minutes instead of 42.5 minutes
sequentially.

### 3.2 Worlds

A gridworld generator with hidden mechanics: ice (slide until blocked), one-way cells,
teleporter pairs, lava, and key + door. The model sees the map and the goal but not the rules.
Glyphs are randomised per world, so a symbol carries no fixed meaning. A plan read naively off the
map fails on 111 of the 160 held-out E3 worlds.

## 4. E3: practice vs experience-as-text

### 4.1 Design

The model (Qwen3.5-4B, bf16, vLLM, greedy) interacts with each world through bridge firmware
tools: `practice`, `act`, `explain_skill`, `save_skill`, `load_skill`. An episode runs until the
first success or three failed attempts. Conditions on the same 160 held-out worlds:

| # | Condition | What the model gets |
|---|---|---|
| 1 | alone | the map; k = 3 attempts with success/failure feedback |
| 2 | experience as text | the same interaction budget the learner uses, as episode logs in context (the key baseline) |
| 3 | practice | the inner learner practises (800 moves, 10 dreams per step), then the model acts through the learned skill and explains it |
| 3b | practice, `act(skill)` blocked | as 3, but the model must play from the skill's text explanation itself |
| 4 | restored | a fresh session loads a saved skill; no practice |

Practice ran on the compiled circuit: 160 worlds, batch 32, 120.5M useful trace tokens, every
batch exact with skill blocks read back bit-identical. Interaction tools ran on `ref.py` or a
byte-identical mirror (6,846/6,846 responses identical). All 18,390 tool calls in the final run
were replayed on `ref.py`, and all 160 worlds match.

**Pre-registered bar** (fixed before the run): condition 3 beats condition 2 on per-world
success by ≥ 0.15, exact McNemar p < 0.05, and median GPU-seconds and decode-token ratios ≤ 2.0.
The same bar applies to 3b vs 2, which is the test that the model itself used the skill. A turn
that hits the 1,536-token cap without a tool call ends the episode as a failure, under the same
rule in every condition.

### 4.2 Results

| Condition | Success (Wilson 95%) | Ended by truncation | Median decode tokens |
|---|---|---|---|
| 1 alone | 0.494 (0.417–0.570) | 19 | 1,781 |
| 2 experience as text | 0.794 (0.725–0.849) | **30** | 1,370 |
| 3 practice | **0.950** (0.904–0.974) | 2 | 690 |
| 3b practice, act blocked | 0.906 (0.851–0.942) | 11 | 835 |
| 4 restored skill | 0.919 (0.866–0.952) | 2 | 642 |

| Comparison | Diff | Discordant | McNemar p | Bootstrap 95% | Cost ratios (GPU-s / decode) | Verdict |
|---|---|---|---|---|---|---|
| 3 vs 2 | +0.156 | 26 / 1 | 4.2e-7 | 0.100–0.219 | 0.95 / 0.50 | **PASS** |
| 3b vs 2 | +0.113 | 24 / 6 | 0.0014 | 0.050–0.175 | 0.96 / 0.61 | **FAIL** |

### 4.3 What the margin is made of

These analyses are descriptive and were not pre-registered.

- 24 of the 26 practice-only wins are condition-2 episodes ended by a truncated turn. The other 2
  are three failed attempts.
- Excluding every world truncated in either arm, 3 vs 2 is 0.985 vs 0.977 on 130 worlds:
  **+0.8 points**.
- The margin is 25 worlds against a bar of 24 (0.15 × 160). Rescuing one condition-2 world gives
  0.150, which still passes. Rescuing two gives 0.144, which fails.
- Of the 30 truncated condition-2 turns, 28 occur in attempt 1, with a median of 733 words and
  only 4 verbatim loops. In a non-blind reading of 8 of them, 2 were runaways, 4 were circling
  with no plan in sight, and 2 were possibly converging. The cap may have decided the result.
- The cap was fixed on dev data, which under-predicted condition-2 truncation (5% on dev, 19% on
  test).

The registered verdict is "PASS under the pre-registered rule, fragile". The honest reading is
that practice and text-experience reach similar success when the text condition is allowed to
finish. Practice does so with about half the decode tokens.

## 5. E5: latent injection vs text

### 5.1 Design

**Readout.** After every environment step, the firmware writes a 34-word block: a 2-word header
plus K = 32 Q12 fixed-point values for the agent's current state. The values are Q(s, a), the
learned model's dx/dy, reward, seen flags, terminal flags and one-step lookahead. Everything
comes from the learner's own experience, and nothing reads the true rules.

**Injection.** `P_l(r) = W_out,l · silu(W_in · r)` is added to the residual stream at layers
{0, 8, 16} at every token. It has 794,624 parameters, is bias-free and has a zero-initialised
output, so P(0) = 0 and the untrained model is exactly base Qwen3.5-0.8B. Arms:

- **S1:** P only, with Qwen frozen.
- **S2:** P plus LoRA r = 16 on all 150 linear maps (10.2M parameters), with 20% readout dropout,
  so "no skill" is the same weights with r = 0. **S2 decides the experiment.**
- **Condition 5 (primary contrast):** the same 32 values written as text, with its own equally
  tuned LoRA.
- **Baselines:** B0 base Qwen; B1 the computer's greedy policy; B2 the raw practice log as text
  (trained); B3 a small readout-only MLP.

**Tasks.**

- T1 act (closed loop): choose the next move.
- T2 consequences: "if you move right from (x, y), what happens?" The distractors include the
  outcome the naive rules predict.
- T4 compose: "reach the goal but never step on (x, y)", a constraint given only in text.

**Splits and evaluation.** About 6,000 training worlds with two practised skills each. Teleport
is held out entirely. Each test split has 300 worlds: held-out worlds and held-out mechanic.
Test conditions: none / correct / wrong / shuffled readout. Statistics are per-decision accuracy
with a 95% cluster bootstrap over worlds (10,000 resamples).

**Pre-registered bars** (all must hold):

- **H1:** T4 on the constraint-binding subset, held-out worlds, correct − none ≥ +15.
- **H2:** T2 on held-out-mechanic pairs the learner saw and whose outcome differs from the naive
  rules, ≥ +10.
- **H3:** correct beats the readout-only MLP on T2.
- **H4:** wrong − none and shuffled − none each have an upper CI below a dev-set margin
  (+3.67 points).
- **H5:** ordinary text is preserved with no skill loaded: KL ≤ 0.02 nats and top-1 ≥ 0.97 on
  16 prompts.

**Deviations, all before any test data was seen.** The bars were amended twice after review. An
S2 run on dev collapsed ordinary text (KL 14.0 nats), so all arms were retrained with a KD term
λ·KL(base ‖ model), with λ = 3 chosen by a pre-stated rule (no λ met the bar). The readout was
computed on the host and verified against the firmware's `write_readout` on `ref.py`: 0
mismatches over all 3,000 test worlds. It was not tapped live from the circuit (§7). Integrity:
the code and docs diff between the pre-test commit and the verdict commit is empty, and all 34
test evaluations are logged after the power-gate commit.

### 5.2 Results

S2-KD, the deciding arm:

| Bar | Result | Value [95% CI] | Needed |
|---|---|---|---|
| H1 T4 binding, held-out worlds | pass | +36.7 [30.9, 42.5] | ≥ +15 |
| H2 T2 held-out mechanic, seen & differs | **FAIL** | +5.8 [4.3, 7.4] | ≥ +10 |
| H3 correct − readout MLP | **FAIL** | −5.5 [−6.9, −4.1] on held-out-mechanic pairs | CI > 0 |
| H4 wrong/shuffled − none | **FAIL** | shuffled, T2, held-out mechanic: +3.0 [0.9, 5.0] | upper CI < 3.67 |
| H5 text fidelity, no skill loaded | **FAIL** | KL 0.824 nats, top-1 0.663 | ≤ 0.02, ≥ 0.97 |
| N1 T1 held-out worlds | pass | +20.0 [18.7, 21.3] | ≥ +20 |
| N2 T1 held-out mechanic | pass | +17.9 [16.5, 19.4] | CI > 0 |

**Headline:** on T4 binding, held-out worlds, condition 5 (text) minus S2 (injection) is
**+16.6 points [10.8, 21.9]**. Dev showed the same: +17.9 [10.9, 25.0].

Test accuracies (held-out worlds / held-out mechanic):

| Model / condition | T1 | T2 | T2 seen & differs | T4 binding |
|---|---|---|---|---|
| S2, correct readout | .964 / .878 | .973 / .710 | .999 / .498 | .381 / .283 |
| S2, no readout | .764 / .699 | .842 / .562 | .866 / .439 | .014 / .072 |
| **Condition 5, readout as text** | **.975 / .933** | **.978 / .768** | **.999 / .586** | **.547 / .555** |
| B2, practice log as text | .853 / .770 | .879 / .659 | .923 / .438 | .320 / .331 |
| B3, readout-only MLP | .885 / .820 | .963 / .752 | 1.0 / .553 | – |
| B0, base Qwen | .417 / .445 | .248 / .262 | .247 / .252 | .004 / .003 |

S1 (projection only, Qwen frozen; secondary, not counted) keeps text exact (bitwise base with no
skill loaded) and transfers to the held-out mechanic (H2 +28.8 [24.1, 33.2]), but it barely helps
planning (H1 +7.6 [4.7, 10.8]).

### 5.3 Reading

- **The channel carries information.** Injection lifts T4 binding from 1.4% to 38.1%, and wrong
  or shuffled readouts hurt on held-out worlds. The model is not ignoring the vector.
- **It is a worse channel than text.** Text with the same 32 values wins on every column, and by
  the most on T4 (the planning task) and on the held-out mechanic.
- **It adds little beyond a lookup.** A small MLP reading the same numbers beats the injected
  model on held-out-mechanic consequences (H3).
- **It is partly a generic "a skill is present" signal.** On teleport worlds a shuffled readout
  still helps (+3.0).
- **It costs text fidelity.** Even with KD, the LoRA shifts ordinary chat (KL 0.82 nats). In
  samples, injected skills steer unrelated chat into move lists. The projection-only arm avoids
  this but gives up most of the planning gain.

## 6. Other results (brief)

- **E4, preference learning (CPU stage only).** A UCB contextual bandit in fixed point on the
  reference machine reaches 0.806 acceptance over the last 200 interactions (oracle 0.850, random
  0.281) and recovers from preference drift in a median of 112 interactions. Native and reference
  runs agree on all 2,500 runs. The pass bar needs a model-with-text-notes baseline that was
  never run, so we draw no conclusion.
- **E6, a fused learning instruction (modelling).** A fused TD-update RV32 instruction is
  bit-identical across 120 configurations but cuts trace tokens only 1.08–1.23×. Even a free TD
  op gives at most 1.17–1.52×, because random-number generation, `REMU` and loads dominate a
  dream step. We recommend against building it.

## 7. Limitations

- **Scale.** E5 used 0.8B with LoRA r16. A larger model, or a better-shaped injection, might
  close the gap. A planned queryable-table variant (gated cross-attention over the whole skill
  table) was designed and reviewed, but its CPU prototype did not learn the lookup and it was not
  run.
- **Not merged, not live.** In E5 the computer runs alongside the model, and the readout was
  computed on the host from the firmware's state (bit-identical to `write_readout` on `ref.py`),
  not tapped from the circuit per token. Because the tap is exact, we expect identical numbers,
  but the live run was not done. Our negative result concerns the injection channel, not where
  its input came from.
- **Single text format.** Condition 5 uses one serialisation of the 32 values. Format effects at
  equal information are known (HyperWorld), and a worse format could narrow the gap.
- **E3 is cap-sensitive.** A larger-cap rerun would need its own pre-registration and was not
  done. The 825 explanations were scored by a heuristic, not blind-graded.
- **E3's interaction tools** ran on the reference machine or its byte-identical mirror. Only
  practice ran on the circuit.
- **One fold.** E5's second held-out mechanic (ice) was not run.

## 8. Conclusion

An exact computer inside a language model can learn, and its learning can be verified to the
token. Within what we tested, though, the best way to give the model what the computer learned
was to write it down. Practice beat text-experience only through a token cap, and injection lost
to text carrying the same numbers. We report these as pre-registered results. They give a
concrete baseline, "the same information as text", that future latent-skill methods should beat.

## Acknowledgements

All experiments run on Divyansh Agrawal's QwenPU / Qwenputer. The compiled circuit, the bridge,
the reference machine and the text-check tooling are his work.

## Reproducibility and cost

All code, firmware, pre-registrations (`results/e3/PREREGISTRATION.md`, `docs/e5/DESIGN.md`), the
review log (`docs/REVIEW.md`) and raw results are in the repository. The total GPU spend was
**$21.96** (E1+E2 $0.92, E3 $6.50, E5 $14.54) on rented RTX 4090s (`results/SPEND_TOTAL.md`).

## References

- Agrawal, D. (2026). Qwenputer / QwenPU. divagr.com/blog/qwenputer.md.
- Eyuboglu, S. et al. (2026). Cartridges. ICLR 2026.
- Giannou, A. et al. (2023). Looped Transformers as Programmable Computers. ICML 2023.
- Lindner, D. et al. (2023). Tracr: Compiled Transformers as a Laboratory for Interpretability. NeurIPS 2023.
- Łajewska, W. et al. (2025). arXiv 2503.19114. EMNLP Findings 2025.
- Percepta (2026). Can LLMs Be Computers?
- Saldyt, L. & Kambhampati, S. (2024). Neurally compiled libraries.
- Tracr-injection (2025). ACL Findings 2025.
- Neural Comprehension (2023).
- arXiv 2507.20906 (SITE); 2607.08399; 2602.15902 (Doc-to-LoRA); 2609.00002 (HyperWorld);
  2605.07686 (The Coupling Tax); 2608.04160 (Mind the Cap); 2608.12150; 2510.21306 (PARL);
  2509.25052 (Cogito ergo ludo); 2605.20477 (In-context Training).

*Reference details (full author lists, titles, venues) still need checking before submission.*
