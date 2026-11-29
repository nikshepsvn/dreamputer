<p align="center">
  <img src="assets/readme/hero.png" width="100%" alt="Dreamputer. Just Write It Down: pre-registered tests of whether a language model gains from skills learned on an exact computer inside its own weights. Headline: writing the computer's 32 values as text beat injecting them into the model by 16.6 points. Beside it, the 12 by 8 lava maze with the learner's 20-step greedy route in green.">
</p>

<p align="center">
  <a href="docs/paper/paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-2e6b45" alt="Paper (PDF)"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-1b1c19" alt="Licence: MIT"></a>
  <a href="https://divagr.com/blog/qwenputer.md"><img src="https://img.shields.io/badge/built%20on-Qwenputer-a8452e" alt="Built on Qwenputer"></a>
  <a href="challenge/README.md"><img src="https://img.shields.io/badge/open%20baseline-Beat%20text-5b5a55" alt="Open baseline: Beat text"></a>
</p>

# Dreamputer

Dreamputer tests whether a language model gains from skills learned on an exact computer compiled
into its own weights. It is built on Divyansh Agrawal's
[QwenPU / Qwenputer](https://divagr.com/blog/qwenputer.md), an RV32IM CPU compiled into Qwen3.5-4B
with RAM held in Gated DeltaNet state. Dreamputer runs small learners (Dyna-Q, bandits) as firmware
on that circuit. It then tests, under pre-registered pass bars, whether what they learn helps Qwen
more than the same information given as text.

**Paper:** [`docs/paper/paper.pdf`](docs/paper/paper.pdf), "Just Write It Down:
Pre-registered Tests of Whether a Language Model Gains from Skills Learned on an Exact Inner
Computer".

**Bottom line:** the inner computer is exact and can learn. At 0.8B–4B, though, the best way to
give Qwen what it learned was to write it down as text.

## Headline results

<p align="center">
  <img src="assets/readme/e5_text_vs_injection.png" width="100%" alt="E5 bar chart, T4 binding episodes solved on held-out worlds with Qwen3.5-0.8B, 278 episodes each: the 32 values as text 54.7%, the 32 values injected 38.1%, practice log as text 32.0%, injection arm with no readout 1.4%, base Qwen 0.4%. Text minus injection is +16.6 points, 95% CI 10.8 to 21.9.">
</p>

E5 is the core question: can Qwen's layers use computer-written skill state without text? It
**fails** as pre-registered. The injected state does carry usable information, but the same 32
values written as one line of text, with a LoRA of the same size, do better.

<p align="center">
  <img src="assets/readme/e3_practice_vs_text.png" width="100%" alt="E3 chart, Qwen3.5-4B on 160 held-out worlds. All worlds: practice 95.0% (95% CI 90.4 to 97.4), text 79.4% (72.5 to 84.9), a gap of +15.6 points against a pre-registered bar of +15.0. On the 130 worlds where neither arm had a turn cut at the 1,536-token cap: practice 98.5%, text 97.7%, a gap of +0.8 points.">
</p>

E3 asks whether practice on the inner computer beats the same experience given as text. It
**passes, but fragile**: the margin is 25 worlds against a bar of 24, and 24 of the 26
practice-only wins are text-condition turns cut at the 1,536-token cap. The Qwen-side control (3b,
practice played from text) fails its bar.

## The seven experiments

<p align="center">
  <img src="assets/readme/ladder.png" width="100%" alt="Status strip of the seven experiments. E1 exactness and speed: pass. E2 batching: measured, no bar. E3 practice versus text: pass, fragile. E4 on-machine bandit versus text notes: no verdict. E5 injected skill state: fail. E6 fused TD-update instruction: negative. Stage 1 gated cross-attention: not run.">
</p>

| Exp | Question | Verdict |
|---|---|---|
| E1 | Does the learner run exactly on the compiled layers, at the projected speed? | **PASS**: exact over full traces (up to 891,580 steps), 5,078 tok/s on a 4090 |
| E2 | How many learners run side by side? | measured: saturates near B = 32; 64 skills in 8.7 min |
| E3 | Does practice on the inner computer beat the same experience as text? (Qwen3.5-4B, 160 held-out worlds) | **PASS, fragile**: 0.950 vs 0.794, but the margin comes from text turns cut at the token cap; the Qwen-side control (3b) fails |
| E4 | Does an on-machine bandit learn preferences faster than Qwen with text notes? | closed, no verdict: the CPU stage ran (0.806 acceptance, oracle 0.850); the bar needs a text-notes baseline that was not run |
| E5 | Can Qwen use computer-written skill state injected without text? (Qwen3.5-0.8B) | **FAIL**: the same 32 values as text beat injection by 16.6 pts [10.8, 21.9] |
| E6 | Does a fused TD-update instruction cut learning cost 10–20×? | negative: 1.08–1.23× |
| Stage 1 | Can Qwen query the whole skill table through gated cross-attention? | closed, not run: designed and reviewed, then dropped after E5 failed and its CPU prototype did not learn the lookup |

**Status: complete.** Every experiment above has a final verdict or is closed, and no further runs are
planned here. Design documents and pre-registrations are kept exactly as they were written, so they
still contain questions and plans that the results later settled.

## Findings

<table>
<tr>
<td width="50%" valign="top">

### +16.6 pts for text
**Text beat injection (E5, FAIL).** On the hardest questions (T4 binding, held-out worlds), the
same 32 values as text beat injecting them by 16.6 points, 95% CI [10.8, 21.9]. Injection did
carry information (+36.7 over no readout), but transferred poorly to the held-out mechanic and
never beat a small MLP reading the same numbers.

<sub>[`results/e5/bars_s2.json`](results/e5/bars_s2.json) · [`results/e5/VERDICT.md`](results/e5/VERDICT.md)</sub>

</td>
<td width="50%" valign="top">

### 0.950 vs 0.794
**Practice beat text, narrowly (E3, PASS, fragile).** +0.156 against a pre-registered bar of
0.15. Excluding every world truncated in either arm, the gap is +0.8 pts (post hoc). The test that
Qwen itself used the skill (3b vs 2) fails at +0.113.

<sub>[`results/e3/REPORT.md`](results/e3/REPORT.md) · [`results/e3/stageB_full/summary.json`](results/e3/stageB_full/summary.json)</sub>

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 891,580 steps, exact
**The inner computer is exact (E1, PASS).** Every executor matched the reference machine over full
traces of 185,338 and 891,580 steps, at 5,078 tok/s on an RTX 4090. The checkpoint check is
teacher-forced, and speed was measured on a 4090 only.

<sub>[`RESULTS.md`](RESULTS.md) · [`results/ALL_RESULTS.md`](results/ALL_RESULTS.md) (E1)</sub>

</td>
<td width="50%" valign="top">

### 1.08–1.23×, not 10–20×
**A learning instruction does not pay (E6, negative).** A fused TD-update op is bit-identical in
120/120 configs but saves little: the RNG, `REMU` and loads dominate a dream. Even a free TD op
gives at most 1.17–1.52×. Don't build the TD-op circuit.

<sub>[`results/e6/REPORT.md`](results/e6/REPORT.md) · [`results/e6/savings.md`](results/e6/savings.md)</sub>

</td>
</tr>
</table>

### Cost and scale

| | |
|---|---|
| **Total GPU spend** | **$21.96** of the $50 project cap, on rented RTX 4090s: E1+E2 $0.92, E3 $6.50, E5 $14.54 |
| **Practice on the circuit** | 160 batched practice runs, 120,477,583 trace tokens, all exact |
| **Tool calls replayed** | all 18,390 tool calls from the Qwen run (E3) replayed identically on `ref.py`, 160/160 worlds |
| **Batching** | 64 skills in 8.7 min side by side (B = 64) vs 42.5 min one at a time on the fused executor |

<sub>Sources: [`results/SPEND_TOTAL.md`](results/SPEND_TOTAL.md), [`results/ALL_RESULTS.md`](results/ALL_RESULTS.md) (E2, E3).</sub>

## The paper

[**Just Write It Down: Pre-registered Tests of Whether a Language Model Gains from Skills Learned
on an Exact Inner Computer**](docs/paper/paper.pdf) (PDF; source in
[`docs/paper/paper.tex`](docs/paper/paper.tex)). Build it with `cd docs/paper && tectonic paper.tex`.

## Beat text: an open baseline

Can any non-text channel hand a model the computer's 32 values better than writing them down?
Frozen test items, a CPU scorer and every E5 baseline are in
[`challenge/README.md`](challenge/README.md).

To enter:

1. Train on `A-train` and `A-dev` only (`results/e5/splits/`); the baseline model is Qwen3.5-0.8B.
   The full rules for a fair comparison are in the challenge README.
2. Predict every question on the two frozen test splits and score on CPU:
   ```
   python3 -I challenge/score.py my_predictions.jsonl
   ```
3. Open an issue or a pull request adding `challenge/entries/<your-name>/` with your predictions,
   the `score.py --json` output and a short README.

To beat text, an entry should beat condition 5 on T4 binding on both splits, with the paired
interval above zero.

## Re-checked on this project's firmware

This project re-verified the exactness of [Qwenputer](https://divagr.com/blog/qwenputer.md) on its
own firmware: Dyna-Q learners written for this project, not Qwenputer's test programs. The check
used Qwenputer's own reference machine and tooling, so it is a re-check on new programs, not an
independent replication. Every executor matched the reference machine (`ref.py`) over full traces
of 185,338 and 891,580 steps. 160 batched practice runs (120,477,583 trace tokens) were all exact.
All 18,390 tool calls from the Qwen run replayed identically on `ref.py`. Speed was 5,078 tok/s on
an RTX 4090, and the whole project cost $21.96 in GPU time. (`results/ALL_RESULTS.md`, E1 and E3.)

## Where things are

| Path | What |
|---|---|
| [`results/ALL_RESULTS.md`](results/ALL_RESULTS.md) | Every experiment's final numbers, with source files and commits |
| [`RESULTS.md`](RESULTS.md) | Phase 1, E1 and E2 in detail; pinned setup |
| [`RESULTS-e4.md`](RESULTS-e4.md) | E4 CPU stage |
| [`BRIEF.md`](BRIEF.md) | The original research brief and pass bars |
| [`docs/paper/`](docs/paper/) | Paper source (`paper.tex`) and PDF |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Review log by a separate AI reviewer agent (`@dp-review`), not a human: all findings and resolutions |
| [`docs/e5/DESIGN.md`](docs/e5/DESIGN.md) | E5 design and pre-registered bars, with deviations |
| [`results/e3/PREREGISTRATION.md`](results/e3/PREREGISTRATION.md) | E3 pre-registration |
| [`docs/stage1/DESIGN.md`](docs/stage1/DESIGN.md) | Stage 1 design (not run) |
| [`docs/notes-related-work.md`](docs/notes-related-work.md) | Related work and literature check |
| [`results/SPEND_TOTAL.md`](results/SPEND_TOTAL.md) | Spend ledger (`code/spend_total.py`) |
| [`challenge/`](challenge/README.md) | "Beat text": the frozen E5 test items, the text baseline's exact format, a scorer, and every condition's per-item outcomes |
| `video/` | Source of a 30-second film of the learner improving on the 12×8 maze, drawn from the real run |
| `code/` | Firmware, harnesses and analysis, per experiment (`e1_run.py`, `e2_*`, `e3/` … `e6/`, `stage1/`) |
| `results/` | Raw results per experiment |
| `assets/readme/`, `scripts/readme_figures.py` | The figures on this page and the script that draws them from `results/` |

## Reproducing

QwenPU and Qwenputer are not vendored in git. Clone them into `vendor/` at the commits pinned in
[`RESULTS.md`](RESULTS.md#setup-pinned) (`divagr18/QwenPU` @ `5af1fc0`). The RV32 toolchain is
clang with `--target=riscv32-unknown-elf -march=rv32im_zba`. Each experiment's results file lists
its exact commands.

To build the paper: `cd docs/paper && tectonic paper.tex`.

The figures on this page are drawn from the committed result files, never from typed-in numbers.
Regenerate them with `python scripts/readme_figures.py` (needs `pip install playwright` and
`playwright install chromium`; see the script's header).

## Limits

These are stated in full in [`results/ALL_RESULTS.md`](results/ALL_RESULTS.md) and the paper;
the main ones:

- **Scale.** Every result with Qwen is at 0.8B (E5) or 4B (E3). Text may lose its lead at other
  sizes, or with a different injection design.
- **E3 is fragile.** The margin is one world above the bar, and it is made almost entirely of
  text-condition turns cut at the 1,536-token cap. The cap may have decided the result. E3's
  explanations are not blind-graded; the pair score is a heuristic.
- **E3's scope.** Only practice ran on the compiled circuit; the interaction tools ran on `ref.py`
  or its bit-exact mirror.
- **E5's readout** was computed on the host and checked against the firmware, not tapped live from
  the circuit, so E5 says nothing about live-circuit injection. One text format and one held-out
  mechanic (teleport) were tested.
- **E1.** The checkpoint check is teacher-forced, and speed was measured on an RTX 4090 only.
- **E4** has no verdict: the Qwen text-memory baseline that defines its bar was never run.
- **Review.** The review log ([`docs/REVIEW.md`](docs/REVIEW.md)) was written by a separate AI
  reviewer agent, not a human.

## Credit

The compiled circuit, the bridge, the reference machine (`ref.py`) and the text-check tooling are
Divyansh Agrawal's work: [QwenPU / Qwenputer](https://divagr.com/blog/qwenputer.md), code MIT,
weights Apache-2.0. This repository adds the learning firmware, the experiments and the analysis.

## Licence

This repository's code and documents are MIT-licensed ([`LICENSE`](LICENSE)). QwenPU and Qwenputer keep
their own licences (code MIT, weights Apache-2.0).

## Cite

```bibtex
@misc{saravanan2026justwriteitdown,
  title        = {Just Write It Down: Pre-registered Tests of Whether a Language Model Gains
                  from Skills Learned on an Exact Inner Computer},
  author       = {Saravanan, Nikshep},
  year         = {2026},
  howpublished = {\url{https://github.com/nikshepsvn/dreamputer}},
  note         = {Paper: docs/paper/paper.pdf}
}
```

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).
