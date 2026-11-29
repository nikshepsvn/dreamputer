# Dreamputer

Dreamputer tests whether a language model gains from skills learned on an exact computer compiled
into its own weights.

**Independent replication.** This project re-verified the exactness of
[Qwenputer](https://divagr.com/blog/qwenputer.md) on its own firmware: Dyna-Q learners written for this
project, not Qwenputer's test programs. Every executor matched the reference machine (`ref.py`) over full traces of 185,338
and 891,580 steps. 160 batched practice runs (120,477,583 trace tokens) were all exact. All 18,390
tool calls from the Qwen run replayed identically on `ref.py`. Speed was 5,078 tok/s on an RTX
4090, and the whole project cost $21.96 in GPU time. (`results/ALL_RESULTS.md`, E1 and E3.)

Dreamputer is built on Divyansh Agrawal's [QwenPU / Qwenputer](https://divagr.com/blog/qwenputer.md), an
RV32IM CPU compiled into Qwen3.5-4B with RAM held in Gated DeltaNet state. Dreamputer runs small
learners (Dyna-Q, bandits) as firmware on that circuit. It then tests, under pre-registered pass
bars, whether what they learn helps Qwen more than the same information given as text.

**Paper:** [`docs/paper/paper.pdf`](docs/paper/paper.pdf), "Just Write It Down:
Pre-registered Tests of Whether a Language Model Gains from Skills Learned on an Exact Inner
Computer".

## Results

| Exp | Question | Verdict |
|---|---|---|
| E1 | Does the learner run exactly on the compiled layers, at the projected speed? | **PASS**: exact over full traces (up to 891,580 steps), 5,078 tok/s on a 4090 |
| E2 | How many learners run side by side? | measured: saturates near B = 32; 64 skills in 8.7 min |
| E3 | Does practice on the inner computer beat the same experience as text? (Qwen3.5-4B, 160 held-out worlds) | **PASS, fragile**: 0.950 vs 0.794, but the margin comes from text turns cut at the token cap; the Qwen-side control (3b) fails |
| E4 | Does an on-machine bandit learn preferences faster than Qwen with text notes? | closed, no verdict: the CPU stage ran (0.806 acceptance, oracle 0.850); the bar needs a text-notes baseline that was not run |
| E5 | Can Qwen use computer-written skill state injected without text? (Qwen3.5-0.8B) | **FAIL**: the same 32 values as text beat injection by 16.6 pts [10.8, 21.9] |
| E6 | Does a fused TD-update instruction cut learning cost 10–20×? | negative: 1.08–1.23× |
| Stage 1 | Can Qwen query the whole skill table through gated cross-attention? | closed, not run: designed and reviewed, then dropped after E5 failed and its CPU prototype did not learn the lookup |

**Bottom line:** the inner computer is exact and can learn. At 0.8B–4B, though, the best way to
give Qwen what it learned was to write it down as text.

**Beat text: an open baseline.** Can any non-text channel hand a model the computer's 32 values
better than writing them down? Frozen test items, a CPU scorer and every E5 baseline are in
[`challenge/README.md`](challenge/README.md).

Total GPU spend: **$21.96** (E1+E2 $0.92, E3 $6.50, E5 $14.54) on rented RTX 4090s.

**Status: complete.** Every experiment above has a final verdict or is closed, and no further runs are
planned here. Design documents and pre-registrations are kept exactly as they were written, so they
still contain questions and plans that the results later settled.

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

## Reproducing

QwenPU and Qwenputer are not vendored in git. Clone them into `vendor/` at the commits pinned in
[`RESULTS.md`](RESULTS.md#setup-pinned) (`divagr18/QwenPU` @ `5af1fc0`). The RV32 toolchain is
clang with `--target=riscv32-unknown-elf -march=rv32im_zba`. Each experiment's results file lists
its exact commands.

To build the paper: `cd docs/paper && tectonic paper.tex`.

## Credit

The compiled circuit, the bridge, the reference machine (`ref.py`) and the text-check tooling are
Divyansh Agrawal's work: QwenPU / Qwenputer, code MIT, weights Apache-2.0. This repository adds the
learning firmware, the experiments and the analysis.

## Licence

This repository's code and documents are MIT-licensed ([`LICENSE`](LICENSE)). QwenPU and Qwenputer keep
their own licences (code MIT, weights Apache-2.0).
