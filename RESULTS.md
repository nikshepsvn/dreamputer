# Dreamputer results

Built on Divyansh Agrawal's **QwenPU** and **Qwenputer** (code MIT, weights Apache-2.0 as a
modification of Qwen3.5-4B). Every number below comes from a run logged in `results/`.

> **Project status (2026-11-02, final):** E1 PASS · E2 measured · E3 PASS, fragile (3b fails) ·
> E4 CPU stage only · **E5 (the core question) FAILS**: the same skill values as text beat
> injection by 16.6 pts · E6 negative · Stage 1 designed, not run. Spend $21.96 of $50.
> This file covers phase 1, E1 and E2 in detail. The consolidated scorecard, every experiment's
> final numbers and the open options are in [`results/ALL_RESULTS.md`](results/ALL_RESULTS.md).

## Setup (pinned)

| Item | Value |
|---|---|
| QwenPU | `divagr18/QwenPU` @ `5af1fc0`, `vendor/QwenPU` (`uv sync --extra hf`) |
| Qwenputer | `divagr18/qwenputer` @ `bec1a0c` (branches `npu`, `rv-store`, `vx`), `vendor/qwenputer` |
| RV32 toolchain | Homebrew clang 21.1.5 (`--target=riscv32-unknown-elf -march=rv32im_zba`) + ld.lld 20 |
| Host | macOS arm64 (CPU work) |

Smoke checks: `ref.py` reproduces QwenPU's documented counts exactly (c-crc32p 6,283 tokens /
4,109 instructions; c-qsort 240,176 tokens).

## Phase 1, re-run on CPU (before relying on it)

Commands: `cd code/phase1 && python3 -I sweep_native.py`;
`python -I sweep_tokens.py vendor/QwenPU`; `python -E -s persist_test.py vendor/QwenPU`.
Raw files: `results/phase1_rerun/`.

- **Native sweep: reproduced exactly.** 450/450 runs solved; all 450 per-run records
  (solved episode, steps, return) identical to the zip's `native_results.json`.
- **native == my emulator == ref.py output**, byte for byte, and emulator == ref.py instruction
  counts, on 3 configs (8×5/10/s1: 764,986 instr; 12×8/10/s1: 1,471,105; cliff/5/s3: 682,379).
- **Persistence: reproduced.** Restored 12×8 skill reaches the exit in 20 steps
  (3,763 trace tokens on ref.py; zip: 3,793). Empty block → "no skill stored"; cliff skill in the
  lava maze → FAILED (return −1.00).
- **Token sweep: same learning, slightly fewer tokens.** All 120 builds reach the exit, but token
  counts are 0.1–7.1% *lower* than the zip's. Instruction counts differ while tokens per
  instruction do not (e.g. 12×8/10/s1: zip 548,184 instr, 1.751 tok/instr; mine 513,532, 1.736),
  so it is **compiler codegen** (clang 21.1.5 vs the unknown clang that built phase 1), not a
  change in learning or in `ref.py`. The ELFs used for E1 are pinned by SHA-256 below.

| World | Dreams | Zip median tokens | Re-run median tokens | Δ | all reach exit |
|---|---|---|---|---|---|
| cliff 12x4 | 0 | 236,196 | 231,817 | -1.9% | yes |
| cliff 12x4 | 5 | 259,742 | 247,932 | -4.5% | yes |
| cliff 12x4 | 10 | 322,636 | 302,342 | -6.3% | yes |
| cliff 12x4 | 20 | 482,560 | 481,326 | -0.3% | yes |
| cliff 12x4 | 50 | 1,064,172 | 1,062,953 | -0.1% | yes |
| lava 8x5 | 0 | 133,631 | 131,082 | -1.9% | yes |
| lava 8x5 | 5 | 160,576 | 153,176 | -4.6% | yes |
| lava 8x5 | 10 | 228,714 | 214,254 | -6.3% | yes |
| lava 8x5 | 20 | 329,423 | 328,565 | -0.3% | yes |
| lava 8x5 | 50 | 689,424 | 688,640 | -0.1% | yes |
| lava 12x8 | 0 | 701,717 | 689,248 | -1.8% | yes |
| lava 12x8 | 5 | 663,709 | 629,241 | -5.2% | yes |
| lava 12x8 | 10 | 1,026,801 | 953,834 | -7.1% | yes |
| lava 12x8 | 20 | 1,214,725 | 1,211,960 | -0.2% | yes |
| lava 12x8 | 50 | 2,606,390 | 2,603,800 | -0.1% | yes |

(n = 8 seeds per cell.)

## E1. Phase 1 on the real compiled layers

ELFs (cost builds: `EVAL=0`, `EPISODES = solved_ep + 4` from the native sweep, seed 1):

| ELF | World | Episodes | Ref tokens | Ref instr | SHA-256 |
|---|---|---|---|---|---|
| `code/build/e1_m1_p10_s1.elf` | lava 8×5, 10 dreams | 15 | 185,339 | 105,841 | `cfaff111…ca614e14` |
| `code/build/e1_m2_p10_s1.elf` | lava 12×8, 10 dreams | 41 | 891,581 | 513,532 | `542d1c5b…05724ae81` |

Runner: `code/e1_run.py` (based on QwenPU's `storyrun.py`): build the circuit, load the ELF's
snapshot into the chip layers' DeltaNet state, free-run, compare every token with `ref.py`.

### Verdict: **PASS**

- **Exact match: yes**, on every executor and both worlds, over the full traces, and on the
  checkpoint's own chip layers for both worlds (bridge stream, see below).
- **Speed: within 2× of projection, and faster** (1.31–1.54×). Caveat: the projection is for an
  **L4**; the runs used an **RTX 4090** (L4s were sold out on Lium), so this is not a same-GPU
  comparison. A same-hardware number needs an L4 run.

### Free-running on the circuit executor (GPU, batch 1)

RTX 4090 (driver 595.84, 450 W, Lium pod `eager-eagle-18`), torch 2.14.1+cu130, Triton 3.8.0.
Command: `python -I code/e1_run.py ELF --vx --exec {fused,triton}` (and without `--vx`).
Every generated token is compared with `ref.py`'s trace; the printed output equals the program's.

| World | Circuit | Executor | Steps | Exact | Wall s | tok/s | Min to learn | Projected min (3,300 tok/s) | Speed vs proj. |
|---|---|---|---|---|---|---|---|---|---|
| 8×5 | QwenPU (vx, 13 layers) | fused `FreeRun3` | 185,338 | **yes** | 36.5 | 5,078 | 0.61 | 0.94 | 1.54× |
| 8×5 | QwenPU (vx) | Triton `Executor2` | 185,338 | **yes** | 43.0 | 4,305 | 0.72 | 0.94 | 1.30× |
| 12×8 | QwenPU (vx) | fused `FreeRun3` | 891,580 | **yes** | 175.5 | 5,080 | 2.93 | 4.50 | 1.54× |
| 12×8 | QwenPU (vx) | Triton `Executor2` | 891,580 | **yes** | 207.0 | 4,308 | 3.45 | 4.50 | 1.31× |
| 8×5 | Qwenputer P2/P3 (no vx, 11 layers) | fused | 185,338 | **yes** | 22.0 | 8,425 | 0.37 | — | — |
| 12×8 | Qwenputer (no vx) | fused | 891,580 | **yes** | 106.0 | 8,414 | 1.77 | — | — |

(Projected minutes use my re-built ELFs' reference token counts; the zip's own projections for
these cells were 1.2 and 5.2 min, from its slightly longer traces.) Raw: `results/e1/gpu_*.json`.

### Independent CPU check

| Run | Executor | Steps | Exact | tok/s |
|---|---|---|---|---|
| 8×5 full trace | eager fp32 (`fastexec.Executor`), macOS arm64 CPU | 185,338 | **yes** | 58.5 |

### On the checkpoint's own chip layers (`divagr1925/QwenPU`, HF modules, teacher-forced)

`--chip-only` (embedding + 13 chip layers, bf16, 8.6 GB), torch reference kernels
(`flash-linear-attention` and `causal_conv1d` not installed). The ELF's snapshot is injected after a
379-token chat prompt, as in QwenPU's `vxcheck`.

| Check | Steps | Result |
|---|---|---|
| QwenPU `vxcheck` test programs (vput, vq, vred_vget, vmat, vew, attention × 2 seeds) | 171–3,798 each | all exact |
| 8×5 learner, raw trace (`vxcheck`'s method) | — | **mismatch at step 183,672**: expected `F0(1)`, got Qwen id 69 (`'f'`); `vxcheck` then crashed formatting it |
| 8×5 learner, bridge stream (`code/ckpt_check.py`) | 185,540 | **exact** |
| 12×8 learner, bridge stream | 891,904 | **exact** |

**The mismatch is the harness, not the circuit.** Step 183,672 is the program's first putchar
(`BYTE(102)`, the "f" of "final:"). The merged checkpoint carries the P3 text bridge, so every
`BYTE` record is followed by its echo, the Qwen token of that byte (`chipformer/rv/bridge.py`,
`Session.run`), and the circuit predicts that echo. `vxcheck` feeds the raw chip trace, which has no
echoes; QwenPU's own `vxcheck` run covered the first 30,000 story steps, probably before any putchar.
`code/ckpt_check.py` builds the expected stream exactly as `bridge.Session.run` does (each `BYTE`
then its echo; the final HALT echo is Qwen's and is not checked), and with that, every position of
both learners is exact (8×5: 185,338 chip tokens + 202 echoes, 1,087 s; 12×8: 891,580 + 324,
3,464 s, about 257 positions/s on this HF path). Worth reporting upstream as a `vxcheck` gap.

### Not done in E1

- No L4 run (sold out), so speed is compared across GPUs.
- The checkpoint path was teacher-forced (QwenPU's method), not free-running; free-running was
  done on the executors.

## E2. Batching

B independent learners (lava 8×5, 10 dreams/step, seeds 1..B; cost builds, `EPISODES = solved_ep + 4`;
ELFs from `code/e2_build.sh`, seed 1 is byte-identical to E1's ELF) run side by side on the executor's
batch dimension. Each row gets its own snapshot; the batch runs for the longest row's trace, and
**every row is checked against its own `ref.py` trace up to its HALT**.

Same RTX 4090 pod, torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0. Commands: `code/e2_run.sh` →
`python -I code/e2_batch.py ELF×64 --batch B [--vx] --exec {fused,triton}` (exact command in each
`results/e2/*.json`). The 8-row smoke test (`results/e2/smoke/`) ran while another job shared the
GPU; its timing is not used.

**Headline = useful tok/s**: tokens up to each row's HALT, divided by wall time. Per-learner =
useful / B. "Row tok/s" is one row's step rate, including padding after shorter learners halt.

| Circuit | Executor | B | Rows exact | **Useful tok/s** | Per learner | Row tok/s | ms/step | Steps | Wall min | Useful tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| QwenPU vx | fused | 1 | 1/1 | 5,088 | 5,088 | 5,088 | 0.197 | 185,338 | 0.6 | 185,338 |
| QwenPU vx | fused | 8 | 8/8 | 18,988 | 2,373 | 2,740 | 0.365 | 245,177 | 1.5 | 1,699,114 |
| QwenPU vx | fused | 32 | 32/32 | 21,131 | 660 | 820 | 1.220 | 264,302 | 5.4 | 6,811,318 |
| QwenPU vx | fused | 64 | 64/64 | 21,540 | 337 | 439 | 2.280 | 264,302 | 10.0 | 12,979,239 |
| QwenPU vx | Triton `Executor2` | 1 | 1/1 | 4,308 | 4,308 | 4,308 | 0.232 | 185,338 | 0.7 | 185,338 |
| QwenPU vx | Triton `Executor2` | 8 | 8/8 | 19,878 | 2,485 | 2,868 | 0.349 | 245,177 | 1.4 | 1,699,114 |
| QwenPU vx | Triton `Executor2` | 32 | 32/32 | 24,366 | 761 | 946 | 1.058 | 264,302 | 4.7 | 6,811,318 |
| QwenPU vx | Triton `Executor2` | 64 | 64/64 | **24,782** | 387 | 505 | 1.982 | 264,302 | 8.7 | 12,979,239 |
| *extra:* Qwenputer, no vx | fused | 1 | 1/1 | 8,419 | 8,419 | 8,419 | 0.119 | 185,338 | 0.4 | 185,338 |
| *extra:* Qwenputer, no vx | fused | 8 | 8/8 | 36,436 | 4,554 | 5,258 | 0.190 | 245,177 | 0.8 | 1,699,114 |
| *extra:* Qwenputer, no vx | fused | 32 | 32/32 | 46,921 | 1,466 | 1,821 | 0.549 | 264,302 | 2.4 | 6,811,318 |
| *extra:* Qwenputer, no vx | fused | 64 | 64/64 | 47,726 | 746 | 972 | 1.029 | 264,302 | 4.5 | 12,979,239 |

**What it shows (no pass bar; informs E3–E5):**
- **Exact at every B**: 105 of 105 learner rows per circuit/executor set (1+8+32+64), all 12 runs.
- **Throughput saturates around B = 32.** On QwenPU's circuit, useful tok/s rises 4.6× from B = 1
  to 8 (Triton) but only 1.2× more by B = 32 and 1.02× by B = 64; step time grows roughly
  linearly past B = 8, so the GPU is compute- or bandwidth-bound there.
- **Fused wins at B = 1, Triton `Executor2` wins at B ≥ 8** (24.8k vs 21.5k at B = 64), matching
  QwenPU's own note that its per-value-head programs scale badly with batch.
- **64 skills in 8.7 min** (Triton, B = 64) vs **42.5 min** learning the same 64 one at a time
  on the fused executor at B = 1 (12,979,239 useful tokens / 5,088 tok/s; ≈ 4.9× faster), or
  50.2 min on Triton at B = 1 (≈ 5.8×). (Corrected per review E2-1: an earlier "about 46 min,
  5.3×" assumed every seed's trace was as long as seed 1's.) Each learner is about 11× slower
  than when alone.
- **Padding costs 23% at B = 32–64**: useful tokens are 77% of the 64 × 264,302 steps run,
  because trace lengths vary from 94,565 to 264,302 tokens across the 64 seeds. Refilling finished rows with new learners
  (as QwenPU's `rvbatch` does for text) would recover most of it.
- The 11-layer non-vx core is 1.65–1.93× faster than the best vx executor at each B (47.7k
  useful tok/s at B = 64). If a
  learner needs no vector ops, running it on that core is the cheaper choice.
