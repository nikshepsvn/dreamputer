# Dreamputer results

Built on Divyansh Agrawal's **QwenPU** and **Qwenputer** (code MIT, weights Apache-2.0 as a
modification of Qwen3.5-4B). Every number below comes from a run logged in `results/`.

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

### CPU pre-checks (free; not the E1 measurement)

| Run | Circuit | Executor | Steps | Exact | tok/s |
|---|---|---|---|---|---|
| 8×5 prefix | QwenPU (`--vx`) | eager fp32, CPU | 2,000 | yes | 66.9 |
| 8×5 full | QwenPU (`--vx`) | eager fp32, CPU | 185,338 | *running* | |

### GPU runs

*Not run yet: waiting for GPU approval.*
