# E3 GPU stage: plan and cost estimate (not started; waiting for the user's go)

Runs on Divyansh Agrawal's QwenPU / Qwenputer (MIT code, Apache-2.0 weights). Inputs: this branch
(`worktree-dp-e3-worlds`), E1/E2 results on master (`6265e4a`, `results/e2`, `code/e2_batch.py`).
**Nothing here has been run on a GPU.** Every time below is an estimate, and the basis is stated.

## Scope: what runs on the circuit (review E3-8; state this in the write-up)

| Part | Where it runs | Exactness evidence |
|---|---|---|
| Practice (800 moves of Dyna-Q: the skill) | **QwenPU's compiled circuit, executor** (stage A) | every token vs `ref.py`, every row; plus a direct read-back of a skill block from the circuit's state |
| Interaction tools (start, act, explain_skill, save/load_skill) in conditions 1–4 | **CPU**: bit-exact mirror, live | every call replayed on `ref.py` (`replay_ref.py`), byte for byte |
| Qwen's text | Qwen3.5-4B in transformers ("alongside"), not the merged checkpoint | n/a (text); batch layout fixed and logged |
| Whole episode inside the model (tools in-circuit via the text bridge) | **only stage C (optional)**: `RvChat` + merged checkpoint | `RvChat.generate(lock=Session)` vs `ref.py` |

So, unless stage C is done, the E3 result says: "practice executed on the compiled circuit (exact);
interaction tools on `ref.py` / its bit-exact mirror; Qwen alongside." It must not imply the episode
ran inside the model.

## What the GPU stage must produce

The E3 table on the 160 held-out worlds (test 1000–1099 + testb 1100–1159, random glyphs, k = 3),
for conditions 1, 2, 3, 3b and 4 with real Qwen3.5-4B. Condition 5 (sleep/LoRA) is optional and
budgeted separately. Every number goes through the same accounting (`harness.py`). Per BRIEF §4.2,
every chip token run on the compiled layers is checked against `ref.py`.

## Stage A: batched practice on the circuit executor (RTX 4090, 24 GB)

- **What:** one practice per world (800 moves, 10 dreams, seed 1). Conditions 2, 3 and 3b all use
  this same practice: condition 2's logs are its moves (same seed), and 3b re-runs the identical
  call. So one run per world serves all three, and its GPU time is charged to all three.
- **How:** `code/e3/gpu_practice.py` follows `code/e2_batch.py` (Triton `Executor2`, QwenPU vx
  circuit, `core.build(vx=True)`).
  - Per-world practice ELFs come from `firmware/practice_main.c`, which includes `e3.c`
    unchanged. The executor circuit has no text-buffer capture, so it can't drive the bridge.
  - Before any GPU step, every ELF is checked on `ref.py` against the bridge's practice
    response and skill block.
  - Each row is compared token for token with its own `ref.py` trace up to HALT.
  - The skill file is written only for exact rows.
- **Why no row refill:** practice traces span 736,522–805,708 tokens over the 160 worlds (measured on
  `ref.py`, `verify_ref.json`). Sorting by length leaves about 1% padding, so refill isn't needed.
- **Estimate** = measured trace lengths × E2's measured 4090 ms/step:

| B | ms/step (E2, vx, Triton; B=1 fused) | batches | GPU time | padding |
|---|---|---|---|---|
| 1 (serial) | 0.197 | 160 | 6.74 h (too long for one job) | 0 |
| **32 (plan)** | 1.058 | 5 × ~13.5–14.2 min | **1.14 h** | 0.9% |
| 64 | 1.982 | 25.3 + 25.7 + 14.2 min | 1.09 h | 1.2% |

- **Plan B = 32.** It is nearly as fast as 64 (E2: throughput saturates near 32), and each batch is
  ~14 min, so one failure costs little. Run it as **one job of ~1.5 h**, including circuit build,
  capture, `ref.py` traces on the pod CPU (~1–3 min with 8 cores) and margin.
- **Stop rule:** any inexact row → stop and report (BRIEF §4.2, §9).
- **Direct read-back (E3-9):** after each batch, the longest row's 4,840-byte skill block is read
  straight out of the executor's DeltaNet state (`circuit_tap.py`, E5's mapping) and compared with
  `ref.py`'s. Recorded as `circuit_readback` per batch. It runs on the longest row because that row
  halts on the batch's last step, so no padding steps run after its HALT.
  - **CPU self-test, small:** it ran the budget-3 dry-run practice program to HALT (3 practice
    moves, 53,551 tokens, 54 non-zero RAM words, 19 of them in the skill block). This is **not an
    800-move practice**. On the vx circuit, eager executor, exact trace, the read-back equals
    `ref.py` on all 8,192 RAM words, the skill block included (`circuit_tap_selftest.json`).
  - **800-move skill blocks:** their read-back (the longest row of each stage-A batch) will come
    from the GPU run, cited from `results/e3/gpu_practice/summary.json` (`circuit_readback`). This needs both value blocks of each RAM row: columns
  2–33 (words written by `sw`) plus 34–65 (words merged by `sb`/`sh`; the Q values are halfwords).
  Reading block A only (E5's prototype mapping) gets 15 words wrong, 6 in the skill block
  (`circuit_tap_selftest_blockA_only.json`). Stage C's save/load hooks must use the same decoding.
- **Two costs per world (E3-10):** `gpu_seconds` = share of a B = 32 batch (estimate ≈ 1.14 h ×
  3600 / 160 ≈ **26 s/world**), and `gpu_seconds_alone` = trace × the B = 1 rate measured on 2
  worlds (`--alone 2`, fused executor; estimate ≈ 770k × 0.197 ms ≈ **2.5 min/world**, ~5 min of
  extra GPU). Both go into the results (`harness.py --practice-costs`); the table says which is
  which. The B = 1 figure is what one user running one practice would see.
- **Before renting:** a CPU dry run of exactly this script (2 worlds, budget 3, B = 2, eager executor,
  vx circuit). Result below.

## Stage B: the five conditions with real Qwen (same 4090, or a 48 GB card)

- **Setup ("alongside", README):** Qwen3.5-4B (bf16, ~9 GB) in transformers via `harness.py
  --model hf:…`. The tools run on the CPU:
  - the mirror, live;
  - then a replay of every episode's tool calls on `ref.py`, which must match byte for byte
    (`replay_ref.py`, CPU only).
  Practice responses are identical to stage A's verified outputs. The stage-A GPU seconds are
  attached per world with `--practice-costs results/e3/gpu_practice/summary.json`.
- **Text volume, an assumption until measured:** about 20–80 tool turns per condition, ~25–60
  decode tokens each. That is ~1–5k decode tokens per condition, so 5–25k per world, and
  **0.8–4M decode tokens** over 160 worlds.
- **Condition 2's prefill is measured:** its log prompt is **~5.8–6.7k tokens per world** with a
  real Qwen tokenizer, so ~1M prefill tokens over 160 worlds for condition 2 alone (conditions
  1, 3, 3b and 4: ~0.5–0.7k each). That is small next to decoding, but it's counted per episode
  (`text_prefill_tokens`) and goes in the cost table.
- **Throughput, planned:** an assumed 300–800 tok/s batched, ~0.3–3.7 h (written before the
  pilot). **Measured in the pilot** (`results/e3/stageB_pilot`, 5 worlds, batch 5, fla kernels
  in use; RTX 4090):

  | Quantity | Pilot measurement |
  |---|---|
  | Wall time | 522.5 s for 25 episodes |
  | Decode | 18,720 tokens, so **35.8 tok/s** at batch 5 (wall-clock, including prefill and tools) |
  | Prefill (incremental) | 54,345 tokens over 289 assistant turns |

  - **Why decode is ~10× below plan:** each turn re-encodes the whole conversation (HF
    `generate` keeps no cache across turns). Decode volume is small: ~3.7k tokens per world, so
    ~0.6M over 160 worlds, below the planned 0.8–4M.
  - **Re-estimate from measurements:** 104.5 s per world at batch 5, so **2.3 h per 80-world job
    even with no batching gain**, under the 4 h limit. Batch 16 should be faster; its speed is
    measured from job 1's wall time (the harness of job 1 logs nothing mid-run; job 2 logs per
    chunk). The pod's TTL removes it at 23:36Z regardless.
  - **Abort rule:** if a job projects over 4 h, stop it and re-split.
- **Fixed, logged batch layout (E3-11):** batched decoding isn't bit-identical to batch 1. Each
  condition runs over the worlds in id order, in fixed chunks of `--batch-size`. Every episode
  records its `[chunk, row]`, and the summary logs the chunks plus the model setup (left
  padding, dtype, greedy, max_new_tokens, torch/transformers versions). Batch-1 and batched
  transcripts are never mixed within a condition; a rerun with the same layout reproduces.
  - CPU test with a tiny random-weight Qwen2.5 (5 MB): the same layout twice gave identical
    transcripts.
  - With the stub, batch 1 and batch 5 give identical transcripts (60/60), as they should for a
    deterministic stub.
- **Pilot first:** 5 worlds × 5 conditions, ~30 min. It measures tok/s, turns and wall-clock, and
  checks Qwen's tool-call format. Then scale or re-plan. If the batched run is projected above 4 h,
  split it into jobs under 4 h each.

## Stage B: what happened, and the re-plan (2026-11-02)

| Run | Outcome | Cost |
|---|---|---|
| Stage A | done, exact (160/160 rows, 5/5 circuit read-backs) | included in the first pod |
| Pilot (5 worlds, batch 5) | done; **plumbing only, condition rates invalid as a comparison** (a 400-token per-turn cap ended most failures in the reasoning conditions) | included in the first pod |
| Full B job 1 (80 worlds, batch 16, chunks) | CUDA OOM at 2 h 20 min, nothing saved; I missed the crash for ~1 h | first pod total **$1.76** (5.02 h) |
| Retry job 1 (batch 8, chunks) | paused: one episode looped past its last attempt to the 400-turn cap, holding a chunk for 44 min | **$0.45** |
| Relaunch job 1 (refill, batch 8) | crashed at 58 min: the OOM retry ran inside `except`, which kept activations alive | **$0.42** |
| **E3 total** | | **$2.63** of $12 |

**Measured speed** (relaunch job 1, 46 condition-1 episodes): ~57 s wall time per condition-1
episode at refill batch 8, ~20 decode tok/s. Condition 1 has the longest episodes; condition 2 has
the longest prompts.

**Re-plan:** stage B as **bounded 40-world jobs** (`lium job run`: 225-min deadline, server-side
removal, outputs copied back on any exit, resumable).

- **Per job:** 40 worlds × 5 conditions = 200 episodes. That's ≤ ~3.2 h at 57 s per episode
  (likely less: conditions 3, 3b and 4 are short), plus ~12 min of setup.
- **If a job hits its deadline:** a follow-up bounded run resumes it from the copied-back
  `episodes_partial.jsonl` (`RESUME=1`, same arguments, checked by `run_args.json`).
- **Projection for all 160 worlds:** 4 jobs × ≤ ~$1.3 (≤ $5.2). E3 would total about $5–8 of
  $12, depending on how many resume runs are needed.
- **Approval:** per the user, the first 40-world job runs first; its numbers are reported before
  any more.

## Stage C (optional): in-circuit demo (40–80 GB card)

- **What:** the merged QwenPU checkpoint (26.7 GB) with `e3_bridge.elf` loaded as RvChat firmware,
  on 3–5 worlds. Qwen calls the tools and the circuit runs them inside the model. `RvChat.generate(…,
  lock=Session)` checks every chip token against `ref.py`. This gives the GIF and an end-to-end
  exactness check.
- **Not written:** RvChat hooks for `save_skill` (read RAM 0x3000 back from the chip state) and
  `load_skill` (write the file into the snapshot at 0x4400).
- **Estimate:** 2 practices per world at ~2.6 min (B = 1), plus a few thousand text tokens per
  condition at an unmeasured rate. Assume ~2 h.

## Cost estimate

| Stage | GPU | Hours | $ (4090 ≈ $0.35/h from `results/spend.csv`; 40–80 GB ≈ $1–2/h, BRIEF §7) |
|---|---|---|---|
| A practice (B = 32) | 4090 | ~1.5 (1.14 compute) | ~$0.55 |
| B pilot + full conditions | 4090 (or 48 GB) | ~1–4.5 | ~$0.35–1.6 (up to ~$9 on 48 GB at $2/h) |
| C in-circuit demo (optional) | 48–80 GB | ~2 | ~$2–4 |
| 5 sleep / LoRA (optional) | 24–48 GB | not estimated yet | ask first |
| **Total, A + B (+ C)** | | **~2.5–6 (+2)** | **~$1–11, under the $50 cap** |

No single job is planned over 4 GPU-hours. Each stage is a separate job, and each is reported
before the next.

## CPU work before renting

1. ✅ Practice ELFs plus `gpu_practice.py`; CPU dry run (below).
2. ✅ `harness.py --practice-costs` to attach the stage-A GPU seconds.
3. ✅ Batched (lockstep) Qwen driver: `harness.py --batch-size N`, fixed/logged layout.
4. ✅ `replay_ref.py`: every logged tool call replayed on `ref.py`, byte for byte. A negative
   control (one altered response) is caught.
6. ✅ Circuit read-back of the skill block (`circuit_tap.py`), wired into `gpu_practice.py`.
7. ✅ Two cost columns per world (batch share and B = 1), wired through `harness.py`.
5. ☐ (Stage C) RvChat save/load hooks.

## CPU dry run of stage A (done)

Command: `vendor/QwenPU/.venv/bin/python -I code/e3/gpu_practice.py --worlds 1000,1001 --budget 3 --batch 2 --device cpu --exec eager --vx --chunk 5000 --jobs 2 --out results/e3/gpu_practice_cpu_dryrun`.
This runs the same code path as stage A with the eager executor on the CPU (not Triton), the
QwenPU vx circuit, B = 2, and memory capped by a watchdog (peak ~0.95 GB).

| Check | Result |
|---|---|
| Practice ELFs vs the bridge's practice (response text and skill block, on `ref.py`) | equal, 2/2 |
| Circuit rows vs their own `ref.py` traces, every token | **exact 2/2** (53,551 + 52,918 tokens) |
| Practice text decoded from the circuit's BYTE tokens vs `ref.py` | equal, 2/2 |
| Skill file from this path, loaded by the bridge firmware on `ref.py` | `loaded skill 'w1000' for world 1000` |
| Padding | 0.59% |
| Speed | 38.5 useful tok/s on CPU eager (2,766 s); says nothing about GPU speed |

Budget 3 keeps the run short; at that budget the learner doesn't reach the goal, which is expected.
The dry run checks plumbing and exactness, not learning.
