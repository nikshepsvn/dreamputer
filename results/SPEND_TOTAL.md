# Project GPU spend

Generated 2026-11-02 10:54Z by `code/spend_total.py` (re-run to refresh). Cap: $50 total (brief section 4).

## Overall

| | USD | of $50 cap |
|---|---:|---:|
| Logged (priced rows) | $16.31 | 32.6% |
| Open rentals, estimated so far | $0.00 | 0.0% |
| **Logged + estimated** | **$16.31** | **32.6%** |
| Headroom left | $33.69 | |

## Per experiment (logged)

| Experiment | GPU-h | USD |
|---|---:|---:|
| E1+E2 | 2.60 | $0.92 |
| E3 | 10.53 | $3.67 |
| E5 | 33.20 | $11.72 |

## Open rentals (no final cost logged yet)

None.

## Rows not counted

| Ledger | Job | GPU | USD | Why |
|---|---|---|---:|---|
| master | total |  | 0.92 | subtotal |
| master | total E3 |  | 3.67 | subtotal |
| master | E5 0.8B phase total so far (0.32 + 3.19 + 3.23) | (all E5 pods) | 6.74 | subtotal |
| dp-e3-worlds | total E3 |  | 3.67 | subtotal |
| dp-e3-worlds | E3 stage A + B pilot + failed B job 1 | 1xRTX4090 (node lunar-wolf-1d, secure; pod e3-gpu = lunar-fox-6c, UUID 00d89a0c-c701-4a8e-a1f0-9e1c57fa5484) | 1.76 | duplicate of a row already counted |
| dp-e3-worlds | E3 stage B retry job 1 (paused) | 1xRTX4090 (lium job run, pod job-fd3b0b88 = cosmic-fox-a2) | 0.45 | duplicate of a row already counted |
| dp-e3-worlds | E3 stage B relaunch job 1 (crashed) | 1xRTX4090 (lium job run, pod job-87754395 / 62107a0d) | 0.42 | duplicate of a row already counted |
| dp-e3-worlds | E3 stage B 40-world job 1 (aborted in setup) | 1xRTX4090 (lium job run, pod job-a53df352 = eager-matrix-31) | 0.39 | duplicate of a row already counted |
| dp-e3-worlds | E3 stage B 40-world job 1 attempt 2 (paused) | 1xRTX4090 (lium job run, pod job-557fb890 = calm-raven-fd) | 0.65 | duplicate of a row already counted |
| dp-e5-design | E5 0.8B phase total so far (0.32 + 3.19 + 3.23) | (all E5 pods) | 6.74 | subtotal |
| dp-e5-design | E5 kernel install + timing run (gate 2) + S2 lr sweep | RTX4090 (eager-matrix-09; pod e5-train / calm-fox-13) | 0.32 | duplicate of a row already counted |
| dp-e5-design | E5 S2 full + S1 sweep/full + dev evals + KL | RTX4090 (lunar-shark-1b; pod e5-train3 / cosmic-matrix-8d) | 3.19 | duplicate of a row already counted |
| dp-e5-design | E5 B2 sweep/full + base/zero-shot dev evals (text sweep failed: missing runs/ dir) | RTX4090 (zesty-raven-86; pod e5-train2 / brave-matrix-e8) | 3.23 | duplicate of a row already counted |
| dp-e5-design | E5 KD retrain pods (rented with TTL + volumes) | RTX4090 (pods e5-kdA eager-wolf-08 + e5-kdB noble-matrix-0c) | 0.02 | duplicate of a row already counted |
| dp-e5-design | E5 KD lambda step (attempt 1) | RTX4090 (lium job job-a1328d70) | 0.10 | duplicate of a row already counted |
| dp-e5-design | E5 KD smoke job | RTX4090 (lium job job-f6ff6e91) | 0.17 | duplicate of a row already counted |
| dp-e5-design | E5 KD lambda selection | RTX4090 (lium job job-7149d5fa) | 0.19 | duplicate of a row already counted |
| dp-e5-design | E5 lambda=0 control (E5-19) | RTX4090 (lium job; lambda=0 control attempt 1) | 0.07 | duplicate of a row already counted |
| dp-e5-design | E5 KD sweeps attempt 1 (s2 s1 b2 text) | 4x RTX4090 (lium jobs job-8201394a/a2711efa/70c30ff2/a357fe30) | 0.39 | duplicate of a row already counted |
| dp-e5-design | E5 lambda=0 control (E5-19) | RTX4090 (lium job; lambda=0 control attempt 2) | 0.08 | duplicate of a row already counted |
| dp-e5-design | E5 KD sweeps attempt 2 | 4x RTX4090 (lium jobs; sweeps attempt 2) | 0.07 | duplicate of a row already counted |
| dp-e5-design | E5 KD lr sweep S1 (lambda=3) | RTX4090 (lium job job-3eb14939) | 0.22 | duplicate of a row already counted |
| dp-e5-design | E5 KD lr sweep S2 (lambda=3) | RTX4090 (lium job job-72879dcc) | 0.28 | duplicate of a row already counted |
| dp-e5-design | E5 KD lr sweep B2 (lambda=3) | RTX4090 (lium job job-fc0128a5) | 0.44 | duplicate of a row already counted |
| dp-e5-design | E5 KD lr sweep condition 5 text (lambda=3) | RTX4090 (lium job job-602de9c8) | 0.83 | duplicate of a row already counted |
| dp-e5-design | E5 KD full S1 + dev eval + H5 | RTX4090 (lium job job-71922ebe) | 0.40 | duplicate of a row already counted |
| dp-e5-design | E5 KD full S2 + dev eval + H5 | RTX4090 (lium job job-e2c8a1c6) | 0.94 | duplicate of a row already counted |
| dp-e5-design | E5 KD full B2 + dev eval + H5 | RTX4090 (lium job job-3bb4b270) | 0.78 | duplicate of a row already counted |
| dp-explainer | total |  | 0.92 | subtotal |
| dp-explainer | E1 + E2 | 1xRTX4090 (node zesty-raven-86 / pod eager-eagle-18) | 0.92 | duplicate of a row already counted |
| dp-lifesim-explore | total |  | 0.92 | subtotal |
| dp-lifesim-explore | E1 + E2 | 1xRTX4090 (node zesty-raven-86 / pod eager-eagle-18) | 0.92 | duplicate of a row already counted |

## Sources

| Ledger | Read from | Rows | Logged USD |
|---|---|---:|---:|
| master | git show master | 29 | $16.31 |
| dp-e3-worlds | git show worktree-dp-e3-worlds | 5 | $0.00 |
| dp-e4 | git show worktree-dp-e4 | 0 | $0.00 |
| dp-e5-design | git show worktree-dp-e5-design | 23 | $0.00 |
| dp-e6 | git show worktree-dp-e6 | 0 | $0.00 |
| dp-explainer | git show worktree-dp-explainer | 1 | $0.00 |
| dp-lifesim-explore | git show worktree-dp-lifesim-explore | 1 | $0.00 |
| dp-review | git show worktree-dp-review | 0 | $0.00 |
