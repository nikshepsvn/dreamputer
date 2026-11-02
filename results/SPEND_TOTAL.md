# Project GPU spend

Generated 2026-11-02 10:53Z by `code/spend_total.py` (re-run to refresh). Cap: $50 total (brief section 4).

## Overall

| | USD | of $50 cap |
|---|---:|---:|
| Logged (priced rows) | $21.69 | 43.4% |
| Open rentals, estimated so far | $0.00 | 0.0% |
| **Logged + estimated** | **$21.69** | **43.4%** |
| Headroom left | $28.31 | |

## Per experiment (logged)

| Experiment | GPU-h | USD |
|---|---:|---:|
| E1+E2 | 2.60 | $0.92 |
| E3 | 11.74 | $4.09 |
| E5 | 47.13 | $16.68 |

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
| dp-e3-worlds | E3 stage B 40-world job 1 (aborted in setup) | 1xRTX4090 (lium job run, pod job-a53df352 = eager-matrix-31) | 0.39 | duplicate of a row already counted |
| dp-e3-worlds | E3 stage B 40-world job 1 attempt 2 (paused) | 1xRTX4090 (lium job run, pod job-557fb890 = calm-raven-fd) | 0.65 | duplicate of a row already counted |
| dp-e5-design | E5 0.8B phase total so far (0.32 + 3.19 + 3.23) | (all E5 pods) | 6.74 | subtotal |
| dp-e5-design | E5 kernel install + timing run (gate 2) + S2 lr sweep | RTX4090 (eager-matrix-09; pod e5-train / calm-fox-13) | 0.32 | duplicate of a row already counted |
| dp-e5-design | E5 S2 full + S1 sweep/full + dev evals + KL | RTX4090 (lunar-shark-1b; pod e5-train3 / cosmic-matrix-8d) | 3.19 | duplicate of a row already counted |
| dp-e5-design | E5 B2 sweep/full + base/zero-shot dev evals (text sweep failed: missing runs/ dir) | RTX4090 (zesty-raven-86; pod e5-train2 / brave-matrix-e8) | 3.23 | duplicate of a row already counted |
| dp-e5-design | E5 KD retrain pods (rented with TTL + volumes) | RTX4090 (pods e5-kdA eager-wolf-08 + e5-kdB noble-matrix-0c) | 0.02 | duplicate of a row already counted |
| dp-explainer | total |  | 0.92 | subtotal |
| dp-explainer | E1 + E2 | 1xRTX4090 (node zesty-raven-86 / pod eager-eagle-18) | 0.92 | duplicate of a row already counted |
| dp-lifesim-explore | total |  | 0.92 | subtotal |
| dp-lifesim-explore | E1 + E2 | 1xRTX4090 (node zesty-raven-86 / pod eager-eagle-18) | 0.92 | duplicate of a row already counted |

## Sources

| Ledger | Read from | Rows | Logged USD |
|---|---|---:|---:|
| master | git show master | 29 | $16.31 |
| dp-e3-worlds | git show worktree-dp-e3-worlds | 5 | $0.42 |
| dp-e4 | git show worktree-dp-e4 | 0 | $0.00 |
| dp-e5-design | git show worktree-dp-e5-design | 23 | $4.96 |
| dp-e6 | git show worktree-dp-e6 | 0 | $0.00 |
| dp-explainer | git show worktree-dp-explainer | 1 | $0.00 |
| dp-lifesim-explore | git show worktree-dp-lifesim-explore | 1 | $0.00 |
| dp-review | git show worktree-dp-review | 0 | $0.00 |
