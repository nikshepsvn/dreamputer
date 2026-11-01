# Project GPU spend

Generated 2026-11-01 20:02Z by `code/spend_total.py` (re-run to refresh). Cap: $50 total (brief section 4).

## Overall

| | USD | of $50 cap |
|---|---:|---:|
| Logged (priced rows) | $1.24 | 2.5% |
| Open rentals, estimated so far | $0.81 | 1.6% |
| **Logged + estimated** | **$2.05** | **4.1%** |
| Headroom left | $47.95 | |

## Per experiment (logged)

| Experiment | GPU-h | USD |
|---|---:|---:|
| E1+E2 | 2.60 | $0.92 |
| E5 | 0.90 | $0.32 |

## Open rentals (no final cost logged yet)

| Ledger | Job | GPU | Rented (UTC) | Rate | Hours so far | Est. USD |
|---|---|---|---|---:|---:|---:|
| dp-e3-worlds | E3 stage A + B pilot | 1xRTX4090 (node lunar-wolf-1d, secure, 1 of 2 GPUs / pod e3-gpu = lunar-fox-6c) | 11-01 18:36 | $0.35/h | 1.45 | $0.51 |
| dp-e5-design | E5 0.8B phase second pod RENTED at $0.35/h (text + B2 models) | RTX4090 (zesty-raven-86; pod e5-train2 / brave-matrix-e8) | 11-01 19:34 | $0.35/h | 0.48 | $0.17 |
| dp-e5-design | E5 replacement for pod 1 RENTED at $0.35/h (S2 + S1) | RTX4090 (lunar-shark-1b; pod e5-train3 / cosmic-matrix-8d) | 11-01 19:40 | $0.35/h | 0.37 | $0.13 |

Estimates assume each pod is still running now; a pod removed without a priced row is over-counted. Check with `lium ps` before relying on them.

## Sources

| Ledger | Read from | Rows | Logged USD |
|---|---|---:|---:|
| master | git show master | 1 | $0.92 |
| dp-e3-worlds | git show worktree-dp-e3-worlds | 1 | $0.00 |
| dp-e5-design | git show worktree-dp-e5-design | 5 | $0.32 |
