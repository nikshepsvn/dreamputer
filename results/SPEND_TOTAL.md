# Project GPU spend

Generated 2026-11-02 10:29Z by `code/spend_total.py` (re-run to refresh). Cap: $50 total (brief section 4).

## Overall

| | USD | of $50 cap |
|---|---:|---:|
| Logged (priced rows) | $11.77 | 23.5% |
| Open rentals, estimated so far | $0.00 | 0.0% |
| **Logged + estimated** | **$11.77** | **23.5%** |
| Headroom left | $38.23 | |

## Per experiment (logged)

| Experiment | GPU-h | USD |
|---|---:|---:|
| E1+E2 | 2.60 | $0.92 |
| E3 | 8.63 | $3.02 |
| E5 | 22.19 | $7.83 |

## Open rentals (no final cost logged yet)

None.

## Rows not counted

| Ledger | Job | GPU | USD | Why |
|---|---|---|---:|---|
| master | total |  | 0.92 | subtotal |
| dp-e3-worlds | total E3 |  | 3.02 | subtotal |
| dp-e5-design | E5 0.8B phase total so far (0.32 + 3.19 + 3.23) | (all E5 pods) | 6.74 | subtotal |
| dp-explainer | total |  | 0.92 | subtotal |
| dp-explainer | E1 + E2 | 1xRTX4090 (node zesty-raven-86 / pod eager-eagle-18) | 0.92 | duplicate of a row already counted |
| dp-lifesim-explore | total |  | 0.92 | subtotal |
| dp-lifesim-explore | E1 + E2 | 1xRTX4090 (node zesty-raven-86 / pod eager-eagle-18) | 0.92 | duplicate of a row already counted |

## Sources

| Ledger | Read from | Rows | Logged USD |
|---|---|---:|---:|
| master | git show master | 1 | $0.92 |
| dp-e3-worlds | git show worktree-dp-e3-worlds | 4 | $3.02 |
| dp-e4 | git show worktree-dp-e4 | 0 | $0.00 |
| dp-e5-design | git show worktree-dp-e5-design | 16 | $7.83 |
| dp-e6 | git show worktree-dp-e6 | 0 | $0.00 |
| dp-explainer | git show worktree-dp-explainer | 1 | $0.00 |
| dp-lifesim-explore | git show worktree-dp-lifesim-explore | 1 | $0.00 |
| dp-review | git show worktree-dp-review | 0 | $0.00 |
