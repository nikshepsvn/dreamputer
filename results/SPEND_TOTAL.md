# Project GPU spend

Generated 2026-11-02 04:57Z by `code/spend_total.py` (re-run to refresh). Cap: $50 total (brief section 4).

## Overall

| | USD | of $50 cap |
|---|---:|---:|
| Logged (priced rows) | $9.44 | 18.9% |
| Open rentals, estimated so far | $0.00 | 0.0% |
| **Logged + estimated** | **$9.44** | **18.9%** |
| Headroom left | $40.56 | |

## Per experiment (logged)

| Experiment | GPU-h | USD |
|---|---:|---:|
| E1+E2 | 2.60 | $0.92 |
| E3 | 5.02 | $1.76 |
| E5 | 19.27 | $6.76 |

## Open rentals (no final cost logged yet)

None.

## Rows not counted

| Ledger | Job | GPU | USD | Why |
|---|---|---|---:|---|
| master | total |  | 0.92 | subtotal |
| dp-e3-worlds | total E3 |  | 1.76 | subtotal |
| dp-e5-design | E5 0.8B phase total so far (0.32 + 3.19 + 3.23) | (all E5 pods) | 6.74 | subtotal |

## Sources

| Ledger | Read from | Rows | Logged USD |
|---|---|---:|---:|
| master | git show master | 1 | $0.92 |
| dp-e3-worlds | git show worktree-dp-e3-worlds | 1 | $1.76 |
| dp-e5-design | git show worktree-dp-e5-design | 9 | $6.76 |
