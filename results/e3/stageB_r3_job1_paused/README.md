# Full stage B, 40-world job 1 (attempt 2): PAUSED, much slower than projected; not used in results

- **Run:** `code/e3/pod/launch_job.sh 1` (`lium job run`, pod `job-557fb890`, 1× RTX 4090).
  Worlds 1000–1039, refill, batch 8 (condition 2: batch 4), `max_batch_tokens` 24,000; code as
  of commit 598ac0d.
- **Progress:** condition 1 only, 35 of 40 episodes in ~77 min of harness time.
  - Episodes: median 14 turns (p90 32, max 45); 20/35 succeeded; 0 errors.
  - Wall time per episode: median 74 s, about 130 s on average including the long tail.
  - Splits: 79 token-budget splits, 0 out-of-memory splits; 26 of 35 episodes had at least one
    split turn.
  - Decode ran at ~10 tok/s overall.
- **Why paused:** at this pace one 40-world job (200 episodes) needs ~6–7 h, and all 160 worlds
  ~25+ GPU-hours, past the E3 cap. The cost is per-turn overhead, not long episodes: every turn
  re-encodes each whole conversation (no cache across turns), token-budget splits turn a batch
  into several sequential generate calls, and small-batch decode is latency-bound.
- **Cost:** 1.9 h, ~$0.65 (`lium rm` estimate).
- **Data:** 35 episodes kept (`episodes_partial.jsonl`). Not used in results: condition 1
  only, and any faster serving setup will differ numerically.
