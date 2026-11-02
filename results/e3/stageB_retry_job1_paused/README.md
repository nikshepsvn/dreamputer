# Full stage B, retry job 1: PAUSED (much slower than projected); not used in results

- **Run:** `code/e3/pod/launch_job.sh 1` (`lium job run`, pod `job-fd3b0b88`, 1× RTX 4090). Qwen3.5-4B,
  held-out worlds 1000–1079, batch 8 (condition 2: batch 4), fixed lockstep chunks.
- **Progress:** condition 1, chunks 0–3 of 10, took 202, 436, 289 and **2,660 s**. The fourth chunk
  was held by one episode, world 1031. It used its 3 attempts (150 moves), then kept calling tools
  ("no attempts left", "no attempt running") for 250 more turns, until the 400-turn cap. Each of
  those turns re-encoded the growing conversation alone in the batch (11.4 decode tok/s).
- **Why paused:** much slower than projected. Per the agreed rule, I stopped it at ~1.3 h. Lium:
  1.3 h at $0.35/h ≈ $0.45.
- **Kept:** the 32 finished condition-1 episodes (`episodes_partial.jsonl`) and `run.log`. They are
  **not used in any result**: they come from the old end rule and the old schedule, and only
  condition 1 is there.
- **Fixes:**
  - **End rule:** an episode now ends at its first success, or when its last attempt has ended.
    The turn cap is now `attempts × 52 + 20`, a backstop only.
  - **Refill schedule:** a finished episode's slot goes to the next world at once, so one long
    episode no longer holds a whole chunk.
