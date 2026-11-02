# Full stage B relaunch, job 1: CRASHED (CUDA out of memory at 58 min); not used in results

- **Run:** `code/e3/pod/launch_job.sh 1` (`lium job run`, pod `job-87754395`, 1× RTX 4090).
  Qwen3.5-4B, worlds 1000–1079, refill schedule, batch 8 (condition 2: batch 4).
  Setup took 06:10–06:22Z; the harness ran 06:22:39–07:20:18Z. The pod was then removed by
  `lium job run`, and outputs were copied back (`lium_job.json`: 4,366 s, **$0.424**).
- **Progress:** condition 1, 46 of 80 episodes saved (`episodes_partial.jsonl`). About 57 s per
  episode, ~20 decode tok/s.
- **Crash, from `run.log`:** an 8-row turn ran out of memory and was split 8 → 4 → 2. The 2-row
  call failed too, and the single row (world 1013, condition 1, turn 139) died with
  `torch.OutOfMemoryError` while PyTorch held 22.71 GiB.
- **Cause:** the halving retry ran inside the `except` block, where the caught exception's
  traceback keeps the failed forward pass's activations alive. So every smaller retry started
  with the memory still full. The conversations themselves are not huge: the longest finished
  condition-1 conversation is ~6k tokens.
- **Fix (harness):**
  - the retry runs after the `except` block, once memory is freed;
  - a batch whose padded prompt tokens exceed `max_batch_tokens` (24,000) is split before it
    runs, deterministic and logged;
  - a single episode that still can't fit raises an error instead of being swallowed.
- **Data:** the 46 saved episodes are **not used**. The relaunch starts fresh, so every episode
  comes from one code version.
