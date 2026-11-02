# Full stage B, job 1: FAILED (CUDA out of memory), no episodes kept

- **Command:** `code/e3/pod/full_b1.sh` → `stage_b.sh stageB_full_job1 80 16 0`: Qwen3.5-4B, 80 held-out
  worlds (1000–1079), lockstep batch 16, RTX 4090 (24 GB).
- **Start / end:** started 2026-11-01T20:11:43Z. The harness died at **22:32:20Z** (`job.out`):
  `torch.OutOfMemoryError` in the prefill attention (SDPA), trying to allocate 2.37 GiB with
  375 MiB free (`run.log`, last lines). Before that, the caching allocator had logged 89 out-of-memory
  retries (from 20:33Z onward, nearly continuous after 21:39Z), so the job was also running far
  below the pilot's speed.
- **Likely cause:** batch 16 of long prompts. Condition 2's prompts are ~5.8–6.7k tokens and grow
  each turn, and HF `generate` re-encodes the whole conversation every turn. Batch 5 (the pilot)
  fit; batch 16 did not. Not verified which condition it was in: the job predates the per-chunk
  progress lines.
- **Data lost:** this harness version wrote episodes only at the end, so nothing from the
  ~2.3 h of job 1 was kept. Only `run.log` and `job.out` survive (here).
- **My error:** the exit monitor had expired and I didn't re-arm it, so I missed the crash for
  about an hour. The GPU sat idle from 22:32Z until the pod's scheduled removal at 23:37:38Z.
  Job 2 was never started.
- **Not affected:** stage A (exact, committed in `results/e3/gpu_practice`) and the pilot
  (`results/e3/stageB_pilot`).
