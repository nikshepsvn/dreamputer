# vLLM smoke (5 worlds, all conditions): speed check; NOT used in results

- Qwen3.5-4B under vLLM 0.32.0 (prefix caching, mamba_cache_mode=align), refill batch 32, RTX 4090.
- Harness 108.8 s for 25 episodes (HF pilot: 522 s); ~165-180 decode tok/s; job $0.095 (lium job record).
- Found: the 400-token per-turn budget cut many turns mid-reasoning before the tool call, ending episodes (condition 2 worst: 3/5 episodes made no move). Fixed after this run: 1,536 tokens, truncated turns recorded, episodes ended by truncation flagged error="truncated".
