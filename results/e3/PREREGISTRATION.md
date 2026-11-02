# E3 stage B pre-registration

Committed before any full-run episode, after the dev calibration below. Fixed for every condition:

| Setting | Value |
|---|---|
| Worlds | held-out test + testb (1000–1159), random glyphs, in id order. If the cap forces a reduction, the reduced set is a **prefix by id**, committed here before any condition 2/3 episode runs, with its lower power stated |
| Model / serving | Qwen3.5-4B bf16, vLLM 0.32.0, greedy (temperature 0), prefix caching on (`mamba_cache_mode=align`) if the on/off check passes; one backend for all conditions |
| Turn budget | **max_new_tokens = 1,536** per turn, stop at `</tool_call>` (confirmed on dev worlds 2000–2059, never on held-out worlds) |
| Truncated turn | a turn that hits the budget with no tool call **ends the episode as a failure**, flagged `error = "truncated"`; reported per condition (`episodes_ended_by_truncation`) next to every success rate. Same rule in every condition |
| Episode end | first success, or k = 3 failed attempts (50 moves each); the explanation is asked right after |
| Practice | budget 800, 10 dreams, seed 1 (stage A, exact on the circuit) |
| Batching | refill, batch 32 (condition 2: same), layout logged; no mixing of backends or schedules within a condition |
| Primary comparison | condition 2 (experience as text) vs conditions 3 and 3b, on success_any with Wilson 95% CIs; explanations scored blind (pilot unscored) |

## Dev calibration of the turn budget

(filled in from the dev run: truncation rate per condition at 1,536 tokens)
