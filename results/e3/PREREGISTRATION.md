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
| Primary comparison | condition 3 vs condition 2 (experience as text), and condition 3b vs 2, on success_any per world. Explanations scored blind (the pilot's unscored) |

## Pass bar (BRIEF E3: "condition 3 beats condition 2 by a clear margin on held-out worlds, at comparable cost")

**Clear margin:** both of the following.

- success_any(3) − success_any(2) **≥ 0.15** (15 percentage points).
- A paired **exact McNemar test** on per-world success (3 vs 2) gives **p < 0.05**, two-sided.

Also reported:

- A **world-level paired bootstrap** 95% CI of the difference (10,000 resamples, seed 0).
- Wilson CIs per condition, as description only.

The same bar is applied to 3b vs 2, which is the evidence that Qwen itself used the skill. 3 vs 2
measures the system (Qwen plus the inner learner).

**Comparable cost:** both medians per world, condition 3 over condition 2.

- **Total GPU-seconds**, practice counted **at B = 1** (`practice_gpu_seconds_alone`) plus each
  episode's own text and tool time: ratio **≤ 2.0**.
- **Decode tokens:** ratio **≤ 2.0**.

Real interactions are equal by construction (800 practice or log moves plus acts). The
batch-share practice cost is reported as well, but the bar uses B = 1.

**Verdict:** PASS if the margin and the cost bars both hold. Otherwise FAIL, reported plainly
with every number.

## Serving check (decided before its results were seen)

Prefix caching (vLLM, `mamba_cache_mode=align`) is used for the full run only if the on/off
run on worlds 1000–1004 (all 5 conditions, 25 episodes) meets both:

- **≥ 50% of episodes identical** end to end;
- **success_any agrees in ≥ 80% of episodes**.

Otherwise the full run uses vLLM with prefix caching off. Every condition uses the same setting.

## Dev calibration of the turn budget

(filled in from the dev run: truncation rate per condition at 1,536 tokens)
