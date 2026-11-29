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

> **Note added 2026-11-29 (deviation; the text above is unchanged):** the explanations were not
> scored blind. The 825 explanations were scored by a heuristic and were never blind-graded. See
> the paper's Limitations section ("E3 is cap-sensitive", `docs/paper/paper.tex`) and
> `results/ALL_RESULTS.md` (E3, "Not done").

## Parallel partition (declared before the run)

The full run is split into 4 bounded Lium jobs running in parallel, by world id:

| Job | Worlds |
|---|---|
| 1 | 1000–1039 |
| 2 | 1040–1079 |
| 3 | 1080–1119 |
| 4 | 1120–1159 |

Every job uses the same serving settings and batch layout (`code/e3/pod/job_full_vllm.sh`).
`aggregate_stage_b.py` merges them and refuses mismatched model, build, batch size or schedule.

If a job fails, it is resumed or re-run with the same settings; worlds aren't reassigned or
dropped. If the $12 cap forces a reduction, the reduced set is the **prefix of whole jobs in this
order** (1, then 2, …), declared before any episode of the dropped jobs runs.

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

**Result** (`results/e3/stageB_vllm_cache_check/`, job started 11:08Z; criterion committed 11:11Z,
before the results came back):

| Criterion | Result | Bar |
|---|---|---|
| Episodes identical end to end | **0 of 25** | ≥ 50%: fails |
| success_any agreement | 22 of 25 (88%) | ≥ 80%: passes |
| Prefix-cache hit rate (on) | 75.6% | logged |

Divergence most often starts at turn 1, the first turn where a cache hit is possible.
→ **The full run uses vLLM with prefix caching OFF (`CACHE=off`).** The off run's harness time
(135.8 s) was below the on run's (170.4 s), so this costs no speed here.

## Dev calibration of the turn budget (done; dev worlds only)

Setup: `results/e3/stageB_vllm_devcal/`, dev worlds 2000–2019, all 5 conditions (100 episodes),
vLLM 0.32.0, 1,536 tokens per turn, refill batch 32. Harness time 786.9 s; job $0.178.

| Condition | n | success_any | ended by truncation |
|---|---|---|---|
| 1 alone | 20 | 0.70 | 2 |
| 2 text_exp | 20 | 0.90 | 1 |
| 3 practice | 20 | 0.95 | 0 |
| 3b practice_text | 20 | 0.95 | 1 |
| 4 restored | 20 | 0.95 | 0 |
| **all** | **100** | | **4 (4%)** |

**What the 4 truncated turns contain:** long repetitive reasoning, with unique-word ratios of
0.18–0.34. Examples: re-tracing the same moves in a loop, transcribing the log or the grid cell
by cell. These are runaways, not answers cut short. A larger budget would mostly lengthen the
loops.

**Decision:** keep **max_new_tokens = 1,536**. A truncated turn ends the episode as a failure
(`error = "truncated"`), in every condition, reported per condition next to every success rate.
(These dev episodes ran with prefix caching on; the budget question doesn't depend on caching.)

## Result (full run, all 160 worlds; computed only by `aggregate_stage_b.py`)

- **3 vs 2: PASS.** diff 0.156 (26/1 discordant), exact McNemar p = 4.2e-7, bootstrap 95% 0.100–0.219;
  GPU-s ratio 0.95, decode ratio 0.50.
- **3b vs 2: FAIL** on margin. diff 0.113 (24/6), p = 0.0014, bootstrap 0.050–0.175; cost ratios 0.96 / 0.61.
- Not pre-registered, reported beside it: 24 of the 26 3-vs-2 wins are text_exp episodes ended by
  truncation; excluding truncated worlds the difference is +0.8 points (130 worlds). See
  `REPORT.md` (stage B) and `stageB_full/sensitivity.json`.
- Dev under-predicted condition-2 truncation: 1/20 dev episodes vs 30/160 here. A post-hoc read of
  8 of the 30 truncated turns found 2 runaways, 4 circling and 2 possibly converging, so whether the
  1,536 budget decided the outcome is unresolved (2 rescued worlds would flip 3 vs 2 to FAIL).
