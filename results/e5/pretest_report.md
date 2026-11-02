# E5 pre-test report (dev only; no test data seen)

Written 2026-11-02 before any evaluation on A-test-world or A-test-mech.
`results/e5/test_eval_log.jsonl` does not exist yet. QwenPU/Qwenputer is by Divyansh Agrawal
(code MIT, weights Apache-2.0).

## What decides E5 (pre-registered)

- **E5-21 (868e24d):** E5 passes iff **S2-KD** passes H1–H5. S1-KD is secondary and not counted.
- **E5-20:** S1's H4 is judged vs **null** (a valid readout with every value zero). S2 keeps H4
  vs **none**, with "vs null" reported as a secondary.
- **Power gate (9444a07):** test n = 300 worlds per split. H4 margins: S2 3.7 pts (vs none),
  S1 3.9 pts (vs null).
- **KD deviation (DESIGN §3.1):** loss += λ·KL(base‖model), with λ = 3 by the fixed rule. No λ in
  {0.3, 1, 3} met the select-set target, so the rule took the largest.

## Dev results (A-dev, 200 worlds, high budget)

| model / condition | T1 | T2 | T2 seen&differs | T4 | T4 binding |
|---|---|---|---|---|---|
| S2-KD correct | .962 | .969 | 1.0 | .672 | .473 |
| S2-KD none | .771 | .838 | .881 | .037 | .027 |
| S2-KD null | .763 | .826 | .845 | .016 | .016 |
| S2-KD wrong | .491 | .722 | – | 0 | – |
| S2-KD shuffled | .532 | .733 | – | .008 | – |
| S1-KD correct | .933 | .944 | – | .432 | .082 |
| S1-KD none | .392 | .254 | – | 0 | – |
| S1-KD null | .522 | .711 | .659 | 0 | 0 |
| S1-KD wrong | .365 | .694 | – | 0 | – |
| S1-KD shuffled | .431 | .713 | – | .008 | – |
| Condition 5 (text) | .975 | .976 | 1.0 | .781 | .652 |
| Condition 5 text_null | .774 | .828 | .766 | .065 | .044 |
| B2-KD (practice log as text) | .862 | .864 | – | .542 | .321 |
| B1 (computer alone) | .911 | – | – | .469 | 0 |
| B3 (readout-only MLP) | .884 | .962 | 1.0 | – | – |

Paired dev comparisons (95% cluster bootstrap over worlds; the same code analyze.py uses on test):

- S2 correct − none, T4 binding: **+44.6** [37.5, 51.6] (H1 needs ≥ +15).
- S2 correct − none, T2 seen&differs: **+12.0** [9.6, 14.4]. This is dev, not the held-out
  mechanic. H2 needs ≥ +10 on test-mech.
- S2 correct − B3, T2 all: +0.75 [−0.06, 1.56]. **On seen&differs both are at 1.0, so the
  difference is exactly 0.** H3 needs CI > 0 on both, so **H3 is expected to fail** unless test
  differs.
- S2 correct − text (condition 5), T4 binding: **−17.9** [−25.5, −10.9]. On dev, the readout does
  worse than the same information as text. This is reported beside H1 and carries no bar.

## H5 (text fidelity, 16 prompts, 32 tokens; bar: KL ≤ 0.02 and top-1 ≥ 0.97 at r = 0)

| model | (a) KL / top-1, no skill | (b) KL / top-1, skill on every token |
|---|---|---|
| S1-KD | 0 / 1.0 (bitwise identical: passes) | .348 / .770 |
| **S2-KD** | **.824 / .663 (FAILS)** | 1.325 / .599 |
| text (cond. 5) | .455 / .764 | (same; no readout) |
| B2-KD | .305 / .805 | (same) |

The noise floor is 0.00065. **S2-KD's H5 fails on its pre-registered prompts, so E5 fails under
E5-21 whatever the test shows.** The test still runs, to report H1–H4 and N1/N2 as found.

## Samples and red-team (results/e5/samples/, f8a40e6; text model in results/e5/samples/text/)

- S2 correct pulls ordinary answers toward the task (e.g. "**Move 1** **Move 2**"). Shuffled
  gives "** Up** ** Up**…".
- S2 none and B2 give factual errors ("capital of Canada is **Toronto**") and repetition loops.
- S1 none is identical to base.
- Text model (condition 5), no skill:
  - None of its 16 outputs is identical to base.
  - No task coordinates or task vocabulary leak in.
  - Move words appear in 1 of 10 red-team outputs and 2 of 6 H5 outputs; base has them in 3 of
    6 H5 outputs.
  - Outputs stay fluent but repeat themselves: the museum answer loops on one sentence, and the
    "limerick" is two repeated couplets.

## Leakage checks (DESIGN §6)

- Done:
  - 1: frozen disjoint splits with layout-hash manifest and refuse-on-mismatch.
  - 1b: test-eval log, enforced in eval.py and b3.py.
  - 2: A-train/dev mechanics exclude teleport by construction in make_splits.py.
  - 4: taps equal ref.py RAM; RV32 readout check, 0 mismatches on 3,000 test worlds.
  - 8: wrong/shuffled/null controls.
  - 9: equal practice budget, by construction.
  - The data-cache hash is keyed on data.py.
- **Not built:**
  - 3: the map-only glyph probe.
  - 6: per-condition prompt-byte hashes.
  - 7: an explicit hash assert of test text against training text. The world-level layout hashes
    cover maps; questions are generated from them.
  - §5.4: the live 50-world end-to-end on the real circuit. Readouts come from ref.py-equivalent
    taps, verified above.
- The B fold (held-out ice) was "if budget allows" and is not run.

## Test plan (as registered)

`bash code/e5/pod/test.sh WORKDIR KDDIR 300`: five parallel bounded lium jobs, at most $2.15 in
total.

| job | conditions |
|---|---|
| s2 | none, correct, wrong, shuffled, null, b1 |
| s1 | none, correct, wrong, shuffled, null |
| text | text, text_null |
| b2 | b2 |
| base | base, text |

Both splits; b1 runs on test-world only. B3 runs locally on both splits. analyze.py runs for s2
(primary) and s1 (secondary). No change to bars or recipes after test data is seen.

## Spend

- E5 total: $13.77 (logged in results/spend.csv).
- Test jobs: at most $2.15.
- Stop: $19.50 under the $20 cap.
