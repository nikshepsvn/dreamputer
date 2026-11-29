# E5 verdict (pre-registered test, n = 300 worlds per split)

**E5 FAILS.** Under E5-21, S2-KD must pass H1–H5. It passes H1, N1 and N2, and fails H2, H3, H4
and H5. Bars and recipes are unchanged from the pre-test report (227419c). QwenPU/Qwenputer is
by Divyansh Agrawal (code MIT, weights Apache-2.0).

Sources:
- Bars: `bars_s2.json` and `bars_s1.json` (analyze.py).
- Raw records: `test/job_*`.
- Log: `test_eval_log.jsonl`.
- Extras: `test_extras.json`.

Statistics are paired differences with a 95% cluster bootstrap over worlds (10,000 resamples).

## S2-KD (decides E5)

| bar | result | value [95% CI] | needed |
|---|---|---|---|
| H1 T4 binding, held-out worlds, correct − none | **pass** | +36.7 [30.9, 42.5], n = 278 | ≥ +15, CI > 0; and correct > B1 (+38.1 [32.4, 43.9]) |
| H2 T2 held-out mechanic, seen&differs, correct − none | **FAIL** | +5.8 [4.3, 7.4], n = 981 | ≥ +10 |
| H3 correct − B3 | **FAIL** | held-out-mechanic pairs −5.5 [−6.9, −4.1]; held-out-world T2 +1.1 [0.3, 1.8] | both CI > 0 |
| H4 wrong/shuffled − none, 12 tests | **FAIL** | 11 of 12 below the margin; mech:shuffled:T2 +3.0 [0.9, **5.0**] | upper CI < 3.67 |
| H5 text KL at r = 0 | **FAIL** (pre-stated) | KL .824, top-1 .663 | ≤ .02 and ≥ .97 |
| N1 T1 held-out worlds, correct − none | pass | +20.004 (982/4909) [18.7, 21.3] | ≥ +20 |
| N2 T1 held-out mechanic, correct − none | pass | +17.9 [16.5, 19.4] | CI > 0 |

Reported beside H1, with no bar:
- correct − condition 5 (the same readout as text), T4 binding, held-out worlds: **−16.6
  [−21.9, −10.8]**.
- On test, text beats injection, as it did on dev.

## S1-KD (secondary, not counted; H4 vs null per E5-20)

| bar | result | value |
|---|---|---|
| H1 | FAIL | +7.6 [4.7, 10.8] |
| H2 | pass | +28.8 [24.1, 33.2] |
| H3 | FAIL | −1.3 [−3.2, 0.5]; world T2 −3.0 |
| H4 | FAIL | 3 of 12 over the margin (all on T2) |
| H5 | pass | bitwise identical to base at r = 0 |
| N1 | pass | +51.8 |
| N2 | pass | +40.0 |

## Test accuracies (held-out worlds / held-out mechanic)

| model / cond | T1 | T2 | T2 s&d | T4 binding |
|---|---|---|---|---|
| S2 correct | .964 / .878 | .973 / .710 | .999 / .498 | .381 / .283 |
| S2 none | .764 / .699 | .842 / .562 | .866 / .439 | .014 / .072 |
| Condition 5 text | .975 / .933 | .978 / .768 | .999 / .586 | .547 / .555 |
| Condition 5 text_null | .757 / .736 | .827 / .646 | .769 / .369 | .050 / .162 |
| B2 (practice log as text) | .853 / .770 | .879 / .659 | .923 / .438 | .320 / .331 |
| B3 (readout MLP) | .885 / .820 | .963 / .752 | 1.0 / .553 | – |
| B1 (computer alone) | .914 / – | – | – | 0 / – |
| Base Qwen | .417 / .445 | .248 / .262 | .247 / .252 | .004 / .003 |

## Leakage and limitations

- **§6.3 second clause fails.** On the held-out mechanic, S2 *none* beats base (B0) by T1 +25.4
  [23.4, 27.4], T2 +30.0 [26.8, 33.1] and seen&differs +18.8 [14.3, 23.2]. All are well beyond
  the CI.
  - This compares a task-trained model with an untrained base, so a gap is expected from general
    task competence (question format, the shared rules).
  - It can't be leakage of the held-out mechanic itself. Teleport is absent from all training and
    dev worlds, and glyphs are randomised per world, so no fixed symbol could carry its meaning.
  - The map-only glyph probe (§6.3, first clause) was the proper detector for any remaining
    glyph leakage, and it was not built. (The separate AI reviewer agent, @dp-review, concurs.)
- **The readout acts partly as a generic signal on the held-out mechanic.** For S2 on test-mech
  T2:
  - shuffled − none is +3.0 [0.9, 5.0], above zero (this is the H4 failure);
  - wrong − none is +1.3 [−0.8, 3.4].
  - So on the new mechanic, part of the readout's T2 effect does not depend on the correct
    state.
- **Not built:**
  - The map-only glyph probe (§6.3).
  - Per-condition prompt-byte hashes (§6.6).
  - §5.4, the live-circuit end-to-end. Readouts came from ref.py-equivalent taps, so this result
    says nothing about live-circuit injection.
- Test text vs training text (§6.7) is covered only at the world level, by layout hashes.
- Fold B (held-out ice) was not run.
- One test job failed to boot (a lium validator restart; nothing was evaluated). It was rerun
  unchanged and is logged.

## Reading

- Injected skill state does carry usable, state-specific information. On held-out worlds,
  correct − none is +37 pts on the binding planning questions, and wrong/shuffled readouts hurt.
- But it transfers poorly to the held-out mechanic (H2).
- It never beats a small MLP reading the same numbers (H3).
- Writing the same readout as text works better (+17 pts) and is simpler.
- At the scale tested (Qwen3.5-0.8B, LoRA r16, λ = 3 KD), the LoRA damaged ordinary text (H5).
- S1 (projection only, frozen Qwen) keeps text exact and transfers to the new mechanic (H2
  +29), but barely helps planning (H1 +7.6).
