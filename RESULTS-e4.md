# E4. Learning a person's preferences: CPU stage

Built on Divyansh Agrawal's **QwenPU** (code MIT): every learner run below executed on its
reference RV32 machine `chipformer/rv/ref.py` (`vendor/QwenPU` @ `5af1fc0`), which is the spec the
compiled circuit in Qwen3.5-4B's weights is checked against token for token. Nothing here ran on
a GPU or on the compiled layers. All numbers come from the runs logged in `results/e4/`.

**Status:** the CPU stage is done. **The E4 pass bar has not been evaluated.** It compares the
bandit with *Qwen keeping a text memory note*, and that baseline needs Qwen, so this stage only
designs and plumbing-tests it (§5). What the CPU stage does show: an exact, inspectable bandit
on the RV32 machine that learns the user's table, beats random, the hindsight "most common
style" and a context-free learner, and recovers from drift, at a measured trace cost per decision.

## 1. Setup

**Simulated user** (`code/e4/pref.c`, `U_*` functions; its own RNG stream, so every algorithm
faces the same situations and acceptance draws for a given seed):

- 8 situations: recipient {manager, teammate, client, friend} × urgency {normal, urgent}, with
  fixed frequencies (percent) 15/5/25/10/15/5/20/5 (manager-normal … friend-urgent).
- 8 styles: {formal, casual} × {short, long} × {bullets, prose}.
- A hidden preferred style per situation. Each user (seed) has a default style, and each
  situation keeps it with probability ½; otherwise it prefers one of the other 7 styles.
- Accepts with probability 3482/4096 = **0.8501** if the draft is in the preferred style, and
  819/4096 = 0.1999 otherwise.
- **Drift:** at interaction N/2 = 500 (of N = 1000), the preference of teammate/normal (the most
  frequent situation, 25%) changes to one of the other 7 styles.

**Learners** (fixed point, RV32IM, no FPU/libc). Counts are Q8 and means Q12. Each arm's
posterior summary is cached and recomputed only when its counts change.

| config | rule |
|---|---|
| `ts` | Thompson sampling. Each arm's Beta(1+s, 1+f) posterior is approximated by a normal with the same mean and variance, with noise from an Irwin-Hall sum of 4 random bytes. |
| `ts_d99` | `ts` plus evidence decay: each visit to a situation multiplies its counts by γ = 4055/4096 (0.990) |
| `ucb` | UCB1: mean + sqrt(C · 2 ln T / n) with C = 1 (textbook). ln is a piecewise-linear log2. |
| `ucb_c025` | UCB1 with C = 0.25 |
| `ctxfree_ts` | `ts` with one count table for all situations (context-free learner) |

**Baselines** (same program, same user stream): `random`; `fixed`, the user's most common
preferred style, frequency-weighted, **read from the hidden table** (a hindsight upper bound for
any single style); `oracle`, which knows the table, including the drift.

**Selection, done before the reported runs:** `ts`, `ucb` and the three baselines were fixed in
advance. The decay γ and the UCB C were tuned on **dev seeds 1001–1060**, which are disjoint
from the reported seeds 1–200 (`results/e4/table_dev.md`, 15 configs). Decay γ ∈ {0.90, 0.95,
0.98, 0.99} and UCB C ∈ {1, 0.5, 0.25}, with and without decay, were tried. γ = 0.99 was the
best decayed TS, and C = 0.25 without decay was the best UCB. The decayed UCBs were worse on dev.

**Metrics** (code: `code/e4/analyze_e4.py`). *p_t* is the exact acceptance probability of the
chosen style (0.8501 or 0.1999). The simulator knows it, and it is less noisy than the 0/1
accepts. *Oracle* = 0.8501, so 80% of oracle = 0.680.

- **t80:** the first t ≤ 500 at which the mean p over the last 50 interactions is ≥ 0.680
  (per seed; *censored* if not reached before the drift). The floor is 50, set by the window.
- **t80 pop.:** the first t at which the across-seed mean p_t (trailing 20) is ≥ 0.680.
- **Recovery:** after t = 500, the visits to teammate/normal until 8 of the last 10 pick the new
  style (8/10 is the smallest count whose expected acceptance, 0.72, clears 0.680). It is also
  given in interactions since the drift. The floor is 10 visits (oracle: 37 interactions).
  *Censored* if not reached by t = 1000. The median number of teammate/normal visits after the
  drift is 125.
- **Tokens/decision:** exact ref.py trace tokens. Each record is charged to the function holding
  its PC (`code/e4/refrun_e4.py`). *Learner* = `L_*` (choose + update). *Total* adds the user
  simulator (`U_*`, 100 tokens/decision) and the harness (loop, 1-byte log, final report).

## 2. Results (seeds 1–200, N = 1000, ref.py)

`results/e4/table.md`. Raw per-run records: `results/e4/runs/<config>.json`. Per-seed metrics:
`results/e4/summary.json`. Curves (mean p_t in blocks of 25): `results/e4/curves.csv`.
Medians are shown as [p25–p75].

| config | n | accept rate (mean) | exp. accept pre-drift | post-drift | last 200 | t80 | t80 pop. | recovery, drift-sit. visits | recovery, interactions | learner tok/decision | total tok/decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 200 | 0.849 | 0.850 | 0.850 | 0.850 | 50 [50–50] (floor) | 1 | 10 [10–10] (floor) | 37 [32–45] | 0 | 121 |
| **ucb_c025** | 200 | **0.690** | 0.628 | **0.754** | **0.806** | 208 [180–246] | 249 | **30 [21–39]** | **112 [77–163]** | 780 | 919 |
| ts | 200 | 0.681 | **0.658** | 0.704 | 0.756 | **196 [174–232]** | **210** | 89 [70–101], **65 censored** | 351 [269–411], 65 cens. | 724 | 864 |
| ts_d99 | 200 | 0.667 | 0.627 | 0.709 | 0.760 | 224 [188–263] | 264 | 59 [45–73], 1 cens. | 236 [163–285], 1 cens. | 2,470 | 2,612 |
| ucb (C = 1) | 200 | 0.531 | 0.457 | 0.606 | 0.637 | 451 [434–483], **176 cens.** | never | 21 [14–31] | 80 [57–122] | 786 | 925 |
| ctxfree_ts | 200 | 0.477 | 0.493 | 0.461 | 0.468 | 154 [95–341], 130 cens. | never | 58 [27–95], 169 cens. | 209 [101–332], 169 cens. | 713 | 851 |
| fixed (hindsight) | 200 | 0.501 | 0.551 | 0.450 | 0.451 | 58 [50–210], 119 cens. | never | 10 [10–10], 195 cens. | 37 [24–56], 195 cens. | 0 | 126 |
| random | 200 | 0.281 | 0.281 | 0.280 | 0.281 | never | never | never | never | 21 | 151 |

(*t80* and *recovery* medians are over the uncensored seeds only; the censored count is next to
each. For `fixed`, the uncensored seeds are users whose default style covers most situations.)

**Exactness:** for all 1,600 reported runs and all 900 dev runs, the RV32 program's output on
ref.py was byte-identical to the natively compiled program's (`native == ref`: yes for every
config), with no faults. The Python port of the user (§5) reproduces `pref.c` byte for byte
(`textmem_harness.py --selftest`: oracle/fixed/random builds, 6 seeds).

**Paired comparisons** (same seed, so the same user and the same draws; censored = never):

- Recovery after drift: `ucb_c025` needs fewer drift-situation visits than `ts` on 192 of 200
  seeds (7 more, 1 tie), and fewer than `ts_d99` on 174/200. `ts_d99` beats `ts` on 191/200.
- t80: `ts` is faster than `ucb_c025` on 114/200 seeds, and `ucb_c025` is faster on 84 (2 ties).

**Inspectable:** at the end of each run the program prints the learned table in words, e.g.
`ucb_c025`, seed 1:
`teammate/normal: formal long bullets p=0.71 n=47 ok`. The fraction of the 1,600 final table
rows that match the user's current preference is: ts_d99 0.998, ucb_c025 0.993, ucb 0.986,
ts 0.961, ctxfree_ts 0.453. For the drifted row alone: 200/200, 192/200, 182/200, 143/200 and
32/200 respectively.

### What the numbers say

- **The contextual bandit learns the table.** In the last 200 interactions, `ucb_c025` reaches
  0.806 expected acceptance (95% of the 0.850 oracle). Random gets 0.281, and the hindsight
  single best style gets 0.451.
- **Interactions to 80% of oracle:** about 200 (median t80 196 for `ts`, 208 for `ucb_c025`, and
  every seed reaches it before the drift). Most of that time goes on the rare situations: the
  four 5–10% situations get 25–50 visits in 500 interactions, across 8 styles each.
- **Drift is the main trade-off.** Plain TS learns fastest, but it doesn't recover within 500
  interactions on 65/200 seeds: the old style's evidence from up to about 125 pre-drift visits keeps it pinned.
  Decay fixes that at γ = 0.99 (1 censored seed), at the cost of slower first learning and
  3.4× the tokens. Recomputing all 8 posteriors per update needs 8 integer square roots. The
  less greedy UCB with C = 0.25 recovers fastest of the non-oracle learners (30 visits, about
  112 interactions) with no decay at all, and learns the table about as fast as TS. UCB at the
  textbook C = 1 over-explores 8 arms × 8 situations at this horizon: it fails t80 on 176/200
  seeds.
- **Context matters:** the context-free learner and the hindsight fixed style plateau at
  about 0.45–0.47.
- **Cost:** 720–790 learner trace tokens per decision for the undecayed learners, about 2,470
  for decayed TS. The user simulator is 100 tokens per decision, and it isn't part of the GPU
  stage, where the user is outside the machine. At QwenPU's published L4 executor speed of
  about 3,300 tokens/s, 780 tokens is about 0.24 s per decision. **That is a projection, not
  measured on a GPU** (E1 measures real speed). For scale, the brief gives about 62 ms per Qwen
  text token on an L4. The text-memory baseline rewrites a note of up to 120 words every
  interaction, which would put it at several seconds per decision. That too is a projection; it
  hasn't been run.

### Surprises and failures, reported as found

- A first TS version, which recomputed each arm's posterior sd with an integer square root at
  every decision, cost **2,655 learner tokens per decision** (ref.py, seed 1, 2,654,532 learner
  tokens / 1000). Caching the posterior summary brought it to 724 with an identical decision
  rule. The reported numbers are all from the cached version.
- Decay at γ ≤ 0.98 hurt more than it helped on the dev seeds: γ = 0.95 gives 0.598
  last-200 expected acceptance vs 0.764 with no decay. Decaying every arm of a situation keeps
  the posteriors wide, so TS keeps re-exploring 8 styles.
- **Persistence bug, found and fixed:** the first restore test reported "no skill stored" for
  every seed. In the recall-only build, the skill block was a `static` that the program never
  writes, so clang folded its contents to zero. The fix gives it external linkage. Re-checking
  after the fix (`results/e4/check_rebuild.log`): the four learner ELFs give identical output
  and identical exact token counts on seeds 1–3. The `random`/`oracle` builds give identical
  output but **+27–28 tokens per whole 1000-interaction run** (one-time header-write codegen).
  The table reports the tokens as run.

## 3. Saving and restoring the learned preferences (skill files)

`code/e4/persist_e4.py`, seeds 1–20, ref.py, results in `results/e4/persist_<learner>.json`.

The skill is the 544-byte block at RAM 0x5000: an 8-word header (magic `E4PF`, format version 1,
task ID, NS, NA, algorithm, decay, user ID) plus the counts. After learning (1000 interactions),
the block is copied into a fresh **recall-only** program. That program checks the header, then
acts greedily for 1000 interactions on the user's current (post-drift) table, with no learning.

| learner | restored: accepted / 1000 (median [min–max]) | restored: median correct | tok/decision (whole program, includes user sim) | empty block | another user's block | another user's block, check compiled out |
|---|---|---|---|---|---|---|
| ucb_c025 | 848 [697–882] | 1000 / 1000 | 270 | "no skill stored" (exit 2), 20/20 | **REFUSED** (exit 3), 20/20 | accepted 240 [196–494] |
| ts | 835.5 [666–882] | 1000 / 1000 | 270 | "no skill stored", 20/20 | **REFUSED**, 20/20 | accepted 242.5 [196–494] |

The header check is what prevents the silent failure the brief warns about (§6): another user's
preferences load without complaint and drop acceptance to about the random level.

## 4. Commands (all logged; seeds in each JSON's `meta`)

```
# dev sweep (selection), seeds 1001-1060, 15 configs
vendor/QwenPU/.venv/bin/python -I code/e4/run_e4.py --seeds 60 --seed-start 1001 --tag _dev --workers 7
python3 -I code/e4/analyze_e4.py --tag _dev
# primary, seeds 1-200
vendor/QwenPU/.venv/bin/python -I code/e4/run_e4.py --seeds 200 --workers 6 \
    --only random,fixed,oracle,ctxfree_ts,ts,ucb,ucb_c025,ts_d99      # log: results/e4/run_primary.log
python3 -I code/e4/analyze_e4.py
# persistence, seeds 1-20
vendor/QwenPU/.venv/bin/python -I code/e4/persist_e4.py --seeds 1-20 --learner ucb_c025
vendor/QwenPU/.venv/bin/python -I code/e4/persist_e4.py --seeds 1-20 --learner ts
# rebuild check after the persistence fix
vendor/QwenPU/.venv/bin/python -I code/e4/check_rebuild.py ts,ucb_c025,ts_d99,random,oracle,ucb 1-3
# user-model port check
python3 -I code/e4/textmem_harness.py --selftest
```

Toolchain: Homebrew clang 21.1.5 `--target=riscv32-unknown-elf -march=rv32im_zba -O2` + ld.lld
20 (`code/e4/build.sh`). Native: Apple clang `-O2 -DNATIVE`. Host: macOS arm64. Wall time on a
shared machine: the dev sweep took 71 minutes and the primary run about 28 minutes.

## 5. The text-memory baseline: designed, not run

`code/e4/textmem_harness.py`. Qwen keeps a free-text "user preferences" note. For each request it
picks a style from the note (JSON reply), then rewrites the note after the accept/reject. The
design is fair to it in these ways:

- It faces the **same user and the same draws**: `SimUser` is an exact Python port of the
  `U_*` functions, verified byte for byte against `pref.c`.
- It gets **the same signal**: accept/reject of the chosen style only.
- It gets **the same prior knowledge**: it is told the situation and style spaces, and nothing
  about the hidden table.
- It has **bounded memory**: a 120-word note, against the bandit's 512 bytes of counts.

An unparseable reply counts as a random style and is logged. The harness writes the same
per-interaction code line as `pref.c`, so `analyze_e4.py` scores both with the same code.

- Backends: `hf` (transformers, `Qwen/Qwen3.5-4B`, greedy decoding, thinking off), `openai`
  (any OpenAI-compatible server, such as vLLM serving Qwen), and `mock` (a keyword stand-in used
  only to test the plumbing; its numbers are not results and none are reported).
- Plumbing test: `--backend mock --seeds 1-3` ran end to end. Its output was deleted and is not
  reported.
- Cost to run: 2 LLM calls per interaction × 1000 interactions × seeds. With greedy decoding at
  batch 1 that is too slow for 200 seeds. The recommended GPU-stage plan is vLLM with all seeds
  batched, a subset of seeds (for example 1–50) to bound spend, and the same t80 and recovery
  metrics. Per the brief's spend rules, **ask before any single job over 4 GPU-hours**.

**What decides the E4 pass bar:** the bandit (`ucb_c025`: t80 = 208 [180–246] interactions,
recovery 30 [21–39] drift-situation visits / 112 [77–163] interactions) must beat
`textmem_hf` on both measures over the same seeds.

## 6. GPU-stage plan (not started)

1. A `-DBRIDGE` build of `pref.c` following QwenPU's `env/calc/calc.c` pattern. It parks on the
   exit ecall and offers three tools: `style(recipient, urgency)` → "formal short bullets";
   `feedback(recipient, urgency, style, accepted|rejected|edited:<style>)` → update; and
   `explain_prefs()` → the learned table above. The skill block keeps its labeled header.
2. Qwen maps each free-text request to situation codes. Check this mapping against labels;
   errors here are a cost the CPU stage doesn't have.
3. Qwen writes the draft in the chosen style. A user model judges the style it sees, so the
   style adherence of the draft is measured, not assumed. The user model then accepts, rejects
   or edits. Edits become style signals for **both** the bandit and the text-memory baseline.
4. Validate every bridge run's trace against ref.py (rule 2), and report tokens per decision on
   the real executor next to the 780 measured here.
