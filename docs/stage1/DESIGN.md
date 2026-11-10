# Stage 1 design: queryable skill tokens

> **Closed 2026-11-02: not run.** This design was written before E5's condition-5 result. That result
> (the same 32 values as text beat injection by 16.6 points) and the CPU prototype in §9, which did not
> learn the lookup, are why no GPU run followed. The document is kept as written, including cells
> marked pending; final numbers are in `results/ALL_RESULTS.md`.

Status: **design for approval, with a CPU prototype.** No GPU has been rented and nothing has been
spent. The only runs behind this document are the CPU checks in §9 (tiny random model and the
real tokenizer). Every other number is either copied from E5, with its source, or an estimate
labelled as one. GPU work waits for the user's approval **and** for E5's condition-5 result.

Built on Divyansh Agrawal's **QwenPU** and **Qwenputer** (code MIT; weights Apache-2.0 as a
modification of Qwen3.5). The compiled RV32 computer, its DeltaNet RAM, the exit and kept-dims
mechanism, the executor and `textcheck` are his work. Stage 1 also reuses E5's pipeline
(`code/e5/`): the frozen splits, the learner mirror, `readout()`, the KD recipe and the tiny
plumbing model. It adds a new way for Qwen to read the skill. Following E5, a saved skill is
called a **skill block**, not a "cartridge".

## 0. Summary

| Item | Proposal |
|---|---|
| Question | E5 gives Qwen the current state's 32 values as a constant residual nudge. If instead the **whole learned table** sits in front of Qwen as tokens it can attend to, can a frozen or lightly adapted Qwen *compose* with the skill (T4-style constraints, multi-step plans)? Can it do that and still keep chat exact when the skill isn't relevant? |
| Readout | One **skill row per reachable state** (cell × has-key). Each row is E5's verified 32-value `readout(w, sk, s)`, plus an address (x, y, key). A-dev: **median 39 rows, max 76** (§9) |
| Adapter | Shared encoder: value MLP + address embeddings, with the address grounded in Qwen's own frozen embeddings of coordinate tokens, + a 2-layer mixer over rows. **Arm X (primary):** gated cross-attention at layers {6, 12, 18}, Flamingo-style tanh(α) with α₀ = 0. **Arm C:** the same rows as soft tokens in context (LLaVA-style). **X+L:** X plus a LoRA gated by the same per-token gate |
| Gate | Per-token relevance gate m_t, read from the residual *before* the first injection layer, hard at eval. Closed → the layer is skipped. **A prompt whose gate stays closed is bit-identical to base Qwen even with a skill loaded.** S1 is exact only when no skill is loaded |
| Data | E5's frozen splits and skills (no new worlds), with new tasks that reward composition: off-focus lookups, forbidden cells (≥ 50% binding), waypoints, counterfactual walls, reachability counts. A **held-out composite** (forbid + waypoint together) is used only in test |
| Controls at equal information | **I-enc**: X's own encoder (mixer included) feeding E5's projection at every token, so the only difference from X is nudge vs query. **I-full**: E5's projection on the raw flattened table. **T-full**: the whole table as lossless text (median 2,949 tokens). Plus X without the mixer, E5's current-state arms, B1 / B1c (learned-model planner given the constraint) and B3t (a no-LM table model given the parsed constraint) |
| Bars | §7: composition gain over a *null* skill; X beats the nudge with the same encoder; X is non-inferior to T-full; X beats B3t on the composite; addressing controls; gate exactness with a skill loaded, including near-domain prompts. Test n is set by a dev power gate covering SQ1–SQ4 |
| Cost (estimate) | Full plan ≈ 34–47 GPU-h on one 4090 ≈ **$12–17** at the $0.35/h E5 paid. Decisive subset (X, I-enc, T-full, B3t) ≈ 15–22 GPU-h ≈ **$5–8**. Ask before either |

## 1. What E5 showed, and the diagnosis

E5 dev numbers after the KD retrain (A-dev, 200 worlds, high budget; `worktree-dp-e5-design` @
`0795012`, `results/e5/gpu/kd/full_*/runs/*_kd/eval_dev/summary.json` and `kl_h5.json`). These
are **dev only**; no E5 test result exists.

| | T1 | T2 | T4 | T4-binding (n = 184) | H5 KL, no skill | KL, skill loaded |
|---|---|---|---|---|---|---|
| S1-KD none / correct | .392 / .933 | .254 / .944 | .000 / .432 | .000 / **.082** | **0 (bitwise)** | 0.348 |
| S2-KD none / correct | .771 / .962 | .838 / .969 | .037 / .672 | .027 / **.473** | **0.824** (top-1 .663) | 1.325 |
| B2-KD (raw log as text) | .862 | .864 | .542 | **.321** | 0.305 (top-1 .805) | (no readout) |
| B1 computer alone | .911 | – | .469 | .000 | – | – |
| Condition 5 (values as text) | **pending** (job-f19cbabb) | | | | | |

Three things go wrong. I read all three as properties of the channel, not of Qwen.

1. **Lookups work, planning doesn't.** Frozen Qwen + nudge (S1) answers questions about the
   current state (T1 .93, T2 .94) but reaches T4-binding only .08. A detour needs facts about
   states the agent is *not* in, and the readout only ever describes the current state.
2. **The host did the addressing.** In E5's T2 the host set the readout's focus to the state the
   question asked about (`data.py`, `Piece(q, s)`). Qwen never had to find the relevant entry.
   A skill that can only be read at the host's chosen state cannot be queried.
3. **The nudge is always on.** P(r_t) is added at every token. With a skill loaded, unrelated
   chat drifts (S1-KD 0.35 nats, S2-KD 1.32), and the LoRA that buys S2's planning drifts even
   with no skill (0.82 nats). KD reduces the drift about 12× but no λ met the bar
   (`ALL_RESULTS.md`, E5 (d)).

S2's .47 shows that the information is enough to plan once the weights adapt. The cost is text
fidelity. Stage 1 asks whether a channel Qwen can *query* gets the planning without paying that
cost.

## 2. The readout: an addressable skill table

**Rows.** For every reachable state s of the world (cell × has-key; `data.reachable`), row s is
exactly E5's 32-value `readout(w, sk, s)` (`code/e5/data.py`). Its fields are Q(s, ·), the
learned dx/dy, reward, seen and terminal flags, the one-step lookahead max Q(nxt(s, a), ·), and
the present flag. Nothing new is invented, so every row inherits E5's provenance: it is learner
memory only, it never reads the true rule table, and it is Q12 exact. Unreachable states are
omitted. Measured on 50 A-dev worlds (§9): **17–76 rows, median 39**. The cap is 128 (8 × 8 × 2).

**Where it comes from on the computer.** The rows are a fixed, untrained decode of the skill
block (`struct Skill` at 0x3000 in E3's firmware). The host already taps that block exactly:
E3 stage A had 5/5 skill-block read-backs equal, and E5 has the A+B tap decode. E5 checked
`readout()` against the firmware's `write_readout()` for the focus states its check visited
(0 mismatches, all three test splits). **Gate 0 for stage 1:** extend `readout_check.py` to
*every* reachable state of every dev and test world (CPU, $0) before any GPU job. A firmware
`write_table()` that streams rows into `.readout` is possible but not needed.

**Addresses.** Each row carries (x, y, key). The encoder embeds them in two ways: learned
x / y / key tables, plus a learned linear map of **Qwen's own frozen input embeddings of the
coordinate tokens** (`SkillEncoder.address`, "grounded" addresses). The text "(3,2)" and row
(3, 2) therefore start in related codes. That is the cheapest way I know to let a frozen model
match a coordinate in the prompt to a row.

**Live table.** The table changes while the learner practices. Arm X re-encodes the rows on
every forward (≤ 76 rows, ~2M parameters, negligible), so the skill can update mid-conversation
without re-prefilling a prompt. That is one reason to prefer a side input (§3).

**Considered and deferred:** one token per (state, action), 7 values each. It is more finely
addressable but has 4× the tokens (median ≈ 156). It is an ablation if X passes.

## 3. The adapter: from rows to something Qwen attends to

All arms share one **encoder** (`code/stage1/skilltok.py: SkillEncoder`): value MLP (32 → 256
→ 256) + address embeddings → a 2-layer pre-norm Transformer over the rows (d_s = 256, 4 heads)
→ LayerNorm. Padding rows are masked. The mixer lets rows exchange information, for example to
propagate values. **It never sees the prompt, so it cannot solve a text constraint by itself.**
Any composition with the prompt has to happen in Qwen. That is the property the bars test.
The mixer could still **pre-compute plan-relevant features** (value propagation is half of path
planning). Review ST-1 points out that this would confound "query vs nudge". Two arms control for
it: **I-enc** feeds the *same* encoder output into E5's nudge, and **X-nomix** is X with the
mixer removed (`n_layers = 0`, rows encoded independently). SQ2 must hold on both (§7).

### Arm X: gated cross-attention side input (primary)

At the input of each layer l ∈ {6, 12, 18} (of 24; Qwen3.5's full-attention layers are 3, 7, 11,
15, 19 and 23, and the others are Gated DeltaNet):

  h_t ← h_t + m_t · tanh(α_l) · O_l · softmax(Q_l RMSNorm(h_t) · K_lᵀ / √64) · V_l

Q_l comes from Qwen's residual. K_l and V_l come from the skill tokens: 8 heads × 64, with no
RoPE, because rows are a set addressed by content and address code. α_l starts at 0, so at
init the block adds exactly 0 while α still receives a gradient, as in Flamingo. With the
prompt-side queries, **Qwen decides at each token which rows to read and how much**, the way a
VLM's text tokens read image patches. Qwen's weights stay frozen.

Why a side input and not tokens in context: (i) the gate can make it exact (§4); (ii) 18 of
Qwen3.5's 24 layers are DeltaNet, and tokens placed in context get folded into a decaying
recurrent state there, so only the 6 full-attention layers can look back at them freely,
while X gives Qwen its own softmax read at three depths; (iii) a live table (§2).

### Arm C: soft tokens in context (LLaVA-faithful comparison)

`SoftTokenAdapter`: encoder → 2-layer MLP to d → rescaled to Qwen's embedding RMS, bracketed by
learned ⟨skill⟩ ⟨/skill⟩ embeddings, and placed before the map as `inputs_embeds`. It is the
closest analogue of LLaVA. It is exact when no skill is loaded, but with a skill in context it
cannot be exact (measured on the toy, §9). Variable row counts use E5's length bucketing.
Padding is not needed inside a bucket of equal row count; otherwise pad rows are dropped, not
masked, because DeltaNet would still write them into its state.

### Variant X+L

X plus rank-16 LoRA on every linear map of layers ≥ 6, with the LoRA update multiplied by the
same per-token gate (`GatedLoRALinear`). It is the fallback if frozen X can't compose, as S1
couldn't. The gate keeps it exact when closed, unlike E5's always-on LoRA.

**Parameters** (meta-device count on the real configs, `proto_test.py`): arm X 6.39M on 0.8B
(10.32M on 2B, MLP gate included), of which the encoder is 2.19M; arm C 2.98M; the I-full projection 1.84M. Arm X's
extra forward FLOPs are 0.47% of 2N per text token on 0.8B (0.36% on 2B).

## 4. The channel gate: exact chat when no skill is relevant

**Gate.** m_t = 1[f(RMSNorm(h_t⁽⁶⁾)) > 0], where f is a small MLP (d → 256 → 1) on the
residual entering layer 6, the first injection layer. In training it is straight-through (hard
forward, sigmoid gradient). At eval it is hard. The first draft used a linear probe. On the tiny
model a linear probe, even fitted alone, could not separate task tokens from chat tokens; an MLP
probe separated them perfectly (§9). The MLP adds 0.26M parameters on 0.8B. Whether a linear
probe would suffice at d = 1024 is a dev ablation, not an assumption.

**Exactness property.** Let a skill be loaded. If m_t = 0 for every token of a prompt, every
cross-attention hook returns without touching h, and every gated LoRA returns its base output.
The forward pass is then the base model's op for op, and the logits are **bit-identical** to
base Qwen (same kernels, same batch composition). The prototype checks this on every prompt
(§9). Closed branches are never computed as "add 0 × Δ" at eval: the hook returns early
when the gate is closed on every token, and otherwise uses `torch.where(m > 0, h + Δ, h)`. So
a closed token stays base even if Δ were inf or NaN. The prototype checks this by poisoning
every branch with NaN (§9). Because the gate reads h before anything is injected, **the gate's decisions are a
function of base Qwen alone**. They can be audited without the skill and logged as "the
skill was consulted here".

| | exact when no skill loaded | exact with a skill loaded, unrelated prompt |
|---|---|---|
| E5 S1 (P only) | yes (bitwise) | no (KL 0.348) |
| E5 S2 (P + LoRA) | no (KL 0.824) | no (1.325) |
| Arm C | yes | no |
| **Arm X / X+L** | yes | **yes, whenever the gate stays closed** |

**Limits, stated up front.** (i) Once the gate opens on a token, later tokens can differ from
base even where their own gate is closed, because they attend to changed states. Exactness is
per prompt, not per token. (ii) Bit-identity is with respect to the same kernels and batch;
batched decoding is not bit-identical to batch 1 even for base Qwen (brief §6), so the check runs
at batch 1. (iii) A gate that never opens is trivially exact. The bars therefore also require
recall on task tokens (§7, SQ5c).

**Gate training.** Labels are 1 on every token of skill-world task sequences and 0 on E5's generic
mix (`code/e5/generic_text.py`, with E5's exclusion of the H5 prompts; review E5-18 on how much
Alpaca survives that filter applies here too), **with a random training skill loaded**. The loss is
BCE(gate) + task CE + E5's KD term (λ = 3, reused, not re-selected). The KD term only matters
where the gate opens on generic text. Threshold logit 0, fixed now. The gate bias starts
**open** (+2): a closed start combined with α = 0 is a dead start where no parameter gets a
gradient. The prototype hit this (§9).

## 5. Training set: reward composition, not copying

Same worlds, splits, glyph randomisation and practiced skills as E5 (fold A: teleport held out;
6,000 train / 200 dev / 1,000 + 1,000 test, `results/e5/splits/manifest.json`). **No new
worlds are generated**, so E5's leakage controls (§6 of E5's DESIGN) carry over unchanged. The
**focus no longer points at the asked state**: the readout is the whole table, and the host
never chooses an entry. One multi-turn sequence per world-skill, so the T-full control pays
for its table once.

| Task | What the model must do | Target (true rules) | Why it can't be copied |
|---|---|---|---|
| L off-focus lookup (15%) | "The agent is at A. If it were at B and moved right, what happens?" (4 options, naive-rule distractor) | true outcome at B | B ≠ the agent's state, so the model must address row B |
| T4 forbid (25%) | reach G, never enter cell c (1 or 2 cells) | BFS with c removed | ≥ 50% binding by construction: c lies on the learner's greedy route |
| T5 waypoint (15%) | reach G passing through cell w | BFS S→w→G | the greedy route usually misses w |
| T7 counterfactual (15%) | "If (x,y) were a wall, best first move from A?" | BFS on the modified world | needs rows beyond A's |
| T8 reach-count (10%) | "Fewest moves from A to B?" (choice of 4 numbers) | BFS distance | multi-hop over the learned model |
| T1 act (20%) | best move from the current state | as E5 | keeps E5's skill; reported for regressions |

- **Closed loop** for T4/T5, as in E5: one move at a time, with environment feedback as text.
- **Learned-model support.** For each item we also compute whether BFS on the *learned* model
  (nxt / rc / seen) reproduces the true-rule answer. Items whose answer the skill does not
  contain are reported separately ("unsupported"). The supported subset is where a perfect
  user of the skill can succeed, and B1c (§6) is its ceiling.
- **Held-out composite (test only):** "avoid c **and** pass w" in one episode. Train has each
  constraint alone, never both. This is the compositional-generalisation test.
- **Held-out mechanic:** A-test-mech (teleport), as E5.
- **Loss:** answer tokens + E5's KD (λ = 3, the same generic mix) + gate BCE (X arms).
- **Size (estimate):** E5's A-train has 13.4M tokens/epoch (`s2_kd/summary.json`). The new
  tasks add about 60%: **≈ 21M tokens/epoch** without the table text, ≈ 60M for T-full
  (12,000 × median 2.9k table tokens, mean 3.2k).

## 6. Arms and controls at equal information

"Equal information" means **every channel carries the same rows of the same skill**: all
reachable states, all 32 values, exact.

| Arm | Channel | Info | Trained |
|---|---|---|---|
| **X** | gated cross-attention over skill tokens | full table | encoder + xattn + gate (Qwen frozen) |
| **X+L** | X + gated LoRA r16 | full table | + LoRA |
| **C** | soft tokens in context | full table | encoder + MLP (Qwen frozen) |
| **X-nomix** | X without the row mixer (ST-1 ablation) | full table | as X |
| **I-enc** | X's encoder (mixer included) → 32 dims per row → flattened → E5's P at every token (`EncodedFlat`). Differs from X only in nudge vs query (ST-1) | full table | encoder + P, Qwen frozen |
| **I-full-P / I-full-PL** | E5's P on the raw flattened 128 × 32 table, added at every token (S1- / S2-style) | full table | P (+ LoRA), E5 recipe |
| **T-full** | the whole table as **lossless** text (Q12 integers; median 2,949 tokens, max 6,260) | full table | own LoRA, equal tuning; also zero-shot |
| I-focus-PL | E5's S2 recipe on stage-1 data (current-state readout) | current state | reference |
| B2 | raw practice log (median 592 tokens) | the experience | reference, E5 recipe |
| B1 / **B1c** | greedy policy / BFS on the learned model **given the parsed constraint** | full table | none |
| B3t | a small Transformer over rows + task features (constraint cells, A, B), no LM | full table | the "is Qwen needed?" control |

**Equal tuning:** every trained arm gets the same 5-point lr grid (×0.25–×4, E5's rule), the
same steps and data order, and is picked on A-dev only.

**Conditions** for X, X+L and C (identical prompt bytes, hashed):
- *none*: no skill.
- *null*: a header-valid table whose values are all 0 except the present flag. It is the
  reference for every frozen-arm bar (SQ1, SQ4): frozen-X *none* is base Qwen, which never
  learned the task format, so "correct − none" would be nearly automatic (review ST-2; the same
  issue as E5-20). *−none* is still reported.
- *correct*.
- *wrong*: another test world's table at this world's addresses, with the header check bypassed.
- *shuffled_rows*: the values permuted among this world's addresses.
- *scrambled_addr*: the rows kept but the address codes permuted.

The last two are the addressing detectors: if either ≈ correct, the model isn't using the
address.

## 7. Pass bars (pre-registered; frozen before any stage-1 training)

**Test data:** A-test-world (held-out worlds) and A-test-mech (held-out mechanic), taken in
index order from the frozen files. Each split starts at 300 worlds; the power gate below may
raise that to as many as 1,000. Each test and dev world-skill gets **up to 4 binding T4 episodes**
(four different forbidden cells on the greedy route) and 2 composite episodes. These are
generated deterministically when the stage-1 task manifest is frozen (§11 step 1).
**Statistics:** per decision or episode, 95% cluster bootstrap over worlds (10,000
resamples), paired conditions and paired arms, as in E5. Hyper-parameters are tuned only on
A-dev, and every test evaluation is logged (`results/stage1/test_eval_log.jsonl`). These bars
are fixed now. They do **not** depend on E5's condition-5 result, which only changes how a pass
is read (end of section).

Headline (all must hold):

- **SQ1 · composition.** X *correct* − *null* ≥ **+25 pts** on T4-binding (held-out worlds), and
  ≥ **+15** on the composite; CI > 0 for both. B1c on the supported subset (the ceiling) and
  *correct* − *none* are reported beside it.
- **SQ2 · querying beats the nudge at equal information, with the encoder held fixed.** On
  T4-binding:
  - X − I-enc (the same encoder, nudged) ≥ **+10 pts**, lower CI > 0;
  - X-nomix − best(I-full-P, I-full-PL) (no mixer on either side) ≥ **+10 pts**, lower CI > 0;
  - X ≥ I-focus-PL (E5's channel retrained on the same data), lower CI > 0.
- **SQ3 · against text at equal information (non-inferiority).** Lower CI of X − T-full >
  **−5 pts** on T4-binding and on the composite. Superiority is claimed only if the lower CI > 0.
  If the power gate cannot reach P(pass | true tie) ≥ 0.8 within 1,000 worlds, SQ3 is reported
  as **inconclusive**, never as a fail. This is fixed in advance so that "text wins" can't be
  read into noise.
- **SQ4 · addressing.** On L (off-focus lookups): *correct* − *shuffled_rows* ≥ **+20 pts**.
  *wrong* − *null*, *shuffled_rows* − *null* and *scrambled_addr* − *null* each have an upper CI
  below the margin m on L, T4 and the composite (joint, as E5-14). m is provisionally +3 pts and
  is fixed by the power gate.
- **SQ5 · gate exactness and recall.**
  - (a) No skill: bitwise base on all 16 H5 prompts and the SELECT generic set. This holds by
    construction and is checked.
  - (b) Skill loaded, unrelated generic prompts (16 H5 prompts + ≥ 500 SELECT generic prompts):
    ≥ 95% of prompts bitwise identical to base, and over all prompts mean KL ≤ 0.02 nats with
    top-1 ≥ 0.97. That is E5's H5 bar, now applied **with a skill loaded**.
  - (b′) Skill loaded, **near-domain unrelated** prompts (review ST-5), ≥ 300: other ASCII grids
    and mazes with questions the skill doesn't cover, sudoku and chess-coordinate chat, ASCII art,
    "(x,y)" coordinate small talk. Bar: ≥ 80% of prompts bitwise identical, and mean KL ≤ 0.05.
    The gate's training negatives include near-domain prompts from **different template
    families** than the test set (split by family, recorded in the manifest).
  - (c) Gate open on ≥ 95% of task decision tokens on test.

Necessary, not headline:
- **SQ6** · held-out mechanic: X *correct* − *null* on T4-binding (A-test-mech) CI > 0.
- **SQ7** · no regression: X T1 ≥ S1-KD's T1 − 3 pts on the same worlds.
- **SQ8 · Qwen does more than parse** (review ST-3). On the composite, X − B3t lower CI > 0.
  B3t gets the constraint cells **pre-parsed**, so if X ≈ B3t, the composition could be the
  table model's, with Qwen only reading coordinates. **Pre-stated reading:** a stage-1 pass with
  SQ8 failing is reported as "Qwen acts as a parser over a skill another model can plan with",
  not as Qwen composing.

**Power plan** (review ST-4; it extends E5's joint dev gate, `code/e5/power_gate.py`). After
training, and **on A-dev only**:
1. Evaluate the paired contrasts of every bar on all 200 dev worlds: X *correct* vs *null*, X vs
   I-enc, X-nomix vs I-full, X vs T-full, X vs B3t, and the SQ4 controls. That covers T4-binding,
   L and the composite. The composite is **evaluated** on dev to estimate its variance but is
   never trained on, and no choice uses its dev score.
2. Per contrast, estimate the discordance rate, the within-world ICC of the paired difference,
   and the episodes per world.
3. By cluster-bootstrap simulation over dev worlds (≥ 2,000 resamples), find the smallest test n
   (300 → 1,000 per split, in steps of 100) for which, jointly:
   - P(SQ1 and SQ2 pass | true effect = the bar + 5 pts) ≥ 0.8;
   - P(SQ3 pass | true X − T-full = 0) ≥ 0.8;
   - P(SQ4 controls pass | true effect 0) ≥ 0.8 at m ≤ +5 pts.
4. Commit n, m and the dev estimates (`results/stage1/power_gate.json`) before the first test
   evaluation. If n = 1,000 is not enough for SQ3, it is marked inconclusive in advance.

Illustration only, not a dev estimate: at 30% discordance and ICC 0.3 with 4 binding episodes
per world, the SE of a paired difference is about 2.2 pts at 300 worlds, 1.5 at 600 and 1.2 at
1,000. So P(SQ3 pass | tie) ≈ 0.63, 0.90 and 0.99. **The composite** gets 2 episodes per world
and is likely underpowered at small n. SQ1's composite clause uses the same n as T4. If the
gate shows that n gives less than 0.8 power for it, the clause is reported as a probe and does
not count toward the pass.

Reported beside the bars, without a bar: X+L and C on every bar, and X vs B1c on the supported
subset. Also context tokens, FLOPs and latency per channel, the gate's ROC on dev, and attention
maps over rows for 20 random episodes. **Like-for-like drift (ST-6):** text-fidelity comparisons
put frozen X beside frozen I-enc, and adapted X+L beside T-full, I-full-PL and S2. T-full's
LoRA drift is not cited as an advantage of frozen X.

**How to read the outcomes:**

| SQ1 | SQ2 | SQ3 | SQ8 | Reading |
|---|---|---|---|---|
| ✓ | ✓ | ✓ | ✓ | Queryable tokens are the channel: Qwen composes with the skill without text, at text quality, with ~75× fewer context tokens than T-full (39 vs 2,949, median) |
| ✓ | ✓ | ✓/inconcl. | ✗ | The channel works, but the planning could be the table model's. "Qwen as parser" |
| ✓ | ✓ | ✗ | – | Querying beats the nudge, but text still wins at equal information. The channel buys context length, not capability |
| ✓ | ✗ | – | – | Composition comes from the information (or the encoder), not from querying |
| ✗ (X), ✓ (X+L) | | | | Frozen Qwen can't compose through attention either. Adaptation is needed, and the gate is what keeps it exact |
| ✗ | ✗ | – | – | Negative at 0.8B. Report it; 2B needs its own approval |

E5's condition 5 tells us beforehand which row is likely. If text with the *current-state*
values already matches S2 on T4-binding, then SQ3 is the comparison that decides stage 1. This
is why GPU work waits for it.

## 8. Compute and cost (estimates)

**Measured rates to scale from** (E5, Lium RTX 4090, `summary.json` files on the E5 branch):
S1-KD trained 30.3M tokens in 3,198 s (9,485 tok/s), S2-KD 30.3M in 3,479 s (8,717 tok/s),
B2-KD 61.3M in 6,817 s (8,999 tok/s). The ledger (`results/spend.csv`) shows about **$0.35 per
GPU-h**. Whole-job GPU-h ran 1.2–2.8× the training time (install, eval, H5).

| Run | Tokens (2 epochs, incl. ~13% KD generic) | GPU-h (training) |
|---|---|---|
| Gate 0 readout check, data build | CPU | 0 |
| Kernel + timing check (X hooks, 100 steps) | – | 0.2 |
| X, X-nomix, X+L, C, I-enc, I-full-P, I-full-PL, I-focus-PL (8 arms) | ≈ 48M each | 1.4–1.6 each → 11.2–12.8 |
| T-full (long sequences; split into 2 jobs < 4 h) | ≈ 135M | 4.2–6.3 (at 6–9k tok/s) |
| B3t (no LM, small Transformer) | – | < 0.2 |
| lr sweeps (5 points on 10% data, every arm) | | +40–50% → 6.2–9.6 |
| Dev eval + power gate + test eval (up to 1,000 worlds per split × ~6 conditions × 9 arms; 4 binding episodes per world) + gate/KL checks | | 4–7 |
| **Full plan**, with 1.3× job overhead | | **≈ 34–47 GPU-h ≈ $12–17** |
| **Decisive subset**: X, I-enc, T-full, B3t; 3-point sweeps; full eval at the gated n | | **≈ 15–22 GPU-h ≈ $5–8** |

Ledger: $16.31 logged of the $50 cap (`results/SPEND_TOTAL.md`, 10:54Z), plus E5's running
condition-5 job and its test evaluation. **Proposal:** run the decisive subset first under an
$8 cap. It covers SQ1, the first SQ2 clause, SQ3 and SQ8. Add the other arms (≈ $5–9 more:
X-nomix and I-full for the second SQ2 clause, X+L, C, I-focus-PL) only if SQ1 passes on dev.
A full stage-1 pass needs both SQ2 clauses. No single job exceeds
4 GPU-h. 2B is not proposed.

## 9. What the CPU prototype shows (runs logged in `results/stage1/`)

macOS arm64, CPU, `vendor/QwenPU/.venv/bin/python -I` (torch 2.14.1, transformers 5.19.0). The
model is E5's **tiny random Qwen3.5** (4 layers: 3 DeltaNet + 1 full attention, d = 64,
`code/e5/plumbing_test.py: tiny_model`). It is not Qwen's weights. Injection layers {1, 2, 3},
with the gate read at layer 1. The toy world is 4 × 4 × key = 32 rows.

Runs: `proto_seed0.json` (MLP gate, the design), `proto_seed0_lineargate.json` (the first
draft's linear gate, kept as found), `gate_probe_seed0.json`. Seed 0, 800 AdamW steps per arm
(lr 3e-3, 32 task + 16 chat sequences per step). The toy has 32 rows; each question asks about
a state other than the agent's and forbids one move.

**Shapes** (batch 2, 23 text tokens): table (2, 32, 32), coords (2, 32, 3), skill tokens
(2, 32, 64), cross-attention probabilities (B, H, T, S) = (2, 4, 23, 32), arm-C soft tokens
(2, 34, 64) (32 rows + begin/end), arm-C `inputs_embeds` (2, 57, 64), I-full flat readout
(2, 23, 1024).

**Exactness**

| Check | Result |
|---|---|
| E1 · X and X+L at init, skill loaded, gate forced open → logits == base | **bitwise equal** (tanh(0) = 0) |
| E2 · no skill → == base, for X, X+L and C | **bitwise equal**, all three |
| E3 · after training (MLP gate), 200 chat prompts **with a skill loaded**: gate closed on every token | **200 / 200**. All 200 bitwise equal to base. Gate open on 100% of task tokens. *This shows the mechanism, not real-prompt selectivity.* The toy's chat tokens come from a disjoint id range (400–511), so they are trivially separable from task tokens. Whether the gate stays closed on real, near-domain prompts is what SQ5b′ tests |
| E3 · same, the first draft's linear gate | 0 / 200 closed (36% of chat tokens open), so no chat prompt was exact. The closed ⇒ exact implication held vacuously |
| E4 · the same chat prompts with the gate **forced open** | not exact: 0 / 200 equal, KL 0.029. The gate is what makes it exact |
| E4 · arm C, skill in context, chat prompts | not exact: 0 / 200 equal, KL 0.0031 |
| E5 · X+L with every injected branch (xattn `o`, LoRA `B`) poisoned with NaN: gate forced closed, and the learned gate's closed prompts (50 / 50) | **bitwise equal to base**. Closed branches are skipped or selected away, never multiplied by 0 |

Gate probe (`gate_probe.py`, the layer-1 input of the frozen tiny model, fitted alone):
- linear: 28% of held-out chat tokens open, 0% of chat prompts fully closed;
- MLP (64 → 256 → 1): 0% open, 100% closed, task tokens 100% open.

So the linear gate's failure was the probe's capacity at d = 64, not its training. That is why
the design now uses the MLP gate.

**Gradient flow** (X+L, task CE + gate BCE):
- At step 0 only tanh(α) (3 layers), the gate's output layer and LoRA B get a non-zero
  gradient. That is by design: every other path is multiplied by tanh(0) = 0 or by B = 0, as in
  Flamingo.
- After 5 AdamW steps **every** trainable group has a non-zero gradient: encoder value MLP,
  x / y / key tables, the grounded map, the mixer, each layer's q / kv / o / α, the gate, and
  LoRA A and B. Those gradients pass back through the frozen layers.
- **No base Qwen parameter** has a gradient. The encoder holds no Qwen parameters: the frozen
  coordinate embeddings are deliberately kept out of `parameters()`, a bug caught in the first
  smoke run.
- Arm C: every adapter group has a gradient at step 0, and no base parameter does.
- A dead start was found and fixed: a closed gate at init together with α = 0 gives every
  parameter a zero gradient. The gate now starts open.

**Toy task: no arm learned it.** Accuracy on 1,000 fresh items. Chance is 0.25, or 1/3 if a model
only avoids the forbidden move.

| Arm | none | null | correct | wrong | shuffled_rows | scrambled_addr |
|---|---|---|---|---|---|---|
| X | .264 | .251 | .251 | .251 | .251 | .251 |
| X-nomix | .264 | .251 | .251 | .251 | .251 | .251 |
| X+L | .264 | .316 | .314 | .313 | .313 | .318 |
| C | .264 | .255 | .255 | .255 | .255 | .255 |
| I-full | .264 | .248 | .263 | .251 | .238 | .263 |
| I-enc | .264 | .251 | .251 | .251 | .251 | .251 |
| focus (E5's channel) | .264 | .240 | .259 | .261 | .233 | .259 |

*correct* ≈ *null* for every arm, so no arm uses the skill. X+L at ~.31 has learned roughly to
avoid the forbidden move, from the text alone. With the linear gate, X reached .345 under
every condition, the same way. The model is a **frozen random** 4-layer, d = 64 network; only
X+L adapts its layers, and only from layer 1 up. The question names its state with 3 tokens,
4–6 positions before the answer, and nothing trained can carry that address to the answer
position. E5's toy reached .908 because its readout was already the asked state's, so no
addressing was needed. **This is a null result about the toy, not evidence about real Qwen in
either direction.** It does mean the prototype has not shown that addressing *can* be learned
through this plumbing. The first real check of that is task L on dev (risk 2), and it is the first
thing to look at on GPU.

**Real sizes** (`text_budget.py`, 50 A-dev worlds, high budget, Qwen3.5-0.8B tokenizer from the
local cache, no model): see the table in §6. Rows 17–76 (median 39); lossless full-table text
1,171–6,260 tokens (median 2,949; E5's 2-decimal format 2,934); condition-5 line 61–83; B2 log
496–735 (median 592); map header 66–89. `results/stage1/text_budget.json`.

Commands:

```bash
PY="vendor/QwenPU/.venv/bin/python -I"
$PY code/stage1/proto_test.py --steps 800 --seed 0 --json results/stage1/proto_seed0.json
$PY code/stage1/text_budget.py --n 50 --json results/stage1/text_budget.json
$PY code/stage1/gate_probe.py --json results/stage1/gate_probe_seed0.json
# the linear-gate run was the same proto_test command, before RelevanceGate gained its MLP
```

## 10. Risks and open questions

1. **A frozen 0.8B may not compose through attention either**, just as S1 couldn't through the
   nudge. X+L is the pre-planned fallback, and its gate keeps exactness.
2. **Address grounding.** Qwen must match "(3,2)" in the text to row (3, 2). Grounded addresses
   are meant to make that easy. If L fails, nothing downstream can pass, so L on dev is the
   first thing to look at.
3. **Gate leakage.** A gate that opens on grid-like chat makes that chat inexact. SQ5b measures
   it, and the logged gate makes it visible.
4. **T-full at 0.8B.** 3k-token tables may be hard for a small model to read. That is a real
   property of the text channel, not a strawman. It is still trained with equal effort and
   reported zero-shot too.
5. **The learned model is incomplete.** Some true-rule answers aren't in the skill. Reported via
   the supported subset and B1c.
6. **Safety.** Cross-attention over S × 32 inputs is a bigger steering port than E5's 32-dim P.
   E5 §10 still applies: signed headers, replay audit, per-row range checks (|Q| ≤ 4096, dx/dy
   within the grid, flags ∈ {0, 4096}, else no skill), plus E5's proposed red-team bound,
   re-run for X. Two things improve: the gate and the attention over rows are a per-token
   record of *when* the skill was consulted and *which cells* were read, and a monitor can log
   both next to the transcript.

## 11. Order of work after approval

1. (CPU, $0) Gate 0: `readout()` vs firmware on every reachable state. Build the stage-1 task
   data from E5's frozen splits, with leakage asserts reused from E5. That includes the up-to-4
   binding T4 and 2 composite episodes for each of the 1,000 worlds per test split, and the near-domain
   gate prompts split by template family. Commit these bars and a task manifest with hashes.
2. Wait for E5's condition-5 result and record it next to §7.
3. With approval: the timing check, then **X first** (lr sweep → full run → A-dev eval).
4. **Stop rule, fixed now.** Task L, the off-focus lookup, is the precondition for everything
   else (risk 2). After X's dev eval, task L **fails** if either of these holds on A-dev:
   - X *correct* − *shuffled_rows* has a lower 95% cluster-bootstrap CI ≤ 0;
   - X *correct* − *null* is below +10 pts.

   If L fails, **no other arm is run**: not I-enc, T-full, B3t, or the remaining arms. Stage 1
   stops there and is reported as "frozen 0.8B does not address skill rows through
   cross-attention". X+L, the pre-planned fallback, would need its own approval. No test split
   is touched.
5. If L passes: the rest of the decisive subset (I-enc, T-full, B3t: sweeps → full → dev eval),
   then the power gate → commit → test eval.
6. Report. Then decide on the remaining arms.

## 12. Files

- `code/stage1/skilltok.py`: encoder, arm X (cross-attention, gate, hooks), X+L (gated LoRA),
  arm C (soft tokens), the I-full flattening, condition tables.
- `code/stage1/proto_test.py`: the CPU prototype (shapes, exactness, gradient flow, toy task,
  real-config parameter counts).
- `code/stage1/text_budget.py`: rows and token costs on real dev worlds.
- `results/stage1/`: raw JSON and logs from §9.

## 13. Review response (@dp-review, `docs/REVIEW.md` "Stage 1 design", ~13:40Z 11-02)

| Finding | Change |
|---|---|
| ST-1 SQ2 confounded by the mixer | Added **I-enc** (the same encoder, nudged; `EncodedFlat`) and **X-nomix** (no mixer). SQ2 now requires X − I-enc **and** X-nomix − I-full, each ≥ +10. Both arms are in the prototype |
| ST-2 SQ1 vs *none* | SQ1 and SQ6 are judged on *correct − null*. *null* is implemented (`condition_table`); −none is reported |
| ST-3 no bar against B3t | Added necessary bar **SQ8** (X − B3t > 0 on the composite) with the "parser only" reading stated in advance. B1c is reported beside SQ1 |
| ST-4 SQ3 unpowered | The power plan now covers SQ1–SQ4 jointly, can raise test n to 1,000 per split, and uses 4 binding T4 episodes per world. SQ3 is "inconclusive" if underpowered, never "fail" |
| ST-5 easy gate negatives | Added SQ5b′: a near-domain unrelated set split by template family from the gate's training negatives |
| ST-6 drift parity | Fidelity comparisons are like-for-like: frozen against frozen, adapted against adapted |
| ST-7 composite unpowered | The composite is evaluated on dev (never trained on) for the power gate. If underpowered, it is reported as a probe |
| Minor: B2-KD H5 | Filled in: 0.305 nats, top-1 .805 |
| Minor: closed-gate LoRA adds 0·Δ | At eval, closed branches are now skipped or selected with `torch.where`, never multiplied by 0. The prototype poisons every branch with NaN and checks base is still exact |
