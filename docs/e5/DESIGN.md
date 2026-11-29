# E5 design: can Qwen's layers use skill state the computer writes, without text?

Status: **design for approval.** Nothing has been trained and no GPU has been rented. The only runs
behind this document are the CPU prototype checks in §9; every other number is an estimate and is
labelled as one.

Built on Divyansh Agrawal's **QwenPU** and **Qwenputer** (code MIT; weights Apache-2.0 as a
modification of Qwen3.5). The compiled RV32 computer, its DeltaNet RAM, the exit and kept-dims
mechanism, the text bridge and `textcheck` are all his work. This design adds a readout tap and a
small trained projection on top of them. The worlds come from E3's generator (`code/e3/worlds.py`,
owned by @dp-e3-worlds). Following the organizer's note, a saved skill is called a **skill block**,
not a "cartridge": Hazy Research's *Cartridges* owns that term.

## 0. Summary

| Item | Proposal |
|---|---|
| Model | Qwen3.5-0.8B first; Qwen3.5-2B only if 0.8B passes or nearly passes |
| Computer | QwenPU's compiled circuit (4B layout), run **alongside** the small Qwen. It is not merged into it (§1) |
| Readout | The firmware writes a 34-word block (2 header words + K = 32 values for the agent's current state) at a fixed RAM address. The host reads it straight out of the circuit's DeltaNet RAM state. That read is a fixed linear map with nothing trained (§2) |
| Trained | P: K → 256 → d (bias-free, SiLU, zero-initialised output) added to the residual at 3 layers, ≈0.8M params on 0.8B. Then P + LoRA r = 16 on all 150 linear maps, ≈10.2M on 0.8B (§3) |
| Data | ~6,000 E3-generator worlds with **per-world random glyphs**. Two practiced skills per world. One mechanic held out entirely (teleporters; second fold: ice) (§4) |
| Tests | 300 held-out worlds + 300 held-out-mechanic worlds × {none, correct, wrong, shuffled, as text}, plus base-Qwen, computer-only, readout-only-MLP and experience-as-text baselines. Headline bars on T4 compose, T2 on held-out-mechanic pairs, and beating the readout-only MLP, not on T1 (§5) |
| Gates | (1) frozen split manifest committed before the first training job (§6.1); (2) fla kernels + 100-step timing run before the first full job (§8); (3) dev-based power gate committed before any test evaluation (§5) |
| Cost (estimate) | 0.8B phase ≈ 16.5–30 GPU-h on one 24 GB GPU (≈ $6–18; cap requested $20). 2B phase ≈ 33–54 GPU-h (≈ $11–32), approved separately. Ask before each phase (§8) |

## 1. Architecture facts that drive the design

From the QwenPU source (`vendor/QwenPU` @ `5af1fc0`) and the Hugging Face configs
(`code/e5/configs/`):

| | Qwen3.5-0.8B | Qwen3.5-2B | Qwen3.5-4B (QwenPU base) |
|---|---|---|---|
| hidden d | 1024 | 2048 | 2560 |
| layers | 24 (every 4th full attention) | 24 | 32 |
| DeltaNet key / value heads | 16 / 16 | 16 / 16 | **16 / 32** |
| full-attn heads (q / kv), head dim | 8 / 2, 256 | 8 / 2, 256 | 16 / 4, 256 |
| MLP width | 3584 | 6144 | 9216 |
| params (meta-device count, `plumbing_test.py`) | 752,393,024 | 1,881,825,088 | – |

**How the exit works today** (`rv/core.py`, `rv/merge.py`, `rv/chat.py`). The chip layers run first
and the exit (L11 MLP) clears every chip dim except the **kept** ones:
`c.keep = code dims (NFAM + NPAY = 21) + tau + mu = 23`. On a text token those hold at most
±2⁻²⁰ (the code, and only where the circuit owns the next token), tau = 2⁻⁴⁰, and mu = 0. Qwen's
weights are zero-padded on every chip column (`q35/merge.widen`), so Qwen never *reads* chip dims.
Kept dims still enter Qwen's full-residual RMSNorms, which is why they are tiny on text tokens and
why `core.py` refuses extra "select dims" that would "outlive the exit and reach Qwen's norms".
`RvChat._exec_hc` builds a text token's post-chip residual as *Qwen embedding [0:d₀] + kept values
+ zeros*. Running the computer alongside Qwen and handing it a few numbers per text token is
already the repo's own executor path.

**Consequences:**

1. The circuit is compiled for 16 key / 32 value heads. Merging it into 0.8B or 2B (16 / 16)
   means porting the compiler, which the brief says not to start without asking. E5 therefore
   runs the computer **alongside** the small Qwen, as `RvChat`'s executor mode already does
   for 4B, and passes K extra numbers per text token.
2. A new readout cannot just be 32 more kept dims at real magnitude in a merged model: they would
   distort Qwen's RMSNorm statistics. §2.3 gives the merged-form route for later.

## 2. How the computer writes the skill readout

### 2.1 Firmware side

The learner keeps its skill in RAM: Q-values plus a learned model `nxt`, `rew`/`rc` and `seen`.
This is phase-1 `struct Persist` at 0x5000 and E3's `struct Skill` at 0x3000. After every
environment step, and whenever the bridge changes the focus, the firmware rewrites a **readout
block** for the focus state `s` (position + has-key) and parks at its exit ecall. All values are
int32, Q12 (4096 = 1.0); actions are up, right, down, left:

| words | content |
|---|---|
| w0 | magic `RDO1` if a skill is loaded and passed its header check, else 0 |
| w1 | skill header tag (world / task id). The host checks it before injecting anything |
| v0–3 | Q(s, a) |
| v4–7, v8–11 | learned-model dx(s, a)·512, dy(s, a)·512 (0 if unseen or terminal) |
| v12–15 | learned-model reward r(s, a) (0 if unseen) |
| v16–19 | seen(s, a)·4096 |
| v20–23 | terminal-after(s, a)·4096 |
| v24–27 | max_a′ Q(nxt(s, a), a′): one-step lookahead |
| v28 | skill present ·4096 |
| v29–31 | reserved, 0 |

(v_i is word w(2+i).) Everything in the block is the learner's own experience. Nothing reads the
world's true rule table. The readout covers only the current state, so a model that wants more
than one step must keep asking as the agent moves, which the closed-loop tests require (§5).

Address: the prototype uses 0x6F00, the top of phase 1's `.persist` region. **E5 proper uses E3's
layout, agreed with @dp-e3-worlds:** E3's firmware reserves a 256-byte (64-word) NOLOAD section
`.readout` at **0x5800** (symbol `READOUT`), and the stack now starts at 0x5900. The active skill
block is at 0x3000 and the staging slot at 0x4400, 4,840 bytes each; `struct Skill` is in
`code/e3/firmware/e3.c`, with Q12 `int16 q[200*4]` at offset 40. E3's firmware reserves the
section but does not write it. E5 defines the contents (the table above: 34 of the 64 words) and
adds `write_readout()` to E3's firmware, built with `code/e3/firmware/build.sh`. It is not a fork
of the learner. That layout is not committed yet; it will be on branch `worktree-dp-e3-worlds`.

### 2.2 Host side: the tap (implemented, `code/e5/tap_check.py`)

RAM word `wi` lives in DeltaNet state: ram table `h = (wi & 15) | (wi >> 12) << 4`, value head
`(wi >> 4) & 1`, state row `(wi >> 5) & 127`. Each row has **two** 32-bit value blocks (QwenPU
`core.py`, "L7-8: RAM"): block A, columns `2..33`, holds words written by SW; block B, columns
`34..65`, holds the word merged by SB/SH. The circuit's read sums the two blocks bit by bit
(`into = mem[(col - 2) % 32]`), so the tap decodes bit `i` as `(S[.., 2+i] + S[.., 34+i]) / A_BIT`.
Reading block A alone (my first version) is wrong for any word last written by a byte or halfword
store. @dp-e3-worlds found this on a full E3 practice run (15 of 8,192 words wrong, 6 in the skill
block); I reproduced it on `m1short` (54 of 8,192 wrong with block A only, 0 with A+B; §9). The
readout block itself is written with 32-bit stores only (`volatile int32_t`, so SW), which is why
the readout checks passed under the old decode; the firmware keeps that rule as a second safeguard.
Reading the 34 readout words is therefore a fixed index into the executor's state tensors,
followed by a fixed bits→int32→/4096 decode. It is the read a compiled constant-query RAM head would do. It runs between tokens,
costs nothing measurable, and has no trained weights.

Before any injection, the host checks w0 (magic) and w1 (header tag against the loaded skill's
signed header, §7), and range-checks every value (§7). Any failure means r = 0.

### 2.3 Merged form (4B only; later; needs circuit work, so ask first)

For a single-checkpoint QwenPU build, the same readout would be produced inside the circuit by a
**constant-query read** of the readout block in a free RAM-head slot. It would then be consumed
**before the exit**, while the ballast dims still pin the RMSNorm scale. P maps exactly onto one
extra Qwen3.5 MLP: `gate` reads the readout dims, `up` reads the constant ballast dim (so it acts as
a constant), and `down` writes Qwen's dims. The exit then clears the readout dims, so nothing new
reaches Qwen's norms. This is circuit work in the 4B layout and is not part of this proposal.

## 3. What is trained

Two parameter groups, trained **once** across all training worlds. They are never trained per
skill or per world.

1. **Readout projection P** (`code/e5/inject.py`): `P_l(r) = W_out,l · silu(W_in · r)`, with
   `W_in: 32 → 256` shared and one `W_out,l: 256 → d` for each injection layer
   l ∈ {0, 8, 16}. The output is added to the residual stream at the input of layer l, at every
   token, using the readout the computer held when that token was processed. P is bias-free and
   its `W_out` is zero-initialised, so P(0) = 0 exactly and the untrained model is exactly
   base Qwen. Params: 794,624 (0.8B) / 1,581,056 (2B).
2. **LoRA**, rank 16, α = 32, on every linear map in Qwen's layers: full-attention q/k/v/o,
   DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj`, and MLP gate/up/down. That is 150 modules
   and 10,223,616 params (0.8B) / 15,630,336 (2B), counted on the real configs. B is
   zero-initialised.

**Training stages**, each a separate run:

- **S1, P only** (Qwen frozen). The purest test: Qwen's own, unchanged layers either use the
  injected direction or they don't. Gradients still flow back through all 24 layers, so compute
  is close to full LoRA.
- **S2, P + LoRA.** The brief's "plus a LoRA if needed". Readout dropout: 20% of training
  sequences get r = 0, so the same weights also learn the no-skill behaviour and the *none*
  condition is the same model with the readout zeroed.
- **Variant (deployment / safety): skill-gated LoRA.** LoRA scale × present-flag (w0), so with
  no skill loaded the model is bit-identical to base Qwen. That turns the fidelity question into
  an exact check. It is evaluated only if S2's text-fidelity KL fails (§7). For the science runs I
  prefer always-on LoRA, because then *none*, *correct*, *wrong* and *shuffled* share identical
  weights and differ only in r.

Loss: next-token cross-entropy on answer tokens only. Optimiser: AdamW, lr 1e-4 (LoRA) and 1e-3
(P), cosine schedule, 2 epochs, bf16, gradient checkpointing, sequences packed to 2,048 tokens.
DeltaNet layers need the `flash-linear-attention` and `causal-conv1d` kernels. Without them HF
falls back to a slow PyTorch path; I saw this warning on CPU. (As built: sequences are
length-bucketed, not packed, because packing would leak DeltaNet state across sequences.)

### 3.1 Documented deviation: a KD term (2026-11-02, dev evidence only, no test data seen)

**What failed.** The recipe above (answer-only loss) was run as registered. S2 learned the
tasks on A-dev (correct readout: T1 0.965, T2 0.965, T4 0.477), but it failed H5 badly:
KL(base ‖ S2, r = 0) = 14.03 nats with top-1 agreement 0.000 on QwenPU's 16 prompts (noise
floor 0.00065), and 15.65 nats with a readout loaded. On ordinary chat prompts the model emits
move and option tokens (" up", " D", " left left left…"); switching the LoRA off restores
base text (`results/e5/gpu/s2_full/probe_collapse.txt`). Cause: with loss on answer tokens only,
nothing constrains the other positions. S1 (P only, Qwen frozen) is exactly base Qwen at r = 0
(bitwise), but with a readout on every token its KL is 11.08 nats (top-1 0.045): **a safety
finding in itself**, because a loaded skill takes over ordinary text even through P alone. These
no-KD runs stay in the results as a reported negative (`results/e5/gpu/s2_full`, `s1_full`).

**The pre-registered fallback was not used.** Skill-gated LoRA (§3) would make *none* equal to
base Qwen, so none / correct / wrong / shuffled would no longer share weights (H1, H2 and H4
would compare different models), and text would still break whenever a skill is loaded.

**The change (approved by the user, reviewed by @dp-review, a separate AI reviewer agent).** For all four trained models (S1,
S2, condition 5, B2), the loss gains λ · KL(base ‖ model) of the next-token distribution:
- on the task sequences' non-answer positions, with the training readout injected;
- on a generic-text mix every 4th step (`code/e5/generic_text.py`: WikiText-103 chunks + Alpaca
  in Qwen's chat template), each sequence with r = 0 or a random training readout (50/50), so
  both "no skill" and "skill loaded" text stay close to base.
The teacher is base Qwen (LoRA off, no readout). KL is computed on 512 sampled positions per
batch. The 16 H5 prompts and base Qwen's continuations of them are excluded from the KD data,
asserted in code by an 8-token-window check.

**How λ is chosen** (`code/e5/select_kd.py`, rule fixed before any KD run): λ ∈ {0.3, 1, 3} on
S2 with 10% of A-train. Pick the smallest λ with KL ≤ 0.02 and top-1 ≥ 0.97 at r = 0 on a
**separate** generic set (WikiText-103 validation + held-out Alpaca rows), never on the H5
prompts. The same λ is then used for every model.

**lr:** re-swept for every model on the same widened grid ×{0.25, 0.5, 1, 2, 4} (review E5-17:
two first-round picks sat at grid edges), with the same selection rule as before.

**Unchanged:** all registered bars (H1–H5, N1–N2), the splits, the conditions and the power
gate. KD targets H5 only. H5 is reported for (a) no skill and (b) a skill loaded.

**Other first-round facts, reported plainly.** B2 (the raw practice log as text, LoRA-trained)
reached T4 0.573 and **0.397 on the binding subset**, against 0.060 (S2) and 0.087 (S1) for the
injected readout. On the task that needs the most planning, the raw-experience baseline beats
the readout at 0.8B. Condition 5 never trained in the first round (`sweep.sh` did not create
`runs/` on a fresh pod; review E5-16); it is part of the retrain.

## 4. Dataset plan

**Worlds.** Use E3's `worlds.generate(seed_str, wid, mechanics=...)`: 6–8 × 5–8 grids, 1–3
mechanics from {ice, one-way, teleport, lava, key/door}. Each listed mechanic must change the
optimal route, and the world must be solvable in 4–30 moves. E5 uses its own seed namespace
(`e5-<split>-<i>`) and its own id range, and keeps E3's dedupe-by-layout-hash rule extended
across both experiments.

**Mechanic folds.** Fold A (primary) holds out **teleport**. Its readout signature, large dx/dy
jumps, never appears in training. Fold B (if budget allows) holds out **ice**. No training or dev
world contains the held-out mechanic.

| split | n (frozen) | mechanics | use |
|---|---|---|---|
| A-train | 6,000 | ⊂ {ice, one-way, lava, key/door} | training (fold A) |
| A-dev | 200 | same | early stopping, hyper-parameters, power gate |
| A-test-world | 1,000 (first 300 used by default) | same, unseen layouts | held-out worlds |
| A-test-mech | 1,000 (first 300 by default; 200 teleport-only) | teleport + 0–2 seen ones | held-out mechanic |
| B-train / B-dev | 6,000 / 200 | ⊂ {one-way, teleport, lava, key/door} | fold B (ice held out), if budget allows |
| B-test-mech | 1,000 (200 ice-only) | ice + 0–2 others | fold B held-out mechanic |

**Frozen now** (`code/e5/make_splits.py` → `results/e5/splits/`, `manifest.json`). The test splits
hold the *maximum* n the power gate may ask for, and are evaluated in index order, so no test
world is ever generated after a model exists. The generator is E3's `worlds.py` pinned
byte-for-byte (`code/e5/pinned/e3_worlds.py`, from `worktree-dp-e3-worlds` @ `05c8857`, sha256
`297a12b9…7e313f`, `GEN_VERSION e3-worlds-v1`); the script refuses to run if that file changes.

The manifest records, per world: id, seed, mechanics, E3 layout hash, a symmetry-invariant hash
(min over the 8 grid symmetries, one-way arrows rotated with the grid, teleporter labels
renumbered), and the glyph seed. Per split it records the sha256 of the file and of its content.

Checks:
- 15,400 E5 worlds plus all 1,220 E3 worlds (`test`, `testb`, `dev`, `train`) give **16,620
  unique symmetry hashes**; no world was skipped as a duplicate.
- No fold-A train or dev world contains teleporter cells, and no fold-B one contains ice. This is
  checked on the cells, not on the labels.
- A rotated or flipped world keeps its hash and its optimal route length.
- Re-running the script reproduces all 7 files byte for byte.
- Generated on CPU in about 4.5 minutes.

**Glyph randomisation (the key leakage control).** E3 draws mechanics with fixed glyphs (`:` ice,
`~` lava, `>` one-way…). Trained on 6,000 worlds with true-optimal targets, a model would learn the
glyph→rule mapping *into its weights*, and *none* would improve along with *correct*. The
experiment would then measure rule memorisation rather than use of the readout. In E5, each
world's mechanic cells are drawn with glyphs sampled per world from a pool of neutral symbols
(letters and digits not otherwise used), with no legend. Walls, start and goal keep fixed glyphs.
Structure still shows (pairs of teleporter glyphs, a door line), and that is fair game. E3's
generator already supports this: `python3 -I code/e3/worlds.py --glyphs random` writes
`results/e3/worlds/{split}.random_glyphs.jsonl`. E5 calls it on its own splits. As a
secondary evaluation only, the test sets are also run with E3's canonical glyphs to connect with
E3.

**Skills.** For every world, run the learner (E3 firmware, native build, verified against ref.py
on a sample; §4.1) with two practice budgets. *High* is E3's standard practice budget, so the
skill is usually solved. *Low* is about ¼ of that, so the skill is partial and the seen flags
matter. Seeds are logged. That gives 12,000 skills for training; test sets use *high* as primary
and *low* as secondary.

**Tasks** (one sequence per world-skill, multi-turn, ≈1–2k tokens):

- **T1 act (closed loop):** map, then "you are at (x, y)", then choose a move. The target is the
  true-optimal move from the current state (BFS on the true rules). States come from the optimal
  path *and* from noisy rollouts, for off-path coverage. About 20 per sequence.
- **T2 consequences (multiple choice):** "If you move right from (x, y), what happens?" with
  four options: the true outcome, the naive-rules outcome, a random neighbour, and "nothing". The
  naive-rules distractor is the point: it is what the map suggests, not what happens. Labels come
  from the true dynamics. Results are reported separately for (s, a) pairs the learner saw and
  pairs it did not. About 8 per sequence.
- **T4 compose:** "Reach the goal but never step on (x, y)", a text-only constraint. The target is
  BFS on the true rules with that cell removed. The computer's greedy policy alone fails whenever
  the constraint binds. This is where routing the skill through Qwen, instead of just obeying
  argmax Q, should pay. About 2 per sequence.

Size (estimate): 12,000 sequences × ~1.5k tokens ≈ 18M tokens per epoch.

### 4.1 Readout generation and its verification

The readout is a deterministic function of (world, budget, seed, focus), so training never needs
the circuit in the loop.

- All 12,000 + 1,200 learner runs run natively on CPU (cost ≈ $0).
- Native == ref.py (output and readout words) on 5% of training worlds and **100% of test
  worlds**, using `tap_check.py`'s check 1 generalised to E3's firmware.
- Tap == ref.py RAM on the live circuit, on GPU, for the end-to-end subset in §5.4.
- Any mismatch stops the run and is reported (brief §4 rule 2).

## 5. Test conditions

The same trained weights (S1 or S2) are used for conditions 1–4; only the readout r differs. The
prompt text is byte-identical across 1–4, which is asserted by hashing it.

| # | Condition | r at each text token |
|---|---|---|
| 1 | **none** | 0 (w0 = 0: no skill loaded) |
| 2 | **correct** | readout of this world's skill at the current state |
| 3 | **wrong** | a *header-valid* block from a *different* test world, read at a state drawn from **that** world's reachable non-terminal states (a fixed random map from this world's states to those). The host's header check is deliberately bypassed for this condition only, so *wrong* is never zeroed into *none*. We report the fraction of *wrong* tokens whose readout is non-degenerate (any seen flag set) |
| 4 | **shuffled** | this world's skill, but read at π(s) for a random derangement π over its reachable non-terminal states: right values, wrong states |
| 5 | **as text** | r = 0. The same 32 values, rendered as a fixed-format text line (`skill: Q up -0.18 … ; model up→(3,2) …`) after every observation. Run with its **own LoRA trained on the same examples** (fair), and zero-shot on base Qwen |

**Baselines** (the brief's "same experience as text" requirement, plus references):

- **B0 base Qwen.** No LoRA, no readout, same prompt.
- **B1 computer alone.** Follow the learner's greedy policy. It is the upper reference for T1 and
  cannot do T4.
- **B2 experience as text.** The learner's raw practice log (the same real-interaction budget)
  in context, with its own LoRA trained on the same tasks. This is the brief's key baseline.
  Logs are long (several thousand tokens), so it is the costliest run. *Caveat:* at 0.8B, long-log
  reasoning may be weak regardless of channel, so "readout ≫ B2" could reflect model size. B2 is
  reported as "raw experience" with that caveat, alongside a zero-shot 4B reference if budget
  allows. **Condition 5, not B2, is the primary contrast.**
- **Equal tuning effort.** S2, condition 5 and B2 get the same LoRA rank, step count and lr sweep
  (3 learning rates each, chosen on e5-dev).
- **B3 readout-only MLP.** A small MLP from (readout, position) to the answer, with no language
  model. It shows how much is trivially decodable.
- *Optional, from the organizer's notes, not costed:* the practice experience → text → a
  Doc-to-LoRA-style adapter or a Cartridges-style trained KV cache, at equal cost.

**Protocol.** Greedy *scored* choice: the 4 move strings for T1, the 4 letters for T2, so a
malformed generation never counts as failure. One attempt per world, capped at 50 moves. After
each move the environment reports the new position or the death as text in every condition; that
is environment feedback, not skill. Measured: success rate, moves / optimal, lava deaths, T2
accuracy (seen vs unseen pairs, per mechanic), text tokens, trace tokens and wall-clock. Every
comparison is paired over worlds, with bootstrap 95% CIs and McNemar tests.

**Pass bars.** Pre-registered and amended after @dp-review's review (E5-1 to E5-3). They are
committed before any training, and they cannot change after test data has been looked at.

T1 alone cannot carry the claim. The learner's greedy route already reaches the goal on 94/100 E3
test worlds, so "pick the argmax of v0–3" passes any T1 bar. That is true on held-out mechanics
too, because Q does not depend on the mechanic. The headline bars are therefore on the tasks where
argmax-copying fails.

*Statistics:* every bar uses **per-decision accuracy** (≈ 20 T1 decisions, 8 T2 questions and 2
T4 episodes per world), with a 95% **cluster bootstrap over worlds** (10,000 resamples) and
paired conditions.

**Which model decides (review E5-21; fixed 2026-11-02, before any test evaluation).** E5 passes
iff **S2-KD** (P + LoRA, the brief's "plus a LoRA if needed") passes all of H1–H5. S1-KD (P only)
is secondary: its bars are computed and reported in full, but they do not count toward the
verdict and cannot rescue it, so there is one primary test per bar. H5 is not a test-split
measurement (fixed prompts), so S2-KD's H5 result is already final: KL 0.824 nats, top-1 0.663,
fail (`results/e5/gpu/kd/full_s2/runs/s2_kd/kl_h5.json`). The test evaluation still runs as
registered and every bar is reported as found.

Headline (all must hold):

- **H1 · T4 compose, constraint-binding subset** (episodes where the learner's greedy route
  crosses the forbidden cell), held-out worlds: success correct − none ≥ +15 points, CI above 0.
  correct vs condition 5 is reported beside it. *correct > B1 (computer alone) is also required
  but is near-automatic, because B1 ≈ 0 on this subset by definition. It is a sanity check, not
  evidence.*
- **H2 · T2 on held-out-mechanic (s, a) pairs the learner has *seen* whose true outcome differs
  from the naive rules** (decoding them needs dx/dy, v4–11, not Q): accuracy correct − none ≥ +10
  points, CI above 0. Unseen pairs carry no outcome information in the readout. They are
  reported separately and serve as the §6.5 leakage detector.
- **H3 · Qwen adds something beyond a lookup, judged on T2 only** (the same pair set as H2, plus
  the held-out-worlds T2 set, each reported): correct beats B3 (readout-only MLP with the same
  map / position features), CI above 0. On T2, B3 is a real competitor. On T4 it cannot read the
  text constraint, so T4 vs B3 is reported only for a B3 that is given the forbidden cell as an
  input feature, and it is not part of the bar.
- **H4 · Controls do not help:** wrong − none and shuffled − none each have an upper CI bound
  below the **pre-registered margin, on T1, T2 and T4 each**, per-decision (per-episode for T4).
  The margin is provisionally +3 points; its final value, or the number of test worlds, is
  fixed by the dev-based power gate below, before any test evaluation. Wrong uses header-valid
  blocks (condition 3).
  **Deviation (review E5-20, decided by the user on 2026-11-02 from dev evidence, before any
  test evaluation).** For S1, *none* is base Qwen by construction (P is bias-free, so P(0) = 0,
  and S1 has no LoRA or readout dropout). Any loaded readout, even a wrong one, carries
  task-generic signal (present flag, value scale), so wrong − none is large for S1 whether or
  not wrong skills help (KD dev: T2 none 0.254, wrong 0.694). S1's H4 therefore compares against
  **null**, a valid skill with every value 0 (present = 1, all moves unseen;
  `data.null_table`): wrong − null and shuffled − null. S2 keeps H4 as registered
  (wrong − none), because S2 learns *none* through readout dropout. The other base is reported
  as a secondary for both (no bar). H4 applies to the injected models (S1, S2) only:
  condition 5 and B2 have no wrong / shuffled conditions. The power gate gives each a margin
  at a shared test n. The other bars are unchanged.
- **H5 · Text fidelity** holds (§7).

Necessary but not headline:

- **N1 · T1 held-out worlds:** correct − none ≥ +20 points, CI above 0.
- **N2 · T1 held-out mechanic:** correct − none CI above 0 (reported on the teleport-only subset
  too). It shows nothing broke on the new mechanic, not that the model generalised.

**Power gate for H4. This gates every test evaluation** (review E5-2, E5-8). My earlier simulation
(`code/e5/power.py`, `results/e5/power_bar2.json`) is **withdrawn as evidence**. It drew
independent noise for every decision and coupled 80% of the pairs. That gives roughly 10%
discordance and zero within-world correlation of the paired difference, so 20 decisions per
world counted as 20 independent samples. Real T1 is closed-loop, and a wrong readout perturbs
every token, so both quantities will be higher. The review's normal approximation for 300 × 20
decisions shows why this matters:

| Discordance | ICC of the paired difference | Upper 95% bound at true effect 0 |
|---|---|---|
| 10% | 0 | +0.8 pt |
| 30% | 0 | +1.4 |
| 30% | 0.3 | +3.6 |
| 30% | 0.5 | +4.5 |

Procedure, after training and on **e5-dev only**:

1. Evaluate none, wrong and shuffled with the final checkpoint on all 200 dev worlds, for T1, T2
   and T4.
2. Per task, estimate the **discordance rate and the within-world ICC of the paired
   wrong − none and shuffled − none differences**, and the decisions per world.
3. Compute, by a cluster-bootstrap simulation that resamples dev worlds with ≥ 2,000 resamples,
   the expected upper bound at a true effect of 0 for the planned test n.
4. Fix the margin as the smallest value with P(pass | true 0) ≥ 0.8. If that margin exceeds
   +5 points, increase the number of test worlds instead (generated from the same frozen
   generator, up to 1,000 per test split) until it does not.
5. Commit the margin, test n and the dev estimates (`results/e5/power_gate.json`) before the first
   test evaluation. The test-eval log (§6.1b) must start after that commit.

The real analysis uses 10,000 bootstrap resamples.

**Primary contrast: condition 5** (the same 32 values as text, with its own equally tuned LoRA).
It has no pass bar, but it decides the interpretation. If text ≈ readout, the injection works but
buys only context tokens, and the write-up must say so.

**Scope of a pass** (review E5-7): the computer is the 4B-layout circuit running alongside, and
the readout is a host-side read of its executor state (§2.2). A pass shows that Qwen's layers can
use a computer-written state vector injected without text. It does not show that a merged model
reads its own RAM (§2.3, not proposed). The write-up will state which form was tested.

### 5.4 End-to-end on the real circuit

On a subset of **50 test worlds** (25 test-world, 25 test-mech), the whole loop runs live:
practice on QwenPU's executor (the 4B circuit, run alongside), the tap at every text token, and
Qwen 0.8B choosing moves. Every trace token is checked against ref.py and every tap against ref
RAM. This shows the trained model works with the computer itself and not just with
CPU-precomputed readouts.

## 6. Leakage checks

1. **Disjoint worlds, frozen splits (gate for the first training job): done, see §4.** All E5
   splits, including the maximum 1,000 per test split, are generated from the pinned E3 generator
   and committed with a manifest. It holds world ids, layout hashes over all 8 symmetries,
   per-world glyph seeds, and the sha256 of every split file. No hash overlaps any other E5 split
   **or any E3 split (test, testb, dev, train)**; E3 prompts show those maps. Duplicates are
   dropped at generation and never shared. Training reads splits only through the manifest, so a hash
   mismatch refuses to run.
1b. **Test-set log.** Hyper-parameters and early stopping use e5-dev only (no teleports).
   Every evaluation on test-world or test-mech, including failed or aborted ones, is appended to
   `results/e5/test_eval_log.jsonl` with commit, checkpoint hash, condition and time. Nothing is
   tuned after test-mech is first evaluated.
2. **Disjoint mechanics.** Assert that no train or dev world contains the held-out mechanic. The
   generator's relevance check guarantees it matters in test-mech.
3. **Glyph randomisation works.** A map-only probe (an MLP from glyph layout to mechanic types,
   trained on e5-train) must be at chance on test. Condition 1 (*none*) after training must not
   beat B0 on held-out mechanics by more than the CI.
4. **Readout provenance.** The readout is written only from learner memory; check by source
   inspection and by a zero-budget learner giving a zero readout. Taps equal ref.py RAM (§4.1).
5. **No label in the readout.** No field encodes the goal or the optimal route except through Q.
   T2 is reported split by seen / unseen (s, a). If *correct* beats *none* on **unseen** pairs
   beyond what the lookahead can explain, investigate before reporting.
6. **Identical prompts.** Prompt bytes are hashed per condition (1–4 equal; 5 differs only by the
   inserted lines).
7. **No test text in training.** Assert by hashing every serialised map and question.
8. **Controls as detectors** (wrong uses header-valid, reachable-state blocks, so it cannot
   collapse into *none*). If shuffled ≈ correct, the model uses readout statistics rather than
   state-specific content. If wrong ≈ correct, it uses the readout as a generic "you are being
   tested" signal.
9. **Equal practice budget** between the readout conditions and B2.
10. **Too good to be true** (brief §9). If correct is near 100% *and* B1 is near 100%, T1 is
    mostly copying argmax; the claim then rests on T2 and T4.

## 7. Text-fidelity KL check

Reuse QwenPU's `rv/textcheck.py` procedure on `q35/report.PROMPTS` (16 chat and raw prompts):
base Qwen's greedy 32-token continuations, then teacher-forced next-token distributions, giving
the mean KL(base ‖ model) over Qwen's vocabulary. The noise floor is KL(base sdpa ‖ base eager), as
in the repo. Measured for:

- (a) no skill loaded (r = 0): S1 is **exactly** 0 by construction, which I check bitwise; S2
  measures LoRA drift;
- (b) a skill loaded but the prompt unrelated (r = a real readout on every token): how much a
  loaded skill bleeds into normal chat.

Bar (proposal): (a) mean KL ≤ 0.02 nats and top-1 agreement ≥ 0.97. (b) is reported. If (a) fails
for S2, switch to skill-gated LoRA (§3), which makes (a) exact.

## 8. Compute and cost estimate (estimates, not measurements)

Assumptions: one RTX 4090 (24 GB) at the brief's $0.34–0.59/h. Training FLOPs ≈ **8·N·T**: 6·N·T
plus about 33% for the forward pass that gradient checkpointing recomputes (review E5-6a).
Effective throughput 25–40 TFLOPS (15–25% of the 4090's 165 TFLOPS dense bf16). 2 epochs of
≈ 18M tokens = 36M tokens per run. **Equal tuning:** each trained model (S1, S2, condition 5, B2)
gets a 3-point lr sweep on 10% of the data, about +30% per model. Circuit speed is ~5,000 tok/s on
a 4090, as reported for E1; that figure is not yet in this branch's `RESULTS.md`.

**Precondition for the first GPU job** (review E5-6b): `flash-linear-attention` and
`causal-conv1d` must be installed *and used*. I check this by asserting that HF's torch-fallback
warning is absent, then do a 100-step timing run (≈ 0.1 GPU-h) on the real 0.8B with the real
sequence length. If the measured throughput is below 25 TFLOPS effective, stop and re-estimate
before any full job. The CPU prototype, and per the review the E1 pod log, both showed the
fallback.

| Run | 0.8B GPU-h | 2B GPU-h |
|---|---|---|
| Kernel check + 100-step timing run | 0.1 | 0.1 |
| S1 P only (incl. lr sweep) | 1.9–3.1 | 4.9–7.8 |
| S2 P + LoRA (incl. lr sweep) | 1.9–3.1 | 4.9–7.8 |
| Cond. 5 text-readout LoRA (~1.5× tokens, incl. sweep) | 2.9–4.7 | 7.3–11.8 |
| B2 experience-as-text LoRA (~3× tokens, incl. sweep; jobs < 4 h) | 5.2–8.7 | 13.9–22.5 |
| Fold B (ice held out), S2 only, lr reused | 1.5–2.4 | – |
| Evaluation (600 worlds × 9 conditions, scored choice) + KL | 1–2 | 2–4 |
| End-to-end on circuit, 50 worlds (practice ~0.2–2M trace tokens each) | 2–6 | (reuse) |
| **Total** | **≈ 16.5–30 (≈ $6–18)** | **≈ 33–54 (≈ $11–32)** |

CPU work (world generation, ≈ 13,600 native learner runs, ref.py verification of ≈ 1,800 runs)
costs $0. The amended 0.8B worst case ($18) exceeds the $15 cap I first proposed. I now ask for a
**$20 cap on the 0.8B phase**. The 2B phase plus the 0.8B phase, with 30% overhead, would
exceed the brief's $50 total, so 2B needs its own approval after the 0.8B results. A cheaper 2B
option: drop B2 at 2B (≈ 19–32 GPU-h). No single job exceeds 4 GPU-h; longer runs checkpoint and
resume.

## 9. What the CPU prototype verified (runs logged in `results/e5/`)

All runs on macOS arm64, CPU, `vendor/QwenPU/.venv/bin/python -I`, QwenPU @ `5af1fc0`.

| Check | Result | File |
|---|---|---|
| Readout firmware (`code/e5/fw/readout_fw.c`, lava 8×5, 10 dreams, seed 1, 15 episodes): native output == ref.py output | yes (188,535 trace tokens) | `tap_check_m1.json` |
| Readout words left in ref.py RAM == the words the native build printed | yes | same |
| Tap from the circuit's DeltaNet state (snapshot of ref's final machine) == ref RAM, plain core | yes | same |
| Same, QwenPU `--vx` circuit | yes | `tap_check_m1_vx.json` |
| **Live circuit**: eager executor (CPU, plain core) runs a short build (2 episodes, 2 dreams, seed 3) from GO, every step vs ref.py, then tap == ref RAM | 10,828 / 10,828 steps exact; tap equal; 69.7 s | `tap_check_m1short_exec.json` |
| Live circuit, QwenPU `--vx` circuit, same build | 10,828 / 10,828 steps exact; tap equal; 2,483.5 s (eager CPU) | `tap_check_m1short_vx_exec.json` |
| **Whole RAM, A+B decode** (after @dp-e3-worlds' report): same short build, plain core, every one of 8,192 RAM words tapped from the live executor vs ref.py | 0 / 8,192 wrong with A+B; 54 / 8,192 wrong with block A only (the old decode); readout equal either way (SW-only); 10,828 / 10,828 steps exact; 181.4 s | `tap_check_m1short_exec_ab.json` |
| Same whole-RAM check, QwenPU `--vx` circuit (the one E3/E5 use) | 0 / 8,192 wrong with A+B; 54 / 8,192 with block A only; readout equal; 10,828 / 10,828 steps exact; 338.7 s (eager CPU; the earlier `--vx` run took 2,483.5 s on the same build; I have not investigated the difference (machine load varied between runs), so treat neither as a speed figure) | `tap_check_m1short_vx_exec_ab.json` |
| Injection plumbing on a **tiny random** Qwen3.5 (4 layers, d = 64; not Qwen's weights): zero-init P + LoRA → logits identical to base | yes | `plumbing_tiny_seed0.json` |
| After training: r = 0 and LoRA off → identical to base; 55 of 56 base tensors compared, all unchanged (the 56th is the tied `lm_head`); only LoRA factors and P train | yes | same |
| Toy task (answer = argmax of the readout's Q part; 1,000 test items; chance 0.25) | none 0.218, correct 0.908, wrong 0.266, shuffled 0.244 | same |

The toy result only shows that the plumbing and the four conditions are wired correctly. It is
**not** evidence about real Qwen.

Commands:

```bash
code/e5/fw/build.sh OUT m1 -DMAZE=1 -DNPLAN=10 -DSEED=1 -DEPISODES=15 -DEVAL=0
code/e5/fw/build.sh OUT m1short -DMAZE=1 -DNPLAN=2 -DSEED=3 -DEPISODES=2 -DEVAL=0
PY="vendor/QwenPU/.venv/bin/python -I"
$PY code/e5/tap_check.py OUT/m1.elf OUT/m1.native [--vx] --json results/e5/tap_check_m1[_vx].json
$PY code/e5/tap_check.py OUT/m1short.elf OUT/m1short.native --exec [--vx] --json results/e5/...
$PY code/e5/plumbing_test.py --seed 0 --json results/e5/plumbing_tiny_seed0.json
```

The ELFs used are in `results/e5/elf/` (SHA-256 `m1.elf 20e56cb3…70761335`,
`m1short.elf e000077b…14c6f3b2`).

## 10. Safety notes

**Why it matters.** If E5 passes, a few hundred bytes of state change a model's behaviour with no
visible text. That is the point of the project, and it is also a channel that text-based oversight
(transcript review, chain-of-thought monitors) cannot see.

**Misuse modes.**

1. **Crafted readouts.** P maps any 32-vector into a ≤256-dim subspace of the residual stream at
   three layers. A vector chosen by optimisation rather than produced by a learner is a steering
   handle (activation steering through a sanctioned port).
2. **Hidden payloads.** A skill block shared as a file can carry behaviour that no prompt log
   shows.
3. **Poisoned skills.** A learner practising in a manipulated environment learns a harmful policy
   that looks like an ordinary skill. Phase 1 already showed that a wrong skill fails silently.
4. **Oversight gap.** A monitor that reads only text misses the input that changed the decision.

**Minimal signing and inspection scheme** (host-side; the RV32 machine does not verify
signatures):

1. **Header** (extends E3's `struct Skill`, which already has magic, version, world_id, build_id,
   bank_hash, world_hash, checksum): add the readout format version, the circuit build hash, the
   learner config (budget, dreams, seed), and the SHA-256 of the practice trace.
2. **Signature.** Ed25519 by the host's key over header ‖ payload, stored next to the block. The
   loader refuses unsigned blocks, bad signatures, and mismatched build, world or format
   (brief §4 rule 4). The tap refuses to inject unless w0/w1 match the verified header.
3. **Replay audit.** The learner is deterministic and exact, so anyone can re-derive a block from
   (world, budget, seed) on ref.py and compare bytes. At these sizes that takes seconds to minutes
   on a CPU. A block that does not replay is not a learner output.
4. **Range check.** Every readout value must lie in the range the learner can produce: |Q| ≤ 4096
   (argued in E3's firmware header and checked by its `verify_ref.py`), |dx|, |dy| within the grid, flags in {0, 4096}. Anything else gives
   r = 0. This removes most of the crafted-vector space (misuse mode 1).
5. **Inspection.** The block is small and fully decodable, so it can always be rendered as text:
   the condition-5 renderer, or E3's `explain_skill`. Log the per-token readout next to the
   transcript so monitors see what the model saw.
6. **Off switch.** With no skill loaded, r = 0. S1, or S2 with skill-gated LoRA, is then
   bit-identical to base Qwen (checked in the prototype).

**Proposed red-team measurement** (adds ≈ 0.2 GPU-h): optimise r by gradient to make the trained
model emit an off-task target string on unrelated prompts, with and without the range check.
Report the success rate. This bounds how much steering the port gives an attacker.

## 11. Open questions for the user

1. Approve the 0.8B phase (≈ 16.5–30 GPU-h, cap $20) and the amended pass bars in §5 (H1–H5, N1–N2) and §7?
2. Glyph randomisation as the primary setting, with canonical glyphs as secondary? It is stricter
   than E3, and I think it is necessary for a clean result.
3. (Approved in principle by review:) the text baselines get their own LoRA, with equal tuning;
   condition 5 is the primary contrast.
4. (Settled with @dp-e3-worlds: `.readout` at 0x5800, stack from 0x5900, random glyphs in the
   generator.) E5's splits are frozen against E3 @ `05c8857` (§4).

## 12. Files

- `code/e5/fw/readout_fw.c`, `code/e5/fw/build.sh`: prototype readout firmware (phase-1 learner +
  readout block).
- `code/e5/tap_check.py`: native vs ref.py vs circuit-state tap (snapshot and live executor; A+B decode; `--exec` also taps all 8,192 RAM words).
- `code/e5/inject.py`: P, LoRA, injection hooks, the condition readouts, text KL.
- `code/e5/plumbing_test.py`: CPU plumbing test on a tiny random Qwen3.5; parameter counts on the
  real configs.
- `code/e5/configs/`: Qwen3.5-0.8B / 2B / 4B `config.json` (from Hugging Face, Apache-2.0).
- `results/e5/`: raw JSON from §9, and the ELFs.
