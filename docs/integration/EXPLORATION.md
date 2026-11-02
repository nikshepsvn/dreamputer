# Dreamputer × Main Character: integration exploration

Status: **design exploration only.** No product code was changed, nothing was built or run, and
nothing was spent. The life sim (`~/Documents/Default Project/graduate`, "Main Character" /
Slowburn) was read, not modified. Every Dreamputer number below is quoted from a logged run on
another branch, with its source. Anything else is either arithmetic on those numbers (shown in the
appendix) or an **idea** and labelled as one.

Dreamputer runs on Divyansh Agrawal's **QwenPU** and **Qwenputer** (code MIT, weights Apache-2.0
as a modification of Qwen3.5). The compiled RV32 computer, its DeltaNet RAM, the exit/kept-dims
mechanism and the text bridge are his work.

Partway through, the `@organizer` terminal relayed three more directions it said came from the
user: (1) a **central director brain** that owns the whole world state and decides the beats
(when to message, post, run events), with the LLM only rendering them; (2) "**it can be multiple
tiny models too**", meaning a society of small models under a coordinator; (3) "**maybe they can
share state with each other**", meaning gossip and per-character beliefs (§1.7). All three fit the brief's
planner and "anything else" items, so they get the first section (§1). Treat them as relayed
requests, not as words I have from the user directly.

---

## 0. TL;DR

**The main finding is a framing one.** Main Character already has the architecture people
usually pitch Dreamputer for: "**the LLM writes, Jev judges, code decides**". Gates, deltas,
clamps, decay, the daily gain cap and strikes all live in exact TypeScript (`relationship.ts`,
`signals.ts`). So "an exact engine the LLM can't contradict" is not new here, and running that
engine on the QwenPU computer instead of in TypeScript would make it about a million times
slower and no more exact. Dreamputer is useful to this game in three ways, from most to least
practical:

1. **Its results and designs, run as native code**: E4's per-situation preference bandit, E3's
   practice / explain / save / restore loop with labelled, refusable skill blocks, and the
   inspect-everything discipline. Available now, at zero GPU cost.
2. **The QwenPU computer as a runtime**: exact and batchable (E2: 24.8k tok/s at B = 64 on one
   4090), but slower than native in every serving role. Its only edge is demo value, until (3)
   works.
3. **The direct readout (E5)**: a character model that conditions on game state with no text in
   between. This is the only genuinely new capability, and **it is untested**: E5 is a design,
   no training has run.

**Ranked shortlist**

| # | Idea | Runs on | Why it ranks here | Uses |
|---|---|---|---|---|
| 1 | **Exact Director + non-overridable guardrail layer**, with a beat log and "why did this happen?" | native TS, server | It fills a real gap. Today **five independent subsystems** schedule unsolicited contact (see §1.3), with no global cap and no quiet hours. One coordinator makes pacing coherent across 36 characters, and it is where the ethical guarantees live. It also owns the fact log that per-character beliefs and gossip need (§1.7). Cheap, testable, no ML risk. | E4 header/inspection discipline; phase-1 Dyna as a later planner |
| 2 | **Per-character tiny learners: "what they've learned about you"** | native TS (same block runs on QwenPU for the demo) | The closest transfer from Dreamputer. It replaces a random roll (`attentionState`, `signatureRoll`) and part of a lossy 100-word memory note (the E4 *text-memory* baseline, in production) with a calibrated, drift-aware table the player can see and correct. | E4 (UCB c=0.25: 0.806 last-200 acceptance vs 0.850 oracle; drift recovery in 112 interactions; 544-byte block; header refusal 20/20) |
| 3 | **Characters who really get better at things**: off-screen practice, mini-games, teachable and giftable skills | native; QwenPU optional for showcase | Real, causal progress the player can influence, instead of narrated progress. Gives skills and memories as items with provenance. | E3 (practice 800 moves → route reaches goal 94/100 test, 58/60 testb; save/load with 5 firmware + 4 host refusals) |
| 4 | **State-conditioned voice via direct readout** | small open model + E5 projection | Could cut the prompt's state block and give continuous state-to-voice conditioning. Depends entirely on E5 passing, and on a small model writing as well as the current API model, which is unlikely without work. | E5 design (32-value readout, P ≈ 0.8M params + LoRA on 0.8B) |
| ★ | **Long shot, "the world in the weights"** | QwenPU merged checkpoint | Director + per-character learners run *inside* the model's DeltaNet RAM. The voice layers read them directly, and a save game is one 32 KB state block. See §6. | E1/E2 exactness, E3 save/restore, E5 §2.3 merged-form readout |

**Do not build:** a director or planner whose reward is retention (session length, return
frequency, notification opens). §4 explains why and what to measure instead. Also skip: per-player
LoRA, QwenPU as the production engine, DeltaNet state as the *only* memory, and a large on-device LM.

---

## 1. The central director (the relayed main direction)

### 1.1 What it is

One exact, inspectable state machine per player owns the world: every character's bond, mood,
schedule block, learned table and open threads; the player's life (money, energy, job, shifts,
haul, Pulse); events, dates, posts and stories. On each tick it **proposes beats** (Maya texts
about the raku firing; Leo posts a story; a life event fires; Dante's friend hears gossip). It
**scores** them, passes them through a **guardrail layer it cannot override**, and **commits**
the survivors to a single per-player beat queue. The LLM renders the committed beat in the
character's voice; Jev keeps judging what the player writes; code still applies every stake.

```
           proposals                       exact, pure, unit-tested
 cadence.ts ─┐                          ┌──────────────────────────────┐
 per-char    ├─► Director.score() ────► │ Guardrail layer (no override)│ ──► beat queue ──► LLM renders
 learners ───┤   (rules → bandit →      │ caps · quiet hours · no guilt│        │           (voice only)
 events.ts ──┤    planner, in phases)   │ · care mode · why-log        │        ▼
 pulse.ts ───┘                          └──────────────────────────────┘    push.ts (only caller)
             ▲                                                                  │
             └──────── world state (Postgres rows + small learner blocks) ◄─────┘ player acts; Jev judges; code applies
```

**Replies are never director-gated.** When the player writes, the character's reply runs on
the existing `herTurn` path and its human timing (`planRead`). The director only owns
**unsolicited** beats. Holding back replies to shape behaviour is a manipulation lever, and it
stays out of the director's reach on purpose.

### 1.2 Brain options: one central brain vs a society of tiny models

| | **A. One big brain** (an LLM plans everything) | **B. Society of tiny models, no coordinator** (status quo, roughly) | **C. Tiny models under one exact coordinator** (recommended) |
|---|---|---|---|
| What decides | an LLM call reads world state and emits a plan | each subsystem schedules its own jobs | per-character learners and specialists *propose*; an exact coordinator *disposes* |
| Consistency across characters | poor: the plan can contradict state, and contradictions are hard to detect | none globally: no subsystem knows about the others | **exact**: one world state, one queue |
| Can it enforce caps / quiet hours? | only by asking nicely | per subsystem only | **yes, by construction** |
| Emergent behaviour (characters reacting to each other) | fluent but ungrounded | ad hoc (`ripples.ts`, `circleOf`) | grounded: an event bus over the 47-tie graph, rate-limited by the coordinator |
| Shared vs private knowledge (§1.7) | can't keep 36 belief states apart reliably | no shared truth | one fact log + per-character beliefs with provenance |
| Cost per player | one LLM call per tick on top of the voice calls | ≈ 0 extra | ≈ 0 extra natively (µs per decision) |
| Latency | seconds per plan | ms | ms |
| Debuggability | low (why did it decide that?) | medium | **high**: deterministic, seeded, every beat logged with its rule and inputs |
| On-device | no | the core package already runs in the app | yes: pure TS, a few KB of state per player |
| Where QwenPU fits | it doesn't | it doesn't | the coordinator + learners are small fixed-point programs; they *can* run as batched RV32 learners for the demo (§1.6) |

**Recommendation: C.** The "tiny models" should mostly be *tiny learners and rule modules*:
bytes to kilobytes of exact state, not neural nets. The specialists:

| Specialist | Form | Proposes / decides | Exists today as |
|---|---|---|---|
| Per-character learner (×36) | E4-style bandit block, ≈ 0.5 KB each | which register, thread and channel this character leans to with this player; whether they'd reach out | `attentionState`/`signatureRoll` random rolls; `initiativeAfterHours` |
| Pacing | rules first, then a constrained bandit over beat *types* and *slots* | how many unsolicited beats today, and in which slots | nothing global |
| Event planner | rules + seeded templates (already pure in `events.ts`) | which life event, when; ties events to open threads | `maybeEvent` on the state poll |
| Post / story generator | LLM, voice only | text of a post the director already scheduled | `pulse-tick` |
| Economy / haul | exact rules (`life.ts`) | prices, rent, pay; never touched by any learner | `life.ts`, `haul.ts` |
| Social graph | exact rules over `ties.json` | who hears what, with delay and closeness filters | `ripples.ts`, `circleOf` |
| Safety / care | Jev classifiers + `guard.ts` | care mode, blocked lines, guilt-trip lint | `guard.ts`, `understand.ts` safety |
| Coordinator + guardrails | exact TS, pure | final say | — |

### 1.3 Fit with the current code (what moves into the director)

From reading the game's source (read-only; line refs are from the current checkout and may move):

| Today | Who schedules it | Moves to |
|---|---|---|
| Character texts first after silence | `agent.ts: scheduleInitiative` → `initiativeAfterHours(interest)` (2–20 h when keen, never if interest < 0.45; at most 1 unanswered) | **proposal**; the director picks the slot inside the same window, subject to guardrails |
| Character follows up on something you mentioned | `agent.ts` after a turn (`turn.followup`, `force: true`) | proposal (high priority; this is the "she remembered" moment) |
| Character DMs you about your Pulse post | `pulse.ts` ~L273, `Math.random() < 0.5`, 90–330 s, `force: true` | proposal; the coin flip becomes the character's learned lean |
| Contacts text first | `contacts.ts: maybePing`, triggered from the 1.5 s state poll | proposal |
| Life events | `events.ts: maybeEvent`, triggered from the state poll | proposal (event planner) |
| Feed refresh | `pulse-tick` every 90 s while browsing | stays as is (pulled by the player, not pushed) |
| Push notifications | `push.ts: notify`, called from `agent.ts` for any first message when the app has been idle 45 s | **only the guardrail dispatcher may call it** |
| Bond rules, gates, decay | `relationship.ts` (pure) | unchanged; the director reads them |
| Reply timing | `cadence.ts: planRead`, `typingPlan` | unchanged; replies bypass the director |
| Long-term memory | `memory.ts`: a 100-word LLM note every 14 messages | kept, plus structured learned tables beside it (#2) |

The concrete gap: `force: true` initiatives (follow-ups and post DMs) skip the
one-unanswered rule; contact pings and life events trigger off polling; and push fires for any of
them. With 36 characters, 5 contacts and the event roller, nothing bounds how many unsolicited
pings a player gets in a day or at what hour. I did not run the game, so **I have not measured
how often this happens in practice**; it is what the code allows.

### 1.4 What the director optimises (and what it must not)

**Objective: the player's enjoyment and agency, measured honestly.** In phases:

- **Phase 0, rules only** (ship first): fixed priorities (follow-ups > threads peaking today >
  post DMs > ambient), the existing cadence windows, and the guardrails. No learning, so nothing to
  game.
- **Phase 1, constrained bandit** over beat *types* per context (e.g. {follow-up, thread news,
  photo, plan suggestion, quiet} × {morning, evening, weekend}). Reward comes only from the
  **allowed signals**:
  - an optional one-tap end-of-session rating (sampled, never nagging);
  - the quality of the player's *own* reply to that beat (Jev effort / warmth; already computed in
    `understand.ts`);
  - explicit positives (heart tapback on the beat; "more like this");
  - strong negatives: snooze, mute, "too much", turning notifications off;
  - the player's declared pace setting ("slow burn ↔ lively"), as a hard prior.
- **Phase 2, Dyna-style lookahead** (phase 1's learner idea) to place thread payoffs: when Maya
  hears from the gallery, when a date fits. The objective is **story coherence and payoff
  timing**, not engagement.

**Forbidden as reward or targeting input, enforced by the type of the reward function** (it does
not receive these fields): session length; return frequency; notification open rate on its own;
time since the player last opened the app (beyond the existing in-fiction "hours silent"); spend;
late-night activity; any distress signal.

### 1.5 The guardrail layer (exact, separate, the director cannot override)

A pure function `guard(beats, world, settings, now) → {send, defer, drop, why}` that runs after
scoring. It has its own tests and its own owner, and the director has no code path around it.
Suggested defaults (all player-adjustable downward; the upward bounds are fixed):

1. **Unsolicited-ping budget:** ≤ 3 per day across the whole cast and contacts (player range
   0–6); ≤ 1 per character per day; ≥ 2 h between any two pushes (no dogpiles).
2. **Quiet hours:** player-set, default 23:00–09:00 local. Beats may land in-app silently; no
   push. Characters' own sleep blocks still apply on top.
3. **No guilt, no absence pressure:** push bodies and initiative messages are linted (Jev
   classifier plus a phrase list) for guilt-tripping ("where'd you go", "ignoring me", "I've been
   waiting"); a hit drops the beat. Push copy never mentions other characters, never counts days
   away, never teases ("you won't believe…").
4. **Jealousy only as a consequence:** jealousy reactions are allowed only in reply to something
   the player actually did in-game (the existing attention block). The director may never
   *schedule* a jealousy beat, or time one to the player's absence.
5. **No variable-reward scheduling:** outcomes stay deterministic given state (as gates already
   are). Timing randomness is allowed only inside a fixed realism window; the director can't widen
   or move it to chase opens.
6. **Natural stopping points:** after "gtg / goodnight / heading out" (a Jev reading), no new
   unsolicited beats that session. Characters going to sleep stays a feature.
7. **Care mode:** if `guard.ts`/Jev flags distress, self-harm or statements about real-world
   isolation, romance escalation pauses, unsolicited pings stop for 24 h unless the player opts in,
   and support resources are shown. A detected vulnerability is never a targeting signal.
8. **Pause life:** one toggle freezes decay and all unsolicited beats (vacation mode).
9. **Why-log:** every committed or dropped beat stores `{rule, inputs, learner values, guard
   verdict}`. The player gets a "Why did this happen?" sheet ("Maya texted because she's keen
   (high interest) and her raku firing is today; it waited until 10:00 because of your quiet
   hours"). Director mode (`DIRECTOR=1`) shows the raw record.

Test it the way E4 tested refusals: property-based fuzzing over simulated players (binge,
casual, night owl, five-day gap, juggling six matches). The invariants (budget, quiet hours,
spacing) must hold in **100% of simulated days**. A guardrail that holds "usually" is a bug.

### 1.6 Where the director runs

| Option | Practical? | Per-player cost (appendix) | Latency | Save / restore | Debug |
|---|---|---|---|---|---|
| **Native TS on the server** (recommended) | yes, today | ≈ 0 (µs per decision) | ms | JSON in Postgres; labelled, versioned blocks | best: seeded, replayable, why-log |
| Native TS on device | yes; `@slowburn/core` already ships in the app | 0 server | ms | local + sync | good; harder to audit centrally |
| **QwenPU computer** (demo) | works for the demo; exact by E1/E2's evidence | ≈ $0.004 per player-day at an assumed 864 decisions/day (assumption, appendix A3) | 0.15 s per decision at B = 1, ~2 s per row at B = 64 | the 32 KB RAM image; a 36-character table at 544 B each is ≈ 19.6 KB, which fits beside the code's stack (estimate) | exact replay against `ref.py`, but you debug RV32 traces |
| **Purpose-built model** (§5, §6) | research | unknown | unknown | DeltaNet / readout state | worst |

The QwenPU director has one honest selling point: it **is** the model. If E5's readout works,
the voice layers could feel the director's state with no prompt. Without E5, it is a slow CPU.

### 1.7 Shared and partial state: gossip, beliefs, and who knows what

(Relayed by `@organizer` as a further user addition: "maybe they can share state with each
other".) The game already has the seed of this: a 47-tie graph (`content/ties.json`), `circleOf`,
`ripples.ts`, and a prompt line telling a character "you've heard through X that this person is
talking to them too". What's missing is a model of **who knows what, and how they came to
know it**.

**The design (idea): one source of truth for facts, a separate belief state per character.**

- **World facts** live in an append-only event log owned by the coordinator: "player told Maya
  they're quitting their job (confided)", "player has 4 live matches", "Leo posted X". These are
  the truth, and they are exact.
- **Beliefs**, per character: `{fact_id, believed_value, source, heard_at, confidence}`. A
  character's prompt (and its learner) sees **only its beliefs**, never the world table. So
  characters can be out of date, or wrong about each other and about the player, and every belief
  has a recorded path.
- **Delivery is a rule, not an LLM decision.** A fact reaches a character only through a
  delivery event that the coordinator computed: along a tie, gated by closeness (friend / ex /
  coworker / acquaintance), after a delay drawn from a fixed window, with a seeded **distortion**
  that may only *lose detail* ("quitting their job" → "something going on at work") or soften.
  Distortion **never invents** wrongdoing by the player.
- **Invariant (testable):** no character holds a belief without a delivery event in the log, and
  every delivery cites its tie. That makes "how did Hana know?" always answerable, in the why-log
  and to the player.

**Fair rules for confidences.** The risk named in the relay is real: a player confides in one
character, another finds out, and it feels like a betrayal by the game rather than a story
beat. Rules (all exact, all in the guardrail layer):

1. **Explicit confidences never spread.** If the player says "don't tell anyone" or Jev reads the
   message as a confidence, the fact is tagged `confided` and has no delivery path. If a
   character breaks a confidence, it is an authored story beat for a specific character with that
   flaw, signposted in advance in their profile, never a random roll.
2. **Visible ties.** Before the player confides, the UI shows who is close to whom ("Hana and
   Maya are best friends"). Information then spreads only where the player could have seen it
   going.
3. **Cues when it spreads.** When a fact reaches someone, the player gets an in-fiction hint ("Maya
   seems to know about the job thing") and the why-log shows the path. No gotchas.
4. **Correction.** The player can set the record straight; the character's belief updates with the
   player as source. Rumours are a story the player can act on.
5. **The juggling reveal** (an existing mechanic) goes through the same rules: it travels only
   along visible ties, with delay, and never surfaces in a push.

**Mechanisms, by runtime:**

| Mechanism | Native (recommended) | On the QwenPU computer | Notes |
|---|---|---|---|
| Shared world facts + per-character beliefs | Postgres event log + per-character belief rows | **one player's whole world in one machine**: 36 belief tables + fact log inside 32 KB RAM, characters as structs (estimate: fits only with compact encodings) | simplest exact form |
| Message passing between learners | coordinator delivers events to learners' update functions | **host-mediated copy between batched rows**: read row A's RAM through the fixed tap (E5 `tap_check.py`), write into row B's state at a bridge park point. **Idea; untested.** E2's rows are fully independent, with no shared memory | only needed if each character is its own row |
| Shared memory regions | a shared table, read-only to characters | a shared RAM region inside one row (trivial); across rows, none exists | — |
| E5-style readout of *another* character's state | n/a | the voice model reads B's vector directly | **A consistency hazard:** reading B's *true* state breaks belief separation. If used at all, A should read **A's belief about B**, never B itself |

**Effect on the recommendation:** none to the shape. This makes C (tiny learners under one
exact coordinator) more clearly right, because only a coordinator that owns the log can
guarantee provenance and the confidence rules. A single LLM brain cannot keep 36 belief states
apart reliably, and uncoordinated subsystems have no shared truth to diverge from.

---

## 2. Idea catalogue

Each entry: player experience · why better than LLM + database · feasibility · latency and cost ·
risks · what we already have. "Idea" means untested.

### 2.1 Per-character learner: "what they've learned about you" (shortlist #2)

- **Player experience.** Maya leans into the threads you actually light up on (the gallery, not
  the dog), keeps it short when you're replying between things, and gets dry late at night if
  that's what you enjoy. In her contact card a page reads **"What Maya's noticed about you"**:
  *late-night texter · likes it when she teases · cares about the gallery*. Each line has a "not
  really" button, and correcting her updates the table. Adapting to someone is how real people
  behave; being able to see it and fix it is what makes it fair.
- **Why better than LLM + DB.** Today this lives in (a) `memory.ts`, a 100-word LLM note
  rewritten every 14 messages, which is exactly E4's *text-memory* baseline and has the same
  weaknesses (lossy, can drift or contradict, can't be inspected numerically), and (b) random
  rolls: `attentionState()` and `signatureRoll()` choose register by `Math.random()`. A bandit
  per (situation × style) is calibrated, recovers from drift, costs nothing per turn, and its table
  prints in words (E4 printed `teammate/normal: formal long bullets p=0.71 n=47 ok`).
- **Concrete mapping (idea).** Situations: channel {app, grid, texts} × player energy (Jev effort
  low/high) × time {day, late} = 12. Styles: {tease, sincere} × {short, fuller} × {ask, share} = 8,
  the same 8-arm shape as E4. **Bounded by the bible:** the learned lean only biases choices inside
  the range the character's voice allows, and mood still rolls, so she never becomes a mirror.
  Separately, a per-character *thread* table (which life threads you respond to) feeds the
  director's proposals.
- **Reward (the ethical line).** Allowed: the quality of the player's next message in that
  conversation (Jev effort / warmth), tapbacks, explicit corrections on the panel. **Not** reply
  latency, session length or whether they came back. "Adapts to what you enjoy talking about" is
  fine; "learns what brings you back" is the manipulative version.
- **Two-sided realism (idea).** Characters also keep an exact *hidden* preference table (from
  `turnOns`/`turnOffs`, venue `loves`, lore depth) that the player learns. That is E3's
  hidden-rules setting with the player as the learner. Outcomes become consistent and learnable:
  mastery, not dice.
- **Feasibility.** High. E4's learner is ~300 lines of fixed-point C and ports to TS directly.
  State: 544 B per character-player pair (E4's block), ≈ 19.6 KB for all 36.
- **Latency / cost.** Native: µs, $0. On QwenPU: 780 trace tokens per decision (E4, ucb_c025),
  0.15 s at B = 1 on a 4090 (E1 speed; E4 review E4-4).
- **Risks.** (1) **E4's pass bar was never evaluated**: the text-memory baseline needs Qwen and
  hasn't run. (2) **Review finding E4-1:** a win-stay / lose-shift heuristic was never tested and
  may match the bandit. For the game that's fine (ship the simplest thing that works), but it means
  "Dreamputer's bandit beats an LLM note" is **unproven**. (3) Over-adaptation reads as sycophancy;
  hence the bible bound. (4) The learned table is personal data: deletable, exportable.
- **We have:** E4 (`worktree-dp-e4`): UCB c = 0.25 reaches 0.806 last-200 expected acceptance
  vs 0.850 oracle; t80 208 [180–246]; drift recovery 112 [77–163] interactions; restore with
  header refusal (another user's block REFUSED 20/20; with the check compiled out, acceptance drops
  to about random).

### 2.2 Exact game-state engine the LLM can't contradict

- **Experience.** Nothing new on screen. Fewer "she said she's never been to Lisbon, but her
  lore says she grew up there" moments.
- **Honest finding.** The engine already exists in TS. What's missing is a **contradiction
  check**: the LLM can still *say* things that conflict with state (lore, schedule, past
  promises). Idea: a post-generation check (Jev or rules) against revealed lore, schedule
  block and the player-facts list, wired into `guard.ts`'s regenerate-once path.
- **Dreamputer's role:** none at runtime. Its lesson, labelled state with refusal on mismatch,
  applies to save files and to the learned blocks.
- **Feasibility / cost:** high; one Jev call per turn (already the pattern).

### 2.3 Off-screen practice: characters who really get better (shortlist #3)

- **Experience.** Maya's copper-glaze experiments succeed or fail for real over in-game weeks.
  You suggest something ("try a slower cool"), and it changes what she tries. When it works she
  tells you what she figured out, and it's true to what the learner learned. Mini-games (a card
  game with Finn, a climbing route with Selin) where the character's skill is a learned policy:
  they get better by practising, can **teach you**, and you can teach them (your play becomes their
  experience).
- **Skills and memories as items (idea).** "The route Selin taught you" is a saved skill block
  with provenance. It can be given to another character along the tie graph ("Selin showed Leo
  your route"), and refused if it doesn't fit (E3's wrong-world refusal becomes "that's a bouldering
  trick, not a card trick"). Memories as keepsakes: a date's summary + learned facts saved as a
  labelled block the player can revisit, never sold.
- **Why better than LLM + DB.** Narrated progress is a counter plus prose, so players learn
  that nothing is really happening. Causal progress responds to your input, can be explained
  from the actual table (E3's `explain_skill`), and varies between playthroughs.
- **Feasibility.** Medium. The hard part is design: mapping a learnable abstract task to a
  narrative skill. Learners themselves are proven (gridworlds, bandits).
- **Cost.** Native: ms. QwenPU: one 800-move practice is 770,341 trace tokens (E3 median),
  ≈ 31 GPU-seconds batched, ≈ $0.005 at $0.59/h (appendix). Asynchronous, so latency doesn't
  matter.
- **Risks.** Mini-games can turn into chores. Keep them optional and short, and never gate
  romance on them.
- **We have:** E3 (worlds, firmware, save / load / refuse, explanations; CPU only, **no Qwen
  results yet**); phase-1 dreaming ("she slept on it": Dyna replay as an overnight consolidation
  beat, idea).

### 2.4 Direct-readout character ("feels" state without text) (shortlist #4)

- **Experience.** Same chats, but warmth, hesitation and length track the bond continuously,
  rather than four text buckets ("attraction some, trust solid…" in `relationshipBlock`).
- **Mapping.** E5's readout block is 32 Q12 values per token. The game's state fits in 32: four
  bond dims, interest, mood one-hot, temperament (3), gate distances (3), the learned lean
  (8 arm values), thread salience (a few), hours silent, care-mode flag. **Idea.**
- **Why better.** Fewer prompt tokens; conditioning that can't be "argued with" by the
  transcript; smooth interpolation. But note: a plain state vector → soft-prompt projection on any
  open model (CTRL/prefix-style conditioning, well known) gets most of this **without** QwenPU.
  QwenPU matters only if the state is *computed inside* the model (§6).
- **Feasibility.** Low to medium, and it hinges on E5. A 0.8B–2B open model writing to the
  current realism bar (~0.83 Jev realism per the game's README) is a big unknown.
- **Cost.** Serving a 0.8–2B model: cheap per token, but it's a new serving stack to run.
- **Risks.** E5's own safety note applies directly: a readout is a steering channel that
  transcript review can't see. In a dating game an operator could make a character needier when a
  player hasn't paid, and no log would show it. Guardrail: the readout carries only documented
  game-state fields, is signed (E5 §7), and is shown in director mode and the why-log.
- **We have:** E5 design + frozen splits + tap check (`worktree-dp-e5-design`); **no training
  run.**

### 2.5 DeltaNet / recurrent state as per-character long-term memory

- **Idea.** Save the model's recurrent state after reading the relationship, instead of
  re-prompting with a transcript + note.
- **Reality check.** Qwen3.5 is hybrid: every 4th layer is full attention (E5 §1), so the
  KV cache still grows with history. The DeltaNet part is fixed-size but large: about 25 MB per
  conversation for 4B (bf16, assuming 128×128 per head; estimate) and ≈ 9 MB for 0.8B. Times 36
  characters, that's hundreds of MB per player, and fidelity over months is unknown. It is not
  exact.
- **Verdict.** Interesting as *soft gist* memory next to the exact core, not as the store of
  record. Research-only.

### 2.6 Compiled rule circuit + small LM for voice

- **Idea.** Compile `relationship.ts`-level rules (~170 lines of integer arithmetic) into the
  model's chip layers, and let a small LM do voice. This is §6's long shot in its minimal form.
  The rules run on QwenPU's RV32 as C today; compiling *new circuits* is a large job (the E6
  precedent: modelled only, savings 1.08–1.23×).

### 2.7 Hybrid planners (MCTS / Dyna) choosing narrative beats

- This is the director's phase 2 (§1.4). **Highest manipulation risk of anything here** if the
  objective slips toward retention. Allowed objective: thread payoff timing and coherence, with the
  player's declared pace and allowed satisfaction signals.

### 2.8 Per-character LoRA vs state cartridges

| | Per-character LoRA (36) | Per-player-pair LoRA | State block / cartridge (E5) |
|---|---|---|---|
| What it captures | static voice | voice + relationship | relationship state, zero training per pair |
| Feasible | yes, on an open base model (LoRA r16 on 0.8B ≈ 10.2M params ≈ 20 MB bf16, E5 count) | **no**: training per player, storage per pair | only if E5 passes |
| Note | only worth it if moving off the Venice API | — | E5 calls it a "skill block"; "cartridge" belongs to Hazy Research |

### 2.9 On-device

- The exact core (`@slowburn/core`) already runs in the Expo app; the director and learners
  can too (§1.6). A 0.8B model on a phone is plausible quantised, but voice quality and
  uncensored-model distribution through app stores are real blockers. **QwenPU on a phone is
  pointless**: native code is ~10⁶× faster for the same exact result.

### 2.10 Other ideas found along the way

- **Rehearsal mode** (idea): practise a hard conversation (an apology, asking for the number)
  with a sandboxed copy of the character; bond unaffected. Agency without stakes. A Dreamputer
  link: the snapshot/restore discipline.
- **Social-graph simulation:** characters' tiny learners update from each other's events over
  the 47 ties ("Hana and Amara both like your posts; Hana mentions it"), rate-limited by the
  director so gossip feels noticed, not spammy.
- **Auditable fairness** (idea): publish "how relationships work" (gates, decay, caps) and expose
  the why-log. Exact rules make "no hidden retention levers" a claim you can check.
- **"Previously on"** (`previously.ts`) is already the right kind of return feature: it summarises
  rather than pressures. The director should feed it real beats.

---

## 3. What the QwenPU computer specifically adds

| Claim | Status |
|---|---|
| Exact | Yes, but native TS is equally exact for game rules. |
| Learns skills in minutes | Yes (E1: 0.6–3.5 min per learner at B = 1), but native C learns the same skill in milliseconds. |
| Saves / restores labelled skill state | Yes (phase 1, E3, E4), and native code can too; the *discipline* is the transferable part. |
| Batched | 24.8k useful tok/s at B = 64, Triton, 4090 (E2); saturates near B = 32. |
| Lives inside the language model | The genuinely distinctive property. Useful **only if** the model's own layers can read it (E5, untested). |
| Cheaper with a learning instruction | No: modelled fused TD op saves 1.08–1.23× (E6), far from 10–20×. |

So: **native for production; QwenPU for the demo and for the E5 research bet.**

---

## 4. Engagement and ethics

The brief asks for maximum engagement *and* realism. The honest version of that is a game people
are glad they played: agency, mastery, characters with their own lives, and natural stopping
points. Compulsion loops are the dishonest version.

### 4.1 Designs flagged in this exploration

| Design | Risk | Honest alternative |
|---|---|---|
| Director rewarded on retention / opens | Learns to time pings to loneliness, absence and late nights | Reward = allowed satisfaction signals only (§1.4); forbidden fields not even passed in |
| Learner rewarded on reply latency or returns | Learns what pulls people back, not what they enjoy | Reward = in-conversation quality + explicit feedback |
| "She misses you" pings scaled by absence | Guilt and anxiety as a return mechanic | Initiatives about *her life* and *your* mentioned plans; guilt lint (§1.5.3) |
| Scheduled jealousy beats | Manufactured anxiety | Jealousy only as a reaction to real in-game choices (§1.5.4) |
| Randomised reward timing | Variable-ratio compulsion | Deterministic outcomes; bounded realism jitter (§1.5.5) |
| Perfectly adaptive partner | Sycophancy; fosters dependence on someone who never pushes back | Bible-bounded adaptation; characters keep their own preferences, boundaries and busy days |
| Readout steering (E5) | Invisible behaviour change | Documented fields only, signed, shown in the why-log |
| Using distress as a signal | Targeting vulnerable users | Care mode; vulnerability is never a feature for any learner |

### 4.2 Existing game mechanics worth a second look (observations, not verdicts)

Already good, and should stay: trust never decays; daily gain cap (no marathon grinding); a
character won't double-initiate after an unanswered initiative; characters sleep (a natural stop);
push only when the app is idle; 18+ gate; boundaries and unmatch; "Previously on" recaps.

Worth reconsidering:
- **Decay runs on wall-clock time** (`decay()` with real hours at `PACE=1`): attraction and
  curiosity drop after 20 h of silence, scaled by `coolsOff`. Combined with push, that is an
  absence penalty: the loss-aversion pattern streaks use. Options: a *Pause life* toggle, decay
  measured in days the player was active, or a floor.
- **The attention block** shows characters the "active" dot and, for 12 of 36 characters
  (jealousy ≥ 0.5), says "That stings more than you'd admit". As an in-fiction consequence of
  juggling it's realistic and the README owns it as a design choice. The risk is when it is
  paired with pushes: a jealous ping to someone who stepped away. Keep it in replies; keep it out
  of push copy and director scheduling.
- **`force: true` initiatives and polling-triggered pings bypass any global budget** (§1.3).

### 4.3 Metrics (co-primary, pre-registered for any test)

- **Session satisfaction:** optional one-tap rating at natural session ends, sampled ≤ 1/day.
- **Voluntary return:** share of sessions *not* opened from a notification (higher is better).
- **Notification-attributed opens:** tracked as a guardrail; a rise without a satisfaction rise
  is a red flag.
- **Regret item** (weekly, optional): "Was the time you spent here this week well spent?"
- **Late-night share:** fraction of play after quiet-hours start; should not rise.
- **Long-tail session length:** p95/p99; alert on growth.
- **Opt-outs:** notification disables, mutes, "too much" taps, Pause-life use.
- **Guilt / anxiety language** in the player's own messages (Jev), as a population rate only.
- **Rule:** no experiment ships on a retention gain unless satisfaction and the regret item hold
  or improve and every guardrail metric holds.

---

## 5. Quick-win prototype plan: Director v0 + guardrail layer (+ learners in v1)

Built in the **Dreamputer repo** as an offline simulator, so the game stays untouched. The game's
agent can lift the pure modules later.

**Scope (≈ 3–5 days, CPU only, $0):**

1. `code/lifesim/director/` (TypeScript, pure, no I/O):
   - `world.ts`: the minimal world state (per-character bond/mood/schedule/learner block; player
     settings: quiet hours, ping budget, pace). Character data is **read** from the game's
     `packages/core/characters/*.json` (read-only import, never written).
   - `propose.ts`: re-implements today's five sources as proposal generators, using the same
     rules (`initiativeAfterHours`, follow-ups, post DMs at p = 0.5, contact pings, events).
   - `guard.ts`: §1.5 as a pure function, with a why-record for every decision.
   - `director.ts`: phase-0 rules scoring; commit; beat log.
2. **Simulator** (`sim.ts`): synthetic players (casual 1 session/day; binge; night owl; five-day
   gap; juggler with 6 live matches), 30 sim-days, seeded.
3. **Measure, current policy vs Director v0:** unsolicited pings per day (median, p95, max);
   pushes inside quiet hours; pushes within 2 h of each other; per-character share; beats dropped
   by each rule.
4. **Acceptance:** Director v0 meets every guardrail invariant on 100% of simulated days under
   fuzzing (10k random player-days). Current-policy numbers reported as found, without assuming
   they're bad.
5. **v1 (+2–3 days):** port E4's UCB c = 0.25 and a win-stay/lose-shift baseline (review E4-1)
   to TS as per-character learners. Simulated players get hidden style/thread preferences with a
   drift at day 15. Report t80, recovery and table accuracy, same metrics as E4. Add the "What
   they've noticed" text rendering of the table.
6. **Hand-off doc** for the game's agent: the exact diffs needed in `agent.ts`, `pulse.ts`,
   `contacts.ts`, `events.ts`, `push.ts` (§1.3), behind a flag. I'd write it; they'd apply it.

**Not in the quick win:** any learning in the director (phase 1+), QwenPU, Qwen, E5.

---

## 6. Long-shot "wow": the world in the weights

**Pitch.** One model file. The QwenPU-style compiled computer runs the director, the guardrails
and all 36 per-character learners as exact RV32 code in the model's own DeltaNet RAM (the
fixed-point programs fit: ≈ 19.6 KB of learner blocks inside 32 KB, estimate). Through an
E5-style readout consumed *before the exit* (E5 §2.3, merged form), the character-voice layers
**feel** the bond, mood and learned lean of whoever is speaking, with no state text in the
prompt. Saving the game means saving the RAM image; loading it on another machine resumes the same
world, bit for bit. Characters practise off-screen inside the model while you sleep (batched
learners, E2), and tell you in the morning what they figured out, which is true because the
table says so.

**Why it's a wow and not a gimmick (if it works):** it would be the first game where the rules,
the memory and the voice are one artefact. The stakes are provably exact (checkable token by
token against `ref.py`, as E1 did), yet the voice can still respond to them.

**What has to be true, in order:**
1. E5 passes on gridworld skills (correct ≫ none; wrong/shuffled don't help; partial transfer to
   held-out mechanics). **Untested.**
2. The readout generalises from Q-values to *social* state fields. **Idea.**
3. A small Qwen with readout + LoRA writes at the game's realism bar. **Unknown; likely the
   blocker.**
4. Merged-form readout circuit work in the 4B layout (E5 §2.3 says to ask first). **Not started.**
5. Signing and inspection of state blocks (E5 §10), since this is an invisible steering
   channel by construction.

Throughput sanity check: 780 trace tokens per learner decision on QwenPU, batched at ~25k tok/s,
gives ≈ 32 decisions/s per 4090 (appendix A2). Fine for a demo and for off-screen practice, but
the director should stay native in any production build.

---

## 7. What research tests would look like

**T1, Director v0 (offline, no humans).** §5 steps 3–4. Pre-register the invariants (ping budget, quiet hours, spacing, and for §1.7: no belief without
a delivery event, no delivery of a `confided` fact). Pass =
100% invariant compliance on fuzzed player-days, plus a report of the current policy's numbers.

**T2, Learners vs baselines (offline).** E4's protocol in the game's situation space: UCB
c = 0.25, win-stay/lose-shift, the current random roll, and (when a GPU is approved) an LLM
text-note baseline with equal tuning effort (review E4-2). Same seeds; Kaplan-Meier for
censored recovery (E4-3). Pass for shipping = beats the random roll; "Dreamputer-specific" claims
only if it also beats win-stay and the text note.

**T3, Playtest (humans, small, consented).** Within-subject: each tester talks to two
characters for a week, one with learned lean + director, one with the current random roll and
schedulers, assignment blinded and counterbalanced. Co-primary: "felt understood" (1–7),
realism (human + Jev), session satisfaction; secondary: voluntary return. Guardrails (§4.3) must
hold. Pre-register; adults only; opt-out any time; delete data on request.

**T4, Readout for social state (GPU; ask first).** E5's protocol with game-state readouts:
train P (+ LoRA) on (state vector, context → reply) pairs labelled by the current pipeline.
Conditions: none / correct / wrong-character / shuffled-fields / state-as-text at equal tokens.
Measure whether replies track state (judge-scored warmth vs bond, gate-honest deflections),
realism vs the current model, and text fidelity (KL on `textcheck`). Pass = correct ≫ none and
≥ state-as-text, with wrong and shuffled not helping. Only after E5 passes on its own bars.

---

## 8. Open questions for the user

1. Is real-time decay intended as pressure to return, or would you take *Pause life* or
   active-days decay? (§4.2)
2. Default unsolicited-ping budget: 3/day across the cast feels right for a slow-burn game.
   Do you want the player to set it at onboarding?
3. Should the "What they've noticed about you" panel be visible by default, or unlocked at a
   trust level (more in-fiction)?
4. Is moving any voice generation off the Venice API on the table? That decides whether §2.4,
   §2.8 and §6 matter for production or only as research.

---

## Appendix: arithmetic behind the cost numbers

All inputs are measured on other branches except where marked *assumption*. GPU price is the
brief's RTX 4090 / L4 range, $0.34–0.59/h; I use $0.59/h (worst case).

- **A1, one learner decision on QwenPU.** 780 trace tokens (E4, ucb_c025 learner tokens). At
  B = 1 fused, 5,078 tok/s (E1) → **0.154 s**. Batched, Triton B = 64, 24,782 useful tok/s (E2)
  → 31.5 ms of GPU share per decision; per-row speed 387 tok/s → **≈ 2.0 s wall latency** per
  decision at B = 64.
- **A2, decisions per GPU.** 24,782 / 780 ≈ **31.8 decisions/s** ≈ 114k/h → $0.59 / 114k ≈
  **$5.2 × 10⁻⁶ per decision**.
- **A3, director per player-day on QwenPU.** *Assumption:* 36 characters × 24 hourly ticks =
  864 decisions/day → 864 × 780 = 674k tokens → 27 GPU-s → **≈ $0.0044 per player-day**
  (≈ $0.13/month). One 4090 would serve ≈ 31.8 × 86,400 / 864 ≈ **3,200 players** at that tick
  rate. Native TS: microseconds per decision on any server; effectively $0.
- **A4, one practice session (E3).** 770,341 trace tokens (median) → 31 GPU-s batched →
  **≈ $0.005**; wall time per row at B = 64 ≈ 770,341 / 387 ≈ **33 min** (asynchronous, so fine
  off-screen).
- **A5, learner state.** 544 B per E4 block × 36 = **19.6 KB** per player.
- **A6, DeltaNet state size** (*assumption:* 128×128 per head, bf16). 4B: 24 DeltaNet layers ×
  32 value heads × 16,384 ≈ 12.6M values ≈ **25 MB**; 0.8B: 18 × 16 × 16,384 ≈ 4.7M ≈ **9.4 MB**.
  This excludes the full-attention KV cache, which grows with history.
- **Not estimated:** the LLM voice call cost (Venice pricing not checked). It dominates every
  design here; the director adds nothing to it natively.
