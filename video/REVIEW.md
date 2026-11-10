# Review: Dreamputer on X (30 s, 1920x1080, 30 fps)

- Built storyline A (one maze, 41 real episodes, the frame rebuilds itself); B (zoom out of one token) and C
  (episode 1 against episode 41) are in STORYLINES.md.
- Data: `scripts/extract.py` builds `code/phase1/learner.c` and a logging copy (`scripts/learner_log.c`,
  stderr only, no RNG calls) natively for lava 12x8, 10 dreams/step, seed 1. It checks: the copy's stdout equals
  the original's; the seed-1 outcome equals `native_results.json["2/10"]` (solved at episode 37, 1,064 real
  steps, final return +0.81); the pinned E1 ELF on `emu.py` prints byte for byte what the native 41-episode
  build prints, and that output ends with the tail logged by the GPU run; the logged moves over episodes 1-41
  sum to the build's 1,157 real steps. Only playback speed is chosen (`scripts/schedule.py`).
- What the run shows (and the film says): episodes 1-33 all end in lava except episode 22, which wanders 200
  steps; episode 34 is the first exit; from episode 37 the greedy path is the 20-step route. The brief expected
  "early episodes long"; in this run they are short because the agent dies fast, so the film shows that instead.
- "891,580 steps" is E1's count of compiled-layer steps (trace tokens), not maze moves (1,157). The on-screen
  line says "steps on the compiled layers", as RESULTS.md does.
- Measured: `check` clean (0 findings). Rendered audio -16.0 LUFS integrated (ffmpeg ebur128; loudnorm reads
  -16.2), true peak -1.4 dBTP, LRA 3.3 LU. The sound was measured, not heard. Music and effects are synthesised
  in `scripts/music.py`, timed from `assets/data/schedule.json`; `scripts/loudness.sh` sets the level.
- Fixed after the first review: red tint for negative values (it painted the whole start area as "danger"; only
  the learned positive values are tinted now); the outcome word flashed for 0.06 s, now a running count
  ("Into the lava: 21×"); holds added after episodes 22 and 34; a blank frame at the end-card cut.
- Weakest shot: 7.9-21.4 s has no headline; the right column carries it, and at phone width the episode
  number and count read but the return chart's labels (28 px) and the source note do not. The dream squares are
  a hint, legible only on episode 3.
- Kept on purpose: 28 px source note and chart ticks (small by request); balanced two-line headlines.
