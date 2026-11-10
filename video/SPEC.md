GOAL:    A stranger on X watches a learner go from dying in lava to walking straight to the exit, understands it ran
         inside a language model's weights and matched the reference machine on every step, and opens the reply.
OUTPUT:  HyperFrames, 1920 x 1080, 30 fps
TIME:    30 s x 30 = 900 frames. No grid tempo: the music follows the episodes (scripts/schedule.py drives both).
DATA:    assets/data/run.json from scripts/extract.py: lava maze 12x8, 10 dreams/step, seed 1, episodes 1-41 = the
         E1 ELF. Paths, outcomes, dreamed cells, max-Q per state after each episode, greedy path. Playback speed is
         the only thing chosen (scripts/schedule.py); nothing is invented.
LOOK:    Paper #f5f3ee flat, no texture. Ink #1b1c19 for words, walls, the agent, trails. Lava #a8452e. One accent,
         green #2e6b45: the exit cell, exit outcomes, learned values, the final path, nothing else.
         Inter 700 lines 60 px tracking -1.5%; episode number Inter 900 200 px tabular; labels Inter 400 30 px ink
         65%; source note Inter 400 24 px ink 55%. No shadows, grain, glow, gradients (owner rule).
OBJECTS: The maze: 12x8 cells of 92 px at x=96, y=240 (1104 x 736), 2 px grid lines #dcd8cc; walls ink; lava red;
         start cell marked "S"; exit cell green. Learned values tint each floor cell: green at up to 38% for
         positive max-Q, red at up to 22% for negative. Agent: 34 px ink disc. Current trail 6 px ink 55%; old
         trails 2 px ink 7%. Dreams: 10 ink squares outlined 3 px, 40 px, popping on the cells replayed after
         each real step. Right column x=1300-1824: "Episode" + number, outcome word, a strip of 41 squares
         (30 px, 14 a row), a return-per-episode chart 524 x 210 with a zero line.
MOTION:  The agent moves cell to cell with power2.inOut inside each step; a lava death flashes the cell and
         shrinks the disc over 0.06 s. Text lines in on a 0.15 s blur swap, out 0.12 s, never moving while read.
SHOTS:   0-87      hook: line 1 on screen at frame 0; agent leaves S at 0.4 s, wanders 55 steps into lava (2.9 s).
         87-192    ep 2, then ep 3 slowed: "After every real step it dreams: 10 updates replayed from memory."
                   squares pop on remembered cells. Soft ticks.
         192-504   eps 4-21 accelerate, strip fills red; ep 22 wanders 200 steps (11.9-14.2 s).
         504-576   eps 23-33, still lava; the value tint spreads back from the exit.
         576-636   ep 34: first exit, plays slow; music opens; strip square turns green; curve jumps.
         636-780   eps 35-41 exit; the greedy path (20 steps) draws in green; label "Greedy path: 20 steps, every time".
         640-780   line 2: "891,580 steps on the compiled layers. Every one matched the reference machine."
         780-900   end card: "Dreamputer" / "Did what it learned help the model? Mostly no." /
                   "Paper and code: link in the first reply" / "Built on Qwenputer by Divyansh Agrawal".
         Always under the maze: "Paths replayed from the learner's reference run; the compiled layers matched
         its trace token for token. Lava maze 12×8 · 10 dreams per step · seed 1."
BANNED:  spec.md defaults (dark void, glow, gradients, serif + mono-caps labels, pills, three cards, KPI grid,
         docked logo, everything centred except the end card, text moving while read); no fake paths, no
         invented numbers, no claim that the pixels come from the GPU run.
QA:      0 s line 1 + maze read as a thumbnail; 5 s dream squares visible on remembered cells; 13 s ep 22 trail;
         18 s first exit with green; 23 s greedy path + line 2 legible at phone width; 29 s end card held.
