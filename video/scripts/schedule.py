"""Turn assets/data/run.json into the film's clock: when each episode plays, and at what speed.

Writes assets/data/run.js (window.RUN, read by compositions/maze.html; a script file, so the
page makes no network fetch) and assets/data/schedule.json (read by scripts/music.py, so the
sound lands on the same moments). Every path, outcome and value comes from run.json unchanged;
only the playback speed is chosen here.

Run: python3 -I video/scripts/schedule.py
"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "assets" / "data"
run = json.loads((DATA / "run.json").read_text())
eps = run["episodes"]

# (first episode, last episode, seconds for the whole group). Inside a group, time is split by
# steps with a floor so a 6-step episode is still seen. Episode 3 plays slowly to show the dreams;
# 34 (the first exit) plays slower than its neighbours.
GROUPS = [(1, 1, 2.5), (2, 2, 0.9), (3, 3, 2.6), (4, 6, 1.5), (7, 21, 4.0), (22, 22, 2.3),
          (23, 33, 2.6), (34, 34, 2.6), (35, 41, 1.9)]
START, FLOOR, GAP = 0.4, 0.16, 0.06   # GAP: the beat on the end cell before the next episode
HOLD = {22: 0.3, 34: 0.7}             # longer beats: the 200-step wander, the first exit

t = START
sched = []
for first, last, secs in GROUPS:
    group = eps[first - 1:last]
    total = sum(e["steps"] for e in group)
    raw = [max(FLOOR * total / secs, e["steps"]) for e in group]
    scale = secs / sum(raw)
    for e, r in zip(group, raw):
        d = r * scale
        gap = HOLD.get(e["ep"], GAP)
        sched.append({"ep": e["ep"], "t0": round(t, 4), "t1": round(t + d - gap, 4), "end": round(t + d, 4)})
        t += d

greedy_t0 = round(t + 0.25, 4)
greedy_t1 = round(greedy_t0 + 1.7, 4)

for e in eps:  # episode return in Q12, exactly as the learner sums it (-0.01 a move, +/-1 at the end)
    term = {"exit": 4096, "lava": -4096}.get(e["outcome"])
    e["ret"] = (e["steps"] - 1) * -41 + term if term is not None else e["steps"] * -41

out = dict(run, schedule=sched, greedyT0=greedy_t0, greedyT1=greedy_t1)
(DATA / "run.js").write_text("window.RUN = " + json.dumps(out, separators=(",", ":")) + ";\n")
(DATA / "schedule.json").write_text(json.dumps({
    "episodes": [dict(s, outcome=e["outcome"], steps=e["steps"]) for s, e in zip(sched, eps)],
    "greedyT0": greedy_t0, "greedyT1": greedy_t1}, indent=1))
print(f"episodes end at {t:.2f} s; greedy path {greedy_t0}-{greedy_t1} s")
for s, e in zip(sched, eps):
    print(f"  ep {e['ep']:2d} {s['t0']:6.2f}-{s['end']:6.2f}  {e['outcome']}  ret {e['ret'] / 4096:+.2f}")
