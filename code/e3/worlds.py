"""E3 hidden-mechanics gridworlds: the spec (dynamics), a seeded generator, and the splits.

This file is the reference for the RV32 firmware (firmware/e3.c): `step()` here and
`env_step()` there must agree exactly; code/e3/verify_ref.py checks that on QwenPU's ref.py.

Cells (canonical codes, also the firmware's):
  0 floor '.'   1 wall '#'   2 lava '~'   3 ice ':'   4 goal 'G'   5 key 'k'   6 door 'D'
  7..10 one-way '^' '>' 'v' '<' (enterable only while moving in that direction)
  11..13 teleporter pairs '1' '2' '3' (each code appears exactly twice)
The start is a floor cell, drawn 'S'. Actions: 0 up, 1 right, 2 down, 3 left.

Rules (hidden from the model under test; it sees only the drawn map):
  - a move into the edge, a wall, a closed door (no key held) or a one-way cell against its
    arrow does nothing (you stay put; the move still costs a step);
  - lava ends the attempt (reward -1), the goal ends it (+1), every move costs -0.01;
  - ice: having entered an ice cell you keep sliding the same way until the next cell would
    block you or you leave the ice (you stop on the first non-ice cell);
  - the key is picked up by stepping on it, and from then on doors are open (floor);
  - stepping on a teleporter moves you to its partner and ends the move.
State = position + NS * has_key.

Run:  python3 -I code/e3/worlds.py --out results/e3/worlds    (writes the splits, deterministic)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

GEN_VERSION = "e3-worlds-v1"

FLOOR, WALL, LAVA, ICE, GOAL, KEY, DOOR = 0, 1, 2, 3, 4, 5, 6
ONEWAY0, TELE0 = 7, 11
NCODES = 14
GLYPH = ".#~:GkD^>v<123"
DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
MOVES = ("up", "right", "down", "left")
TERM = -1
R_STEP, R_GOAL, R_LAVA = -41, 4096, -4096  # Q12
MAXW = MAXH = 10
MECHANICS = ("ice", "oneway", "teleport", "lava", "keydoor")


@dataclass
class World:
    wid: int
    w: int
    h: int
    cells: list[int]  # row-major, len w*h
    start: int
    mechanics: list[str] = field(default_factory=list)
    split: str = ""
    meta: dict = field(default_factory=dict)
    glyphs: str = GLYPH  # drawn symbol per cell code (random_glyphs() gives opaque ones)

    @property
    def ns(self) -> int:
        return self.w * self.h

    def rows(self) -> list[str]:
        out = []
        for y in range(self.h):
            r = "".join(self.glyphs[self.cells[y * self.w + x]] for x in range(self.w))
            if self.start // self.w == y:
                x = self.start % self.w
                r = r[:x] + "S" + r[x + 1:]
            out.append(r)
        return out

    def partner(self, p: int) -> int:
        c = self.cells[p]
        return next(q for q in range(self.ns) if q != p and self.cells[q] == c)

    def to_json(self) -> dict:
        d = {"id": self.wid, "split": self.split, "w": self.w, "h": self.h, "rows": self.rows(),
             "start": [self.start % self.w, self.start // self.w], "mechanics": self.mechanics,
             **self.meta}
        if self.glyphs != GLYPH:
            d["glyphs"] = self.glyphs
        d["sha256"] = world_hash(self)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "World":
        glyphs = d.get("glyphs", GLYPH)
        cells = []
        for r in d["rows"]:
            for ch in r:
                cells.append(FLOOR if ch == "S" else glyphs.index(ch))
        sx, sy = d["start"]
        meta = {k: v for k, v in d.items()
                if k not in ("id", "split", "w", "h", "rows", "start", "mechanics", "sha256",
                             "glyphs")}
        return cls(d["id"], d["w"], d["h"], cells, sy * d["w"] + sx, list(d["mechanics"]),
                   d.get("split", ""), meta, glyphs)


def random_glyphs(w: World, seed_str: str) -> World:
    """The same world drawn with per-world random letters for every mechanic cell (floor '.',
    wall '#', goal 'G' and start 'S' stay), so a model cannot read rules off familiar symbols.
    Dynamics and world_hash are unchanged."""
    rng = random.Random(f"{GEN_VERSION}:glyphs:{seed_str}")
    letters = [c for c in "ABCDEFHIJKLMNOPQRTUVWXYZabcdefghijmnopqrstuwxyz"]
    pick = rng.sample(letters, NCODES - 3)
    g = list(GLYPH)
    for code, ch in zip([c for c in range(NCODES) if c not in (FLOOR, WALL, GOAL)], pick):
        g[code] = ch
    return World(w.wid, w.w, w.h, list(w.cells), w.start, list(w.mechanics), w.split,
                 dict(w.meta), "".join(g))


def world_hash(w: World) -> str:
    b = bytes([w.w, w.h, w.start]) + bytes(w.cells)
    return hashlib.sha256(b).hexdigest()


# ---------- dynamics (the spec) ----------

def step(w: World, s: int, a: int) -> tuple[int, int]:
    """(next state or TERM, reward in Q12). Mirrors env_step() in firmware/e3.c."""
    ns = w.ns
    pos, key = s % ns, s // ns
    x, y = pos % w.w, pos // w.w
    for _ in range(ns):
        nx, ny = x + DX[a], y + DY[a]
        if nx < 0 or nx >= w.w or ny < 0 or ny >= w.h:
            break
        c = w.cells[ny * w.w + nx]
        if c == WALL or (c == DOOR and not key) or (ONEWAY0 <= c < TELE0 and c - ONEWAY0 != a):
            break
        x, y = nx, ny
        if c == LAVA:
            return TERM, R_LAVA
        if c == GOAL:
            return TERM, R_GOAL
        if c == KEY:
            key = 1
        if c >= TELE0:
            p = w.partner(y * w.w + x)
            x, y = p % w.w, p // w.w
            break
        if c != ICE:
            break
    return y * w.w + x + ns * key, R_STEP


def naive_target(w: World, s: int, a: int) -> int:
    """The cell a one-cell move would enter, or -1 at the edge (used by explanations)."""
    pos = s % w.ns
    x, y = pos % w.w + DX[a], pos // w.w + DY[a]
    if x < 0 or x >= w.w or y < 0 or y >= w.h:
        return -1
    return y * w.w + x


def bfs(w: World, stepf=step) -> list[int] | None:
    """Shortest action sequence from the start to the goal under `stepf`, or None."""
    s0 = w.start
    prev: dict[int, tuple[int, int] | None] = {s0: None}
    q = deque([s0])
    while q:
        s = q.popleft()
        for a in range(4):
            ns, r = stepf(w, s, a)
            if ns == TERM:
                if r == R_GOAL:
                    path = [a]
                    link = prev[s]
                    while link is not None:
                        s, pa = link
                        path.append(pa)
                        link = prev[s]
                    return path[::-1]
                continue
            if ns not in prev:
                prev[ns] = (s, a)
                q.append(ns)
    return None


def rollout(w: World, moves: list[int], cap: int = 100) -> tuple[bool, int]:
    """Execute a fixed move list under the true rules: (reached goal, moves used)."""
    s = w.start
    for i, a in enumerate(moves[:cap]):
        s, r = step(w, s, a)
        if s == TERM:
            return r == R_GOAL, i + 1
    return False, min(len(moves), cap)


def neutralize(w: World, mech: str) -> World:
    """The same world with one mechanic's cells turned into floor."""
    codes = {"ice": {ICE}, "oneway": set(range(ONEWAY0, TELE0)), "lava": {LAVA},
             "teleport": set(range(TELE0, NCODES)), "keydoor": {KEY, DOOR}}[mech]
    cells = [FLOOR if c in codes else c for c in w.cells]
    return World(w.wid, w.w, w.h, cells, w.start)


def naive_world(w: World) -> World:
    """How a rule-blind map reader might see it: walls and lava blocked, all else floor
    (the goal kept)."""
    cells = [c if c in (WALL, GOAL) else (WALL if c == LAVA else FLOOR) for c in w.cells]
    return World(w.wid, w.w, w.h, cells, w.start)


# ---------- generator ----------

def _free(w: World, rng: random.Random, avoid: set[int]) -> int:
    cands = [p for p in range(w.ns) if w.cells[p] == FLOOR and p != w.start and p not in avoid]
    return rng.choice(cands) if cands else -1


def _place(w: World, mech: str, rng: random.Random, goal: int) -> bool:
    avoid = {goal}
    if mech == "lava":
        for _ in range(rng.randint(3, 8)):
            p = _free(w, rng, avoid)
            if p < 0:
                return False
            w.cells[p] = LAVA
    elif mech == "ice":
        pw, ph = rng.randint(2, max(2, w.w - 2)), rng.randint(1, 3)
        if rng.random() < 0.5:
            pw, ph = ph, min(pw, w.h - 1)
        x0, y0 = rng.randint(0, w.w - pw), rng.randint(0, w.h - ph)
        n = 0
        for y in range(y0, y0 + ph):
            for x in range(x0, x0 + pw):
                p = y * w.w + x
                if w.cells[p] == FLOOR and p != w.start and p != goal:
                    w.cells[p] = ICE
                    n += 1
        return n >= 2
    elif mech == "oneway":
        for _ in range(rng.randint(2, 4)):
            p = _free(w, rng, avoid)
            if p < 0:
                return False
            w.cells[p] = ONEWAY0 + rng.randrange(4)
    elif mech == "teleport":
        npairs = 1 if rng.random() < 0.75 else 2
        for k in range(npairs):
            p = _free(w, rng, avoid)
            q = _free(w, rng, avoid | {p})
            if p < 0 or q < 0:
                return False
            w.cells[p] = w.cells[q] = TELE0 + k
    elif mech == "keydoor":
        # a wall line between start and goal with one door; the key on the start's side
        sx, sy, gx, gy = w.start % w.w, w.start // w.w, goal % w.w, goal // w.w
        if abs(sx - gx) >= 2 and (rng.random() < 0.5 or abs(sy - gy) < 2):
            c = rng.randint(min(sx, gx) + 1, max(sx, gx) - 1)
            line = [y * w.w + c for y in range(w.h)]
            side = (lambda p: (p % w.w < c) == (sx < c))
        elif abs(sy - gy) >= 2:
            r = rng.randint(min(sy, gy) + 1, max(sy, gy) - 1)
            line = [r * w.w + x for x in range(w.w)]
            side = (lambda p: (p // w.w < r) == (sy < r))
        else:
            return False
        for p in line:
            w.cells[p] = WALL
        w.cells[rng.choice(line)] = DOOR
        cands = [p for p in range(w.ns) if w.cells[p] == FLOOR and p != w.start and side(p)]
        if not cands:
            return False
        w.cells[rng.choice(cands)] = KEY
    return True


def generate(seed_str: str, wid: int, mechanics: list[str] | None = None,
             max_tries: int = 2000) -> World:
    """One valid world, deterministic in seed_str. Valid = solvable under the true rules in
    4..30 moves, and every listed mechanic matters (neutralizing it changes the optimal length
    or solvability)."""
    rng = random.Random(f"{GEN_VERSION}:{seed_str}")
    for tries in range(max_tries):
        k = rng.choice((1, 2, 2, 3))
        mechs: list[str] = list(mechanics) if mechanics else list(rng.sample(MECHANICS, k))
        mechs.sort(key=MECHANICS.index)
        W, H = rng.randint(6, 8), rng.randint(5, 8)
        cells = [WALL if rng.random() < rng.uniform(0.05, 0.18) else FLOOR for _ in range(W * H)]
        floors = [p for p in range(W * H) if cells[p] == FLOOR]
        if len(floors) < 10:
            continue
        start = rng.choice(floors)
        far = [p for p in floors if abs(p % W - start % W) + abs(p // W - start // W) >= (W + H) // 2]
        if not far:
            continue
        goal = rng.choice(far)
        w = World(wid, W, H, cells, start, mechs)
        # keydoor first: its wall line would overwrite the others' cells
        order = sorted(mechs, key=lambda m: m != "keydoor")
        if not all(_place(w, m, rng, goal) for m in order):
            continue
        w.cells[goal] = GOAL
        path = bfs(w)
        if path is None or not 4 <= len(path) <= 30:
            continue
        relevant = {}
        for m in mechs:
            alt = bfs(neutralize(w, m))
            relevant[m] = alt is None or len(alt) != len(path)
        if not all(relevant.values()):
            continue
        npath = bfs(naive_world(w))
        nok, _ = rollout(w, npath) if npath else (False, 0)
        w.meta = {"opt_len": len(path), "opt_moves": "".join("URDL"[a] for a in path),
                  "naive_plan_reaches_goal": nok, "tries": tries + 1, "gen": GEN_VERSION,
                  "seed": seed_str}
        return w
    raise RuntimeError(f"no valid world for {seed_str} in {max_tries} tries")


SPLITS = {"test": (1000, 100), "testb": (1100, 60), "dev": (2000, 60), "train": (10000, 1000)}
# testb: a held-out supplement that forces the mechanics the relevance filter makes rare in
# `test` (one-way in 1100-1129, lava in 1130-1159), each with 0-2 other random mechanics.
FORCED = {"testb": lambda i: "oneway" if i < 30 else "lava"}


def forced_mechanics(name: str, i: int) -> list[str] | None:
    if name not in FORCED:
        return None
    m = FORCED[name](i)
    rng = random.Random(f"{GEN_VERSION}:{name}-extra-{i}")
    others = [x for x in MECHANICS if x != m]
    return [m] + rng.sample(others, rng.choice((0, 1, 1, 2)))


def make_split(name: str) -> list[World]:
    base, n = SPLITS[name]
    out = []
    for i in range(n):
        w = generate(f"{name}-{i}", base + i, forced_mechanics(name, i))
        w.split = name
        out.append(w)
    return out


def load_split(path: str | Path) -> list[World]:
    return [World.from_json(json.loads(l)) for l in Path(path).read_text().splitlines() if l]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e3/worlds")
    ap.add_argument("--splits", default="test,testb,dev,train")
    ap.add_argument("--glyphs", default="plain", choices=("plain", "random"),
                    help="random: same layouts and ids, opaque per-world symbols "
                         "(written as SPLIT.random_glyphs.jsonl)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    manifest = {"gen": GEN_VERSION, "splits": {}}
    for name in args.splits.split(","):
        ws = make_split(name)
        if args.glyphs == "random":
            ws = [random_glyphs(w, f"{name}-{i}") for i, w in enumerate(ws)]
            name = f"{name}.random_glyphs"
        lines = []
        for w in ws:
            d = w.to_json()
            if d["sha256"] in seen:  # identical layout in two places: a leak; refuse
                raise SystemExit(f"duplicate layout {w.wid} == {seen[d['sha256']]}")
            seen[d["sha256"]] = f"{name}:{w.wid}"
            lines.append(json.dumps(d))
        p = out / f"{name}.jsonl"
        p.write_text("\n".join(lines) + "\n")
        mc = {m: sum(m in w.mechanics for w in ws) for m in MECHANICS}
        manifest["splits"][name] = {
            "n": len(ws), "ids": [ws[0].wid, ws[-1].wid],
            "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "mechanic_counts": mc,
            "naive_plan_reaches_goal": sum(w.meta["naive_plan_reaches_goal"] for w in ws),
            "opt_len_median": sorted(w.meta["opt_len"] for w in ws)[len(ws) // 2]}
        print(name, manifest["splits"][name])
    mf = "manifest.json" if args.glyphs == "plain" else "manifest.random_glyphs.json"
    (out / mf).write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
