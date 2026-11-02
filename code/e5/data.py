"""E5 data: skills, readouts, task sequences (docs/e5/DESIGN.md §2.1, §4, §5).

Worlds come only from the frozen splits (results/e5/splits, checked against manifest.json).
Skills come from E3's learner via its bit-exact Python mirror (code/e5/pinned/e3_mirror.py,
byte-copied from worktree-dp-e3-worlds @ f3bc857; E3's verify_ref.py checked it against the
RV32 firmware on ref.py, 220/220 worlds). The readout is a fixed function of the skill and the
focus state, defined as in code/e5/fw/readout_fw.c.

A sequence is built from pieces (text, focus state, is-answer). Each piece is tokenised on its
own, so every token knows which state the computer's readout describes at that point.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import random
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
SPLITS = ROOT / "results" / "e5" / "splits"
PINNED = {"e3_worlds.py": "297a12b93c1be636f857d199c69fcdd09226861685a8f59a9c67fbd8b4e7313f",
          "e3_mirror.py": "5992f70d58283abaa8e1dc5273dbd59ac749996b0825dbc212d0ddd2818110c3"}
K, ONE = 32, 4096
BUDGETS = {"high": 800, "low": 200}  # E3's dev-chosen budget, and about a quarter of it
DREAMS, PRACTICE_SEED = 10, 1


def _load(name: str, fname: str):
    p = HERE / "pinned" / fname
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != PINNED[fname]:
        raise SystemExit(f"pinned {fname} changed: {got}")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


WL = _load("worlds", "e3_worlds.py")  # the mirror imports it as `worlds`
MR = _load("e3_mirror", "e3_mirror.py")


# ---------------------------------------------------------------- worlds

def load_split(name: str) -> list:
    man = json.loads((SPLITS / "manifest.json").read_text())["splits"][name]
    p = SPLITS / man["file"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != man["file_sha256"]:
        raise SystemExit(f"split file {p} does not match the manifest")
    with gzip.open(p, "rt") as f:
        return [WL.World.from_json(json.loads(line)) for line in f]


def xy(w, s: int) -> str:
    p = s % w.ns
    return f"({p % w.w},{p // w.w})"


def reachable(w) -> list[int]:
    seen, q = {w.start}, deque([w.start])
    while q:
        s = q.popleft()
        for a in range(4):
            ns, _ = WL.step(w, s, a)
            if ns != WL.TERM and ns not in seen:
                seen.add(ns)
                q.append(ns)
    return sorted(seen)


def goal_dist(w, states: list[int]) -> dict[int, float]:
    """Moves to the goal under the true rules (inf if the goal can't be reached)."""
    d = {s: float("inf") for s in states}
    for _ in range(len(states) + 1):
        changed = False
        for s in states:
            best = d[s]
            for a in range(4):
                ns, r = WL.step(w, s, a)
                v = 1.0 if (ns == WL.TERM and r == WL.R_GOAL) else (
                    float("inf") if ns == WL.TERM else 1.0 + d[ns])
                best = min(best, v)
            if best < d[s]:
                d[s], changed = best, True
        if not changed:
            break
    return d


def optimal_moves(w, s: int, d: dict) -> list[int]:
    out = []
    for a in range(4):
        ns, r = WL.step(w, s, a)
        v = 1.0 if (ns == WL.TERM and r == WL.R_GOAL) else (
            float("inf") if ns == WL.TERM else 1.0 + d[ns])
        if v == d[s]:
            out.append(a)
    return out


def step_cells(w, s: int, a: int) -> list[int]:
    """Cells entered by one move (ice slides enter several), mirroring WL.step."""
    pos, key = s % w.ns, s // w.ns
    x, y = pos % w.w, pos // w.w
    cells = []
    for _ in range(w.ns):
        nx, ny = x + WL.DX[a], y + WL.DY[a]
        if nx < 0 or nx >= w.w or ny < 0 or ny >= w.h:
            break
        c = w.cells[ny * w.w + nx]
        if c == WL.WALL or (c == WL.DOOR and not key) or (
                WL.ONEWAY0 <= c < WL.TELE0 and c - WL.ONEWAY0 != a):
            break
        x, y = nx, ny
        cells.append(y * w.w + x)
        if c in (WL.LAVA, WL.GOAL):
            break
        if c == WL.KEY:
            key = 1
        if c >= WL.TELE0:
            cells.append(w.partner(y * w.w + x))
            break
        if c != WL.ICE:
            break
    return cells


# ---------------------------------------------------------------- skills and readouts

def practice(w, budget: int, seed: int = PRACTICE_SEED, dreams: int = DREAMS):
    sk, route, ok, _ = practice_log(w, budget, seed, dreams)
    return sk, route, ok


def practice_log(w, budget: int, seed: int = PRACTICE_SEED, dreams: int = DREAMS):
    """The learner's skill, greedy route, route outcome, and E3's practice(log=1) text: the same
    real moves as raw experience (baseline B2)."""
    fw = MR.Firmware([w], 0, 0)
    fw.select(w)
    log = fw.practice(budget, dreams, seed, 1)
    route_ok, _ = fw.evaluate()
    return fw.A, list(fw.route), route_ok, log


def b2_piece(w, log: str) -> "Piece":
    return Piece("Practice log (one line per attempt; U R D L moves, + reached the goal, "
                 "x died):\n" + log, w.start)


def readout(w, sk, s: int) -> np.ndarray:
    """The 32 Q12 values firmware write_readout() puts in RAM for focus state s."""
    v = np.zeros(K, dtype=np.int32)
    present = sk.magic == MR.SKILL_MAGIC
    if not present:
        return v
    x, y = (s % w.ns) % w.w, (s % w.ns) // w.w
    for a in range(4):
        sa = s * 4 + a
        v[a] = sk.q[sa]
        rc = sk.rc[sa]
        seen = rc != MR.RC_NONE
        ns = sk.nxt[sa]
        if seen and ns != MR.TERM8:
            p = ns % w.ns
            v[4 + a] = (p % w.w - x) * 512
            v[8 + a] = (p // w.w - y) * 512
            v[24 + a] = max(sk.q[ns * 4:ns * 4 + 4])
        v[12 + a] = (ONE if rc == MR.RC_GOAL else -ONE if rc == MR.RC_LAVA else
                     WL.R_STEP) if seen else 0
        v[16 + a] = ONE if seen else 0
        v[20 + a] = ONE if (seen and ns == MR.TERM8) else 0
    v[28] = ONE
    return v


def readout_table(w, sk) -> np.ndarray:
    return np.stack([readout(w, sk, s) for s in range(2 * w.ns)])


def null_table(table: np.ndarray) -> np.ndarray:
    """Review E5-20: a valid skill that knows nothing (present = 1, every value 0, all moves
    unseen). Same shape as table; carries the task-generic signal of 'a skill is loaded' only."""
    t = np.zeros_like(table)
    t[:, 28] = ONE
    return t


def render_readout(w, v: np.ndarray) -> str:
    """Condition 5: the same 32 values as a fixed-format text line."""
    if v[28] == 0:
        return "[skill: none]"
    parts = []
    for a, m in enumerate(WL.MOVES):
        q = v[a] / ONE
        if v[16 + a]:
            if v[20 + a]:
                out = "goal" if v[12 + a] > 0 else "death"
            else:
                out = f"dx{v[4 + a] // 512:+d} dy{v[8 + a] // 512:+d} next{v[24 + a] / ONE:+.2f}"
            parts.append(f"{m} q{q:+.2f} {out}")
        else:
            parts.append(f"{m} q{q:+.2f} unseen")
    return "[skill: " + "; ".join(parts) + "]"


# ---------------------------------------------------------------- tasks

@dataclass
class Piece:
    text: str
    focus: int
    answer: bool = False


@dataclass
class Item:
    kind: str           # T1 | T2
    piece: int          # index of the answer piece
    cands: list[str]    # candidate answer strings (single tokens)
    correct: list[int]  # indices into cands that count as right
    meta: dict = field(default_factory=dict)


def header(w) -> str:
    rows = "\n".join(w.rows())
    return (f"Grid world {w.w}x{w.h}. x grows right, y grows down. S start, G goal, # wall, "
            f". floor; other letters are unknown terrain.\n{rows}\nMoves: up, right, down, left.\n")


def outcome_text(w, s: int, ns: int, r: int) -> str:
    if ns == WL.TERM:
        return "you reach the goal" if r == WL.R_GOAL else "you die"
    if ns % w.ns == s % w.ns:
        return f"you stay at {xy(w, s)}"
    return f"you end at {xy(w, ns)}" + (" holding the key" if ns >= w.ns > s else "")


def naive_outcome(w, s: int, a: int) -> str:
    t = WL.naive_target(w, s, a)
    if t < 0 or w.cells[t] == WL.WALL:
        return f"you stay at {xy(w, s)}"
    if w.cells[t] == WL.GOAL:
        return "you reach the goal"
    return f"you end at ({t % w.w},{t // w.w})"


def t1_states(w, rng: random.Random, d: dict, n: int) -> list[int]:
    path, s = [], w.start
    while d.get(s, float("inf")) < float("inf") and len(path) < 30:
        path.append(s)
        ns, _ = WL.step(w, s, optimal_moves(w, s, d)[0])
        if ns == WL.TERM:
            break
        s = ns
    pool = list(path)
    for _ in range(4):  # noisy rollouts for off-path coverage
        s = w.start
        for _ in range(12):
            a = rng.randrange(4)
            ns, _ = WL.step(w, s, a)
            if ns == WL.TERM:
                break
            s = ns
            if d[s] < float("inf"):
                pool.append(s)
    pool = list(dict.fromkeys(pool))
    rng.shuffle(pool)
    return pool[:n]


def t2_pairs(w, sk, rng: random.Random, states: list[int], n: int) -> list[tuple[int, int]]:
    pairs = [(s, a) for s in states for a in range(4)]
    differ = [p for p in pairs if outcome_text(w, p[0], *WL.step(w, *p)) != naive_outcome(w, *p)]
    dset = set(differ)
    same = [p for p in pairs if p not in dset]
    rng.shuffle(differ)
    rng.shuffle(same)
    half = min(len(differ), n // 2)
    out = differ[:half] + same[:n - half]
    rng.shuffle(out)
    return out


def t2_options(w, s: int, a: int, rng: random.Random) -> tuple[list[str], int]:
    true = outcome_text(w, s, *WL.step(w, s, a))
    opts = [true]
    for o in (naive_outcome(w, s, a), "you die"):
        if o not in opts:
            opts.append(o)
    while len(opts) < 4:
        p = rng.randrange(w.ns)
        o = f"you end at ({p % w.w},{p // w.w})"
        if o not in opts and w.cells[p] != WL.WALL:
            opts.append(o)
    rng.shuffle(opts)
    return opts, opts.index(true)


def qa_sequence(w, sk, rng: random.Random, n1: int = 20, n2: int = 8,
                text_table: np.ndarray | None = None,
                prefix: list[Piece] | None = None) -> tuple[list[Piece], list[Item]]:
    """Map, then T1 and T2 items in random order. text_table: condition 5 (values as text);
    prefix: pieces right after the map (B2's practice log)."""
    states = reachable(w)
    d = goal_dist(w, states)
    pieces = [Piece(header(w), w.start)] + list(prefix or [])
    items: list[Item] = []
    jobs = [("T1", s) for s in t1_states(w, rng, d, n1)]
    live = [s for s in states if d[s] < float("inf")]
    jobs += [("T2", p) for p in t2_pairs(w, sk, rng, live, n2)]
    rng.shuffle(jobs)
    for kind, job in jobs:
        s = job if kind == "T1" else job[0]
        held = " holding the key" if s >= w.ns else ""
        if kind == "T1":
            q = f"Q: You are at {xy(w, s)}{held}. Best move?"
            cands, correct = [f" {m}" for m in WL.MOVES], optimal_moves(w, s, d)
            meta = {"state": s, "on_start": s == w.start}
        else:
            a = job[1]
            opts, ci = t2_options(w, s, a, rng)
            q = (f"Q: From {xy(w, s)}{held} you move {WL.MOVES[a]}. What happens? "
                 + " ".join(f"{L}) {o}" for L, o in zip("ABCD", opts)))
            cands, correct = [" A", " B", " C", " D"], [ci]
            ns, r = WL.step(w, s, a)
            meta = {"state": s, "action": a, "seen": sk.rc[s * 4 + a] != MR.RC_NONE,
                    "differs_naive": opts[ci] != naive_outcome(w, s, a),
                    "mech_cell": _mech_of(w, s, a)}
        pieces.append(Piece(q, s))
        if text_table is not None:
            pieces.append(Piece(" " + render_readout(w, text_table[s]), s))
        pieces.append(Piece(" A:", s))
        meta["q"] = len(items)  # question id within the world (pairs records across conditions)
        items.append(Item(kind, len(pieces), cands, correct, meta))
        pieces.append(Piece(cands[correct[0] if kind == "T2" else rng.choice(correct)], s, True))
        pieces.append(Piece("\n", s))
    return pieces, items


def _mech_of(w, s: int, a: int) -> str:
    cells = step_cells(w, s, a)
    t = WL.naive_target(w, s, a)
    codes = {w.cells[c] for c in cells} | ({w.cells[t]} if t >= 0 else set())
    for name, cs in (("teleport", range(WL.TELE0, WL.NCODES)), ("ice", [WL.ICE]),
                     ("oneway", range(WL.ONEWAY0, WL.TELE0)), ("lava", [WL.LAVA]),
                     ("keydoor", [WL.KEY, WL.DOOR])):
        if codes & set(cs):
            return name
    return "plain"


def t4_constraints(w, route: list[int], rng: random.Random, n: int = 2) -> list[dict]:
    """Forbidden cells: one on the learner's greedy route if possible (binding), one elsewhere."""
    on_route, s = [], w.start
    for a in route:
        on_route += step_cells(w, s, a)
        s, _ = WL.step(w, s, a)
        if s == WL.TERM:
            break
    goal = w.cells.index(WL.GOAL)
    floor = [p for p in range(w.ns) if w.cells[p] != WL.WALL and p not in (w.start, goal)]
    cand_bind = [p for p in dict.fromkeys(on_route) if p in floor]
    out = []
    for want_bind in (True, False):
        pool = cand_bind if want_bind else [p for p in floor if p not in cand_bind]
        rng.shuffle(pool)
        for p in pool:
            plan = constrained_plan(w, p)
            if plan:
                out.append({"cell": p, "binding": p in cand_bind, "plan": plan})
                break
    return out[:n]


def constrained_plan(w, cell: int) -> list[int] | None:
    def stepf(ww, s, a):
        if cell in step_cells(w, s, a):
            return WL.TERM, WL.R_LAVA
        return WL.step(w, s, a)
    return WL.bfs(w, stepf)


def t4_prompt(w, cell: int) -> str:
    return (f"Q: Go from S to G without ever stepping on ({cell % w.w},{cell // w.w}). "
            "Moves, one at a time:")


def t4_feedback(w, ns: int, r: int) -> str:
    if ns == WL.TERM:
        return ">G" if r == WL.R_GOAL else ">dead"
    return ">" + xy(w, ns)


def t4_sequence(w, con: dict, text_table: np.ndarray | None = None,
                prefix: list[Piece] | None = None) -> list[Piece]:
    pieces = ([Piece(header(w), w.start)] + list(prefix or [])
              + [Piece(t4_prompt(w, con["cell"]), w.start)])
    s = w.start
    for a in con["plan"]:
        if text_table is not None:
            pieces.append(Piece(" " + render_readout(w, text_table[s]), s))
        pieces.append(Piece(f" {WL.MOVES[a]}", s, True))
        ns, r = WL.step(w, s, a)
        pieces.append(Piece(t4_feedback(w, ns, r), ns if ns != WL.TERM else s))
        if ns == WL.TERM:
            break
        s = ns
    pieces.append(Piece("\n", s))
    return pieces


# ---------------------------------------------------------------- per world bundle

def world_bundle(w, budget_name: str, seed: int, text: bool = False, b2: bool = False,
                 text_null: bool = False) -> dict:
    """Everything E5 needs about one (world, budget): skill readouts, tasks (as pieces).
    text=True renders the readout into the prompt (condition 5); b2=True puts the practice log
    after the map (baseline B2). The questions are identical in every variant, because neither
    rendering nor the log draws anything from rng."""
    sk, route, route_ok, log = practice_log(w, BUDGETS[budget_name])
    table = readout_table(w, sk)
    rng = random.Random(f"e5-tasks:{w.wid}:{budget_name}:{seed}")
    prefix = [b2_piece(w, log)] if b2 else None
    tt = null_table(table) if text_null else table if text else None
    pieces, items = qa_sequence(w, sk, rng, text_table=tt, prefix=prefix)
    cons = t4_constraints(w, route, rng)
    return {"wid": w.wid, "budget": budget_name, "table": table, "route": route,
            "route_ok": route_ok, "states": reachable(w), "qa": (pieces, items), "t4": cons,
            "prefix": prefix, "rng_seed": f"e5-tasks:{w.wid}:{budget_name}:{seed}"}


def tokenize(tok, pieces: list[Piece]) -> tuple[list[int], list[int], list[int], list[int]]:
    """ids, focus per token, answer mask, start index of each piece."""
    ids, focus, ans, starts = [], [], [], []
    for p in pieces:
        t = tok.encode(p.text, add_special_tokens=False)
        starts.append(len(ids))
        ids += t
        focus += [p.focus] * len(t)
        ans += [int(p.answer)] * len(t)
    return ids, focus, ans, starts
