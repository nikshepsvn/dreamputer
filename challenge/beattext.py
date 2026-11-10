"""Beat text: load the challenge data, rebuild exact prompts, and run T4 episodes.

CPU only. Needs numpy and this repository (the world rules live in code/e5/pinned/e3_worlds.py,
loaded through code/e5/data.py, which checks its SHA-256).

  from beattext import load_worlds, qa_prompt, T4Episode
  for w in load_worlds("A-test-world"):
      for it in w["items"]:
          text = qa_prompt(w, it, channel="text")    # condition 5's exact prompt
          plain = qa_prompt(w, it, channel="none")   # the same prompt with no readout text
"""
from __future__ import annotations

import gzip
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
DATA = HERE / "data"
SPLITS = ("A-test-world", "A-test-mech")
MOVES = ("up", "right", "down", "left")
T4_CAP = 30  # same move cap as code/e5/eval.py

Piece = tuple[str, int]  # (text, focus state whose readout applies to these tokens)


def load_worlds(split: str) -> list[dict]:
    with gzip.open(DATA / f"{split}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def iter_items(split: str) -> Iterator[tuple[dict, dict]]:
    """(world, item) for every T1/T2 item, in evaluation order."""
    for w in load_worlds(split):
        for it in w["items"]:
            yield w, it


def readout(world: dict, state: int) -> list[int]:
    """The 32 Q12 integers (4096 = 1.0) the computer writes for this state."""
    return world["readout_table"][str(state)]


def qa_pieces(world: dict, item: dict, channel: str) -> list[Piece]:
    """The sequence the model saw before this item's answer, as (text, focus) pieces.

    T1/T2 run as one teacher-forced pass per world: earlier questions keep their gold answers in
    the context. channel="text" keeps the readout lines (condition 5); channel="none" drops them,
    which is exactly the token sequence the injection arms read (their readout arrives per token
    through the focus state instead)."""
    if channel not in ("text", "none"):
        raise ValueError(f"channel must be 'text' or 'none', not {channel!r}")
    out = []
    for text, focus, role in world["qa_pieces"][:item["answer_piece"]]:
        if role == "readout" and channel == "none":
            continue
        out.append((text, focus))
    return out


def qa_prompt(world: dict, item: dict, channel: str) -> str:
    return "".join(t for t, _ in qa_pieces(world, item, channel))


def render_readout(world: dict, values: list[int]) -> str:
    """Condition 5's serialisation of one readout (code/e5/data.py render_readout)."""
    import numpy as np
    D = _data()
    return D.render_readout(_world_obj(world), np.asarray(values, dtype=np.int32))


# ---------------------------------------------------------------- T4 environment

_CACHE: dict = {}


def _data():
    """code/e5/data.py, imported once (it checks the pinned world rules' hash)."""
    if "D" not in _CACHE:
        sys.path.insert(0, str(ROOT / "code" / "e5"))
        import data as D  # noqa: E402
        _CACHE["D"] = D
    return _CACHE["D"]


def _world_obj(world: dict):
    """The frozen-split World object (true rules); used only by the environment."""
    key = (world["split"], world["wid"])
    if key not in _CACHE:
        D = _data()
        for w in D.load_split(world["split"]):
            _CACHE[(world["split"], w.wid)] = w
    return _CACHE[key]


@dataclass
class T4Episode:
    """One closed-loop T4 episode, as code/e5/eval.py run_t4 plays it.

    The prompt starts as map + question. Each turn, the model picks a move; the true rules move the
    agent and the feedback (">(x,y)", ">G" or ">dead") is appended. In channel="text" the readout
    line for the current state is appended before every move, as condition 5 saw it. The episode
    ends on the goal, death, stepping on the forbidden cell, or after 30 moves."""
    world: dict
    ep: dict
    channel: str = "none"
    pieces: list[Piece] = field(default_factory=list)
    state: int = -1
    moves: list[str] = field(default_factory=list)
    done: bool = False
    ok: bool = False
    why: str = ""

    def __post_init__(self) -> None:
        w = _world_obj(self.world)
        D = _data()
        self.state = w.start
        self.pieces = [(D.header(w), w.start), (D.t4_prompt(w, self.ep["cell"]), w.start)]

    def readout(self) -> list[int]:
        return readout(self.world, self.state)

    def prompt_pieces(self) -> list[Piece]:
        """Pieces to feed before choosing the next move (adds the readout line in text mode)."""
        if self.channel == "text" and (not self.pieces or self.pieces[-1][0][:8] != " [skill:"):
            self.pieces.append((" " + render_readout(self.world, self.readout()), self.state))
        return list(self.pieces)

    def prompt(self) -> str:
        return "".join(t for t, _ in self.prompt_pieces())

    def step(self, move: str) -> str:
        """Apply one move; returns the feedback text. The move token is ' up' etc."""
        if self.done:
            raise RuntimeError("episode is over")
        self.prompt_pieces()  # make sure the text-mode readout precedes the move
        D = _data()
        w, s, a = _world_obj(self.world), self.state, MOVES.index(move)
        cells = D.step_cells(w, s, a)
        ns, r = D.WL.step(w, s, a)
        fb = D.t4_feedback(w, ns, r)
        self.moves.append(move)
        self.pieces += [(f" {move}", s), (fb, ns if ns != D.WL.TERM else s)]
        if self.ep["cell"] in cells:
            self.done, self.why = True, "forbidden"
        elif ns == D.WL.TERM:
            self.done, self.ok = True, r == D.WL.R_GOAL
            self.why = "goal" if self.ok else "died"
        else:
            self.state = ns
        if not self.done and len(self.moves) >= T4_CAP:
            self.done, self.why = True, "cap"
        return fb


def replay_t4(world: dict, ep: dict, moves: list[str]) -> tuple[bool, str, int]:
    """Score a recorded move list: (ok, why, moves used). Moves after the end are ignored; a list
    that stops early counts as running out of moves."""
    e = T4Episode(world, ep)
    for m in moves:
        if e.done:
            break
        e.step(m)
    return e.ok, e.why or "cap", len(e.moves)
