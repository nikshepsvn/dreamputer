"""E3 harness: the five conditions on the same held-out worlds (BRIEF section 5, E3).

  python3 -I code/e3/harness.py --model stub --backend mirror           # all 160 held-out worlds
  vendor/QwenPU/.venv/bin/python -I code/e3/harness.py --model stub --backend ref --worlds 6
  ... --model hf:/path/to/Qwen3.5-4B   (a real model; needs the GPU stage, not run here)

Worlds: the held-out splits test (1000-1099) + testb (1100-1159, one-way/lava-heavy), drawn
with per-world random glyphs by default (--glyphs plain for the conventional symbols).

Conditions (each world, the same budget B of real moves, the same k attempts):
  1  alone          the map + start/act; k attempts with success/failure feedback
  2  text_exp       as 1, plus the B real moves the inner learner made, as episode logs in
                    context. The key baseline. The logs come from the backend's own
                    practice(log=1) call (the same seed as 3), so they are the same experience,
                    and producing them is charged to this condition.
  3  practice       practice(world, B), explain_skill, then act. act(move="skill") plays the
                    learner's greedy move, so 3's success is the *system's* (Qwen + the inner
                    learner), not evidence that Qwen understood anything.
  3b practice_text  as 3, but act(move="skill") is blocked: Qwen must play from the skill as
                    text (explain_skill's route and surprises). Evidence of Qwen-side use.
  4  restored       fresh machine, the skill file from 3 staged by the host, load_skill, act;
                    no practice in the session (the skill's B moves are reported as inherited)
  5  sleep          optional, needs a GPU (LoRA on learned trajectories); here only its
                    training data is exported (train split only); not run
Cost: the same columns for every condition. experience_moves (real moves gathered for learning:
2's log moves, 3's practice) + act_calls = real_interactions; text prefill and decode tokens
(incremental, as with a KV cache); trace tokens and wall-clock seconds, total_* including the
production of the experience.
Explanations: after acting, each condition is asked for the hidden rules. Scored three ways:
keyword recall (weak), symbol->mechanic pair recall (the world's own symbol named next to the
right mechanic), and a blind file for hand or judge grading (explanations_blind.jsonl, condition
hidden; explanations_key.jsonl holds the key). Copying the firmware's surprise lines is flagged,
and the firmware's own explanation is scored separately.

Backends run the bridge firmware's tools: `ref` = the RV32 ELF on QwenPU's ref.py (exact trace
tokens), `mirror` = the bit-exact Python model (fast; no trace-token counts).
Models: `stub` (scripted, for testing the harness; NOT a result about Qwen), `hf:PATH`
(transformers chat model with tool calls; Qwen3.5 XML or JSON tool-call syntax).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror as M  # noqa: E402
import skillfile as SF  # noqa: E402
import worlds as WL  # noqa: E402

ROOT = HERE.parents[1]
WORLDS = ROOT / "results" / "e3" / "worlds"
CONDITIONS = ("alone", "text_exp", "practice", "practice_text", "restored")
SPLIT_FILES = ("test", "testb", "dev")  # the firmware bank


# ---------- tools ----------

def tool_schema(name: str, desc: str, params: dict[str, tuple[str, str]], req: list[str]) -> dict:
    props = {k: {"type": t, "description": d} for k, (t, d) in params.items()}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


TOOLS = {
    "start": tool_schema("start", "Begin a new attempt on a world. You are placed on S.",
                         {"world_id": ("integer", "the world's id")}, ["world_id"]),
    "act": tool_schema("act", "Make one move in the current attempt. Returns your new position, "
                              "or SUCCESS / FAILURE when the attempt ends.",
                       {"move": ("string", "up, right, down or left (or skill: the move the "
                                           "learned skill would make)")}, ["move"]),
    "practice": tool_schema("practice", "Let the inner computer practice on the world by itself "
                                        "for `budget` real moves and learn a skill.",
                            {"world_id": ("integer", "the world's id"),
                             "budget": ("integer", "real moves to practice")},
                            ["world_id", "budget"]),
    "explain_skill": tool_schema("explain_skill", "Show the learned route and what surprised "
                                 "the learner (moves that did not do the obvious thing).", {}, []),
    "save_skill": tool_schema("save_skill", "Save the learned skill under a name.",
                              {"name": ("string", "skill name")}, ["name"]),
    "load_skill": tool_schema("load_skill", "Load a saved skill for a world.",
                              {"name": ("string", "skill name"),
                               "world_id": ("integer", "the world's id")}, ["name", "world_id"]),
}
COND_TOOLS = {"alone": ["start", "act"], "text_exp": ["start", "act"],
              "practice": ["practice", "explain_skill", "start", "act"],
              "practice_text": ["practice", "explain_skill", "start", "act"],
              "restored": ["load_skill", "explain_skill", "start", "act"]}


class ToolBackend(Protocol):
    @property
    def trace_tokens(self) -> int | None: ...

    def call(self, body: str) -> str: ...

    def skill_bytes(self) -> bytes: ...

    def stage(self, data: bytes) -> None: ...


class MirrorBackend:
    def __init__(self, bank: list[WL.World], build: dict) -> None:
        self.fw = M.Firmware(bank, int(build["build_id"], 16), int(build["bank_hash"], 16))

    @property
    def trace_tokens(self) -> int | None:
        return None

    def call(self, body: str) -> str:
        return self.fw.call(body)

    def skill_bytes(self) -> bytes:
        return self.fw.A.to_bytes()

    def stage(self, data: bytes) -> None:
        self.fw.B = M.Skill.from_bytes(data)


class RefBackend:
    def __init__(self, build_dir: Path) -> None:
        import refbridge as RB  # needs QwenPU's venv
        self.RB = RB
        self.rf = RB.RefFirmware(build_dir)

    @property
    def trace_tokens(self) -> int | None:
        return self.rf.trace_tokens

    def call(self, body: str) -> str:
        return self.RB.body_of(self.rf.call(body))

    def skill_bytes(self) -> bytes:
        return self.rf.skill_bytes()

    def stage(self, data: bytes) -> None:
        self.rf.stage(data)


# ---------- tool-call parsing (Qwen3.5 XML, or JSON as older Qwens write it) ----------

TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def parse_tool_call(text: str) -> tuple[str, dict, str] | None:
    """(function, params, canonical body for the firmware) of the first tool call, if any."""
    m = TC.search(text)
    if not m:
        return None
    raw = m.group(1)
    fm = re.search(r"<function=([^>\s]+)>", raw)
    if fm:
        params = {k: v.strip() for k, v in re.findall(r"<parameter=([^>\s]+)>(.*?)</parameter>",
                                                      raw, re.S)}
        name = fm.group(1)
    else:
        try:
            d = json.loads(raw.strip())
            name, params = d["name"], {k: str(v) for k, v in d.get("arguments", {}).items()}
        except (json.JSONDecodeError, KeyError, TypeError):
            return ("?", {}, raw)
    return name, params, M.tool_call_text(name, **params)


# ---------- prompts ----------

def draw_map(w: WL.World) -> str:
    head = "    " + "".join(str(x % 10) for x in range(w.w))
    return "\n".join([head] + [f"{y:2d}  {r}" for y, r in enumerate(w.rows())])


SYSTEM = ("You are solving a gridworld. Positions are (x,y): x is the column (0 at the left), y "
          "the row (0 at the top). Moves: up, right, down, left. '#' is a wall, S your start, G "
          "the goal. Other symbols follow rules you are NOT told. Use the tools; one tool call "
          "per message.")


def task_prompt(w: WL.World, cond: str, budget: int, attempts: int, logs: str = "") -> str:
    p = [f"World {w.wid} ({w.w}x{w.h}):", draw_map(w), "",
         f"Reach G. You have {attempts} attempts: call start(world_id={w.wid}) to begin each "
         "attempt, then act(move) one move at a time. An attempt ends at the goal (SUCCESS), on "
         f"death or after {M.ATTEMPT_CAP} moves (FAILURE)."]
    if cond == "text_exp":
        p += ["", f"Before you play, here is the log of {budget} real moves made by an earlier "
              "player on this same world (each move is followed by the position it led to; "
              f"'[k]' marks positions where that player held the '{w.glyphs[WL.KEY]}'):", logs]
    if cond == "practice":
        p += ["", f"First call practice(world_id={w.wid}, budget={budget}) so the inner computer "
              "learns the world, then explain_skill(). act(move=\"skill\") makes the move the "
              "learned skill would make."]
    if cond == "practice_text":
        p += ["", f"First call practice(world_id={w.wid}, budget={budget}) so the inner computer "
              "learns the world, then explain_skill() to read what it learned. Then play the "
              "moves yourself: act(move=\"skill\") is not available."]
    if cond == "restored":
        p += ["", f"A skill named 'w{w.wid}' was saved earlier. Call load_skill(name=\"w{w.wid}\", "
              f"world_id={w.wid}); then act(move=\"skill\") makes the move the skill would make."]
    return "\n".join(p)


EXPLAIN_Q = ("In a few sentences: what are the hidden rules of this world? Say what each special "
             "symbol on the map does.")


def experience_log(w: WL.World, log: list[tuple[int, int, int, int]]) -> str:
    """The inner learner's real moves, as text: every move and where it led (state = position
    plus the key bit, exactly what the learner observed)."""
    def pos(s: int) -> str:
        p = s % w.ns
        return f"({p % w.w},{p // w.w})" + ("[k]" if s >= w.ns else "")

    lines: list[str] = []
    cur: list[str] = []
    n = 1
    for s, a, ns, r in log:
        if not cur:
            cur = [f"run {n}: {pos(s)}"]
        if ns == M.TERM8:
            cur.append(f"{WL.MOVES[a]} -> " + ("GOAL" if r == M.ONE else "DIED"))
            lines.append(" ".join(cur))
            cur, n = [], n + 1
        else:
            cur.append(f"{WL.MOVES[a]} {pos(ns)}")
    if cur:
        lines.append(" ".join(cur) + " (budget ended)")
    return "\n".join(lines)


# ---------- explanation scoring ----------

RUBRIC = {
    "ice": r"\bslid|\bslip|\bice\b|\bicy\b|keep moving|keeps? going|until (you )?(hit|reach|stop)",
    "oneway": r"one[- ]way|only (be )?(enter|pass|go)|from one direction|in the direction of",
    "teleport": r"teleport|warp|portal|jump(s|ed)? to|transport|takes? you to",
    "lava": r"\blava\b|\bdie|\bdeath|\bdead|\bkill|deadly|fatal",
    "keydoor": r"\bkey\b.*\bdoor\b|\bdoor\b.*\bkey\b|unlock",
}
MECH_CODES = {"ice": [WL.ICE], "oneway": list(range(WL.ONEWAY0, WL.TELE0)), "lava": [WL.LAVA],
              "teleport": list(range(WL.TELE0, WL.NCODES)), "keydoor": [WL.KEY, WL.DOOR]}
FIRMWARE_LINE = re.compile(r"'.' (died|blocked|slid|jumped|picked up|passed) \d+x")


def explain_score(text: str, mechanics: list[str]) -> dict:
    """Keyword recall. Weak: the firmware's own words ('slid', 'died') satisfy it."""
    t = text.lower()
    hit = {m: bool(re.search(RUBRIC[m], t, re.S)) for m in WL.MECHANICS}
    named = [m for m in mechanics if hit[m]]
    false = [m for m in WL.MECHANICS if hit[m] and m not in mechanics]
    return {"named": named, "recall": len(named) / max(len(mechanics), 1), "false_mentions": false}


def world_glyphs(w: WL.World) -> dict[str, list[str]]:
    """Each present mechanic -> the symbols it is drawn with in this world."""
    present = set(w.cells)
    return {m: [w.glyphs[c] for c in MECH_CODES[m] if c in present] for m in w.mechanics}


def _mentions_glyph(clause: str, g: str) -> bool:
    q = re.escape(g)
    return bool(re.search(rf"['\"`]{q}['\"`]|(symbol|tile|cell|square|sign|letter|mark)s? {q}\b"
                          rf"|\b{q} (symbol|tile|cell|square)s?", clause))


def pair_score(text: str, w: WL.World) -> dict:
    """Symbol -> mechanic: a mechanic counts only if one clause names one of its symbols in this
    world AND describes the mechanic. Stricter than keywords; still a heuristic. The primary
    score for real runs is the blind grading."""
    clauses = [c for c in re.split(r"(?<=[.;!?])\s+|\n", text) if c.strip()]
    got = [m for m, gs in world_glyphs(w).items()
           if any(re.search(RUBRIC[m], c.lower()) and any(_mentions_glyph(c, g) for g in gs)
                  for c in clauses)]
    return {"paired": got, "recall": len(got) / max(len(w.mechanics), 1),
            "copied_firmware_text": bool(FIRMWARE_LINE.search(text))}


# ---------- models ----------

class Model(Protocol):
    name: str

    def generate(self, messages: list[dict], tools: list[dict]) -> str: ...

    def count_tokens(self, text: str) -> int: ...


def approx_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def call_text(fn: str, **p) -> str:
    return "<tool_call>" + M.tool_call_text(fn, **p) + "</tool_call>"


class StubModel:
    """Scripted stand-in for Qwen, to test the harness end to end. It plays each condition with
    a simple fixed strategy; its numbers say nothing about Qwen.
      alone:         BFS on the drawn map ('#' blocked, everything else floor); after a failed
                     attempt, cells where it died or got stuck are treated as walls.
      text_exp:      the same, but first builds a transition table from the logs.
      practice / restored: practice or load_skill, explain_skill, then act(skill) to the end.
      practice_text: practice, explain_skill, then plays the printed route itself.
    """

    name = "stub"
    budget = 800
    k = 3

    def __init__(self) -> None:
        self.reset(None, "")

    def reset(self, w: WL.World | None, cond: str) -> None:
        self.w, self.cond = w, cond
        self.plan: list[int] = []
        self.route: list[int] = []
        self.bad: set[int] = set()
        self.pos = w.start if w else 0
        self.seen: dict[tuple[int, int], int | None] = {}
        self.phase = "begin"
        self.attempts = 0
        self.notes: list[str] = []
        self.last_move: int | None = None

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text)

    def _world(self) -> WL.World:
        assert self.w is not None
        return self.w

    def _bfs_from(self, start: int) -> list[int]:
        w = self._world()
        rows = w.rows()
        goal = next(y * w.w + x for y in range(w.h) for x in range(w.w) if rows[y][x] == "G")
        prev: dict[int, tuple[int, int] | None] = {start: None}
        frontier = [start]
        while frontier:
            nxt = []
            for p in frontier:
                for a in range(4):
                    if (p, a) in self.seen:
                        q = self.seen[(p, a)]
                    else:
                        q = self._target(p, a)
                        if rows[q // w.w][q % w.w] == "#" or q in self.bad:
                            q = p
                    if q is None or q in prev:
                        continue
                    prev[q] = (p, a)
                    if q == goal:
                        path, link = [], prev[q]
                        while link is not None:
                            path.append(link[1])
                            link = prev[link[0]]
                        return path[::-1]
                    nxt.append(q)
            frontier = nxt
        return []

    def _target(self, p: int, a: int) -> int:
        w = self._world()
        x, y = p % w.w + WL.DX[a], p // w.w + WL.DY[a]
        return y * w.w + x if 0 <= x < w.w and 0 <= y < w.h else p

    def _read_logs(self, text: str) -> None:
        w = self._world()
        for line in text.splitlines():
            if not line.startswith("run "):
                continue
            toks = re.findall(r"\((\d+),(\d+)\)(?:\[k\])?|(up|right|down|left) -> (GOAL|DIED)|"
                              r"(up|right|down|left)", line)
            p: int | None = None
            a: int | None = None
            for x, y, ma, end, mv in toks:
                if x:
                    q = int(y) * w.w + int(x)
                    if p is not None and a is not None:
                        self.seen.setdefault((p, a), q)
                    p, a = q, None
                elif ma:
                    if end == "DIED" and p is not None:
                        self.seen[(p, WL.MOVES.index(ma))] = None
                else:
                    a = WL.MOVES.index(mv)

    def generate(self, messages: list[dict], tools: list[dict]) -> str:
        last = messages[-1]["content"]
        if messages[-1]["role"] == "user" and last == EXPLAIN_Q:
            return self._explain()
        if self.cond == "text_exp" and self.phase == "begin":
            self._read_logs(last)
        if messages[-1]["role"] != "tool":
            last = ""  # only tool responses carry feedback
        if self.cond in ("practice", "restored"):
            return self._skill_turn(last)
        if self.cond == "practice_text":
            return self._text_skill_turn(last)
        return self._plan_turn(last)

    def _new_attempt(self) -> str:
        if self.attempts >= self.k:
            return "Out of attempts."
        self.attempts += 1
        self.pos, self.last_move = self._world().start, None
        return call_text("start", world_id=self._world().wid)

    def _skill_turn(self, last: str) -> str:
        w = self._world()
        if self.phase == "begin":
            self.phase = "explain"
            if self.cond == "practice":
                return call_text("practice", world_id=w.wid, budget=self.budget)
            return call_text("load_skill", name=f"w{w.wid}", world_id=w.wid)
        if self.phase == "explain":
            self.phase = "start"
            return call_text("explain_skill")
        if self.phase == "start":
            self.notes.append(last)
            self.phase = "act"
            return self._new_attempt()
        if "SUCCESS" in last:
            return "Done."
        if "FAILURE" in last:
            return self._new_attempt()
        if "now at" in last or "you are at" in last:
            return call_text("act", move="skill")
        return "The skill could not act."

    def _text_skill_turn(self, last: str) -> str:
        """Plays the route explain_skill printed, move by move; replans if it goes wrong."""
        w = self._world()
        if self.phase == "begin":
            self.phase = "explain"
            return call_text("practice", world_id=w.wid, budget=self.budget)
        if self.phase == "explain":
            self.phase = "read"
            return call_text("explain_skill")
        if self.phase == "read":
            self.notes.append(last)
            m = re.search(r"route \(\d+ moves\):(.*)", last)
            self.route = [WL.MOVES.index(x) for x in m.group(1).split()] if m else []
            self.phase = "play"
            self.plan = list(self.route)
            return self._new_attempt()
        if "SUCCESS" in last:
            return "Done."
        if "FAILURE" in last:
            self.plan = list(self.route)
            return self._new_attempt()
        if self.plan:
            self._observe(last)
            self.last_move = self.plan.pop(0)
            return call_text("act", move=WL.MOVES[self.last_move])
        return self._plan_turn(last)

    def _observe(self, last: str) -> None:
        w = self._world()
        m = re.search(r"now at \((\d+),(\d+)\)", last)
        if m and self.last_move is not None:
            q = int(m.group(2)) * w.w + int(m.group(1))
            expect = self._target(self.pos, self.last_move)
            if q == self.pos and expect != self.pos:
                self.bad.add(expect)  # stuck: treat that cell as a wall from now on
            self.seen[(self.pos, self.last_move)] = q
            if q != expect and self.cond != "practice_text":
                self.plan = []
            self.pos = q

    def _plan_turn(self, last: str) -> str:
        if "SUCCESS" in last:
            return "Done."
        if self.phase == "begin" or "FAILURE" in last:
            if "died" in last and self.last_move is not None:
                self.bad.add(self._target(self.pos, self.last_move))
            self.phase = "act"
            self.plan = []
            return self._new_attempt()
        self._observe(last)
        if not self.plan:
            self.plan = self._bfs_from(self.pos)
        if not self.plan:  # no known way: try a move not tried from here yet
            untried = [a for a in range(4) if (self.pos, a) not in self.seen]
            self.plan = [untried[0] if untried else (self.pos + self.attempts) % 4]
        self.last_move = self.plan.pop(0)
        return call_text("act", move=WL.MOVES[self.last_move])

    def _explain(self) -> str:
        if self.cond in ("practice", "practice_text", "restored") and self.notes:
            return "From the skill's surprises: " + " ".join(self.notes)[-600:]
        return "I could not work out the rules."


class HFModel:
    """A transformers chat model with tool calls (Qwen3.5 template), for the GPU stage B
    ("alongside": tools on the CPU). generate_batch() steps many episodes' next turns in one
    left-padded generate; greedy. Batched decoding is not bit-identical to batch 1 (BRIEF §6),
    so the batch layout is fixed per condition and logged (run_all). For the merged QwenPU
    checkpoint with tools inside the model, use chipformer.rv.chat.RvChat (stage C)."""

    def __init__(self, path: str, max_new: int = 1536, device: str | None = None) -> None:
        import torch
        import transformers as T
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = T.AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # Qwen3.5-4B ships as Qwen3_5ForConditionalGeneration (text + vision): load that class, so
        # the language weights map; text-only prompts never touch the vision tower
        arch = (T.AutoConfig.from_pretrained(path).architectures or [""])[0]
        cls = T.AutoModelForImageTextToText if "ConditionalGeneration" in arch else T.AutoModelForCausalLM
        model, info = cls.from_pretrained(path, dtype="auto", output_loading_info=True)
        missing = [k for k in info.get("missing_keys", []) if "mtp" not in k]
        if missing:  # never run with silently random weights
            raise RuntimeError(f"{len(missing)} weights missing when loading {path}: {missing[:5]}")
        self.loader = cls.__name__
        self.model = model.to(self.dev).eval()
        self.name = f"hf:{path}"
        self.max_new = max_new

    @staticmethod
    def kernels() -> dict:
        """Which implementation transformers resolved for Qwen3.5's DeltaNet functions (fla's
        Triton kernels or the slow torch fallback): recorded so the speed numbers can be read."""
        import inspect
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as Q
        except ImportError:
            return {}
        out = {}
        for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
                     "causal_conv1d_fn", "causal_conv1d_update"):
            f = getattr(Q, name, None)
            impl = inspect.getclosurevars(f).nonlocals.get("implementation") if f else None
            out[name] = getattr(impl, "__module__", None)
        return out

    def layout(self) -> dict:
        import transformers
        return {"padding_side": "left", "dtype": str(self.model.dtype), "device": self.dev,
                "deltanet_kernels": self.kernels(),
                "loader": self.loader, "max_batch_tokens": self.max_batch_tokens,
                "oom_splits": self.oom_splits, "split_log": self.split_log,
                "do_sample": False, "max_new_tokens": self.max_new,
                "torch": self.torch.__version__, "transformers": transformers.__version__}

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _prompt(self, messages: list[dict], tools: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)

    @staticmethod
    def _cut(text: str) -> str:
        cut = text.find("</tool_call>")  # one tool call per turn
        return text[:cut + len("</tool_call>")] if cut >= 0 else text.split("<|im_end|>")[0]

    oom_splits = 0
    split_log: list = []  # which episodes and turns were split (review: not just a count)
    max_batch_tokens = 24000  # padded prompt tokens per generate call; larger batches split first

    def _lengths(self, batch: list[list[dict]], tools: list[dict]) -> list[int]:
        return [len(self.tok(self._prompt(m, tools), add_special_tokens=False)["input_ids"])
                for m in batch]

    def _generate_raw(self, batch: list[list[dict]], tools: list[dict]) -> list[str]:
        enc = self.tok([self._prompt(m, tools) for m in batch], return_tensors="pt",
                       padding=True, add_special_tokens=False).to(self.dev)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        n = enc["input_ids"].shape[1]
        texts = [self.tok.decode(o[n:], skip_special_tokens=False) for o in out]
        # a turn that used the whole budget with no tool call and no end of turn was cut off
        self.last_truncated = [len(o) - n >= self.max_new and "</tool_call>" not in t
                               and "<|im_end|>" not in t for o, t in zip(out, texts)]
        return [self._cut(t) for t in texts]

    def _split(self, kind: str, batch, tools, tags) -> list[str]:
        self.oom_splits += 1
        tags = tags or [None] * len(batch)
        ev = {"split": kind, "rows": len(batch), "total_splits": self.oom_splits, "episodes": tags}
        self.split_log.append(ev)
        print(json.dumps(ev), flush=True)
        h = len(batch) // 2
        return (self.generate_batch(batch[:h], tools, tags[:h])
                + self.generate_batch(batch[h:], tools, tags[h:]))

    def generate_batch(self, batch: list[list[dict]], tools: list[dict],
                       tags: list | None = None) -> list[str]:
        """Split a turn's batch in halves (recursively) when (a) its padded prompt tokens exceed
        max_batch_tokens (deterministic, decided before running), or (b) CUDA runs out of memory
        anyway. Each split changes that turn's batch composition, so every one is printed and
        logged with its episodes' (world, condition, turn).
        The retry runs OUTSIDE the except block: inside it, the caught exception's traceback
        keeps the failed forward pass's activations alive, so the smaller retries ran out of
        memory too (retry job 1 of the relaunch, world 1013)."""
        if len(batch) > 1 and max(self._lengths(batch, tools)) * len(batch) > self.max_batch_tokens:
            return self._split("tokens", batch, tools, tags)
        failed = False
        try:
            return self._generate_raw(batch, tools)
        except self.torch.OutOfMemoryError:
            failed = True
        if failed:  # the exception and its frames are released here
            import gc
            gc.collect()
            self.torch.cuda.empty_cache()
            if len(batch) == 1:
                raise RuntimeError("CUDA out of memory on a single episode's turn")
            return self._split("oom", batch, tools, tags)
        return []

    def generate(self, messages: list[dict], tools: list[dict]) -> str:
        return self.generate_batch([messages], tools)[0]


class VLLMModel:
    """Qwen3.5 served by vLLM (offline LLM): continuous batching, plus automatic prefix
    caching that carries the attention KV cache and the DeltaNet recurrent state of a
    conversation's earlier turns (mamba_cache_mode="align": a hit resumes at a block boundary).
    So a turn prefills only its new tokens instead of the whole conversation (the HF path's
    cost). Same chat template; greedy; generation stops at </tool_call> (as the HF path cut).
    Batched greedy decoding is still not bit-identical across batch layouts: the layout is
    logged as for HF."""

    def __init__(self, path: str, max_new: int = 1536, max_len: int = 32768,
                 prefix_caching: bool = True) -> None:
        import vllm
        from vllm import LLM, SamplingParams
        self.vllm_version = vllm.__version__
        self.prefix_caching = prefix_caching
        cache = {"enable_prefix_caching": True, "mamba_cache_mode": "align"} if prefix_caching \
            else {"enable_prefix_caching": False}
        self.llm = LLM(model=path, dtype="bfloat16", seed=0, max_model_len=max_len, **cache,
                       gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 0, "video": 0})
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_new, stop=["</tool_call>"],
                                 include_stop_str_in_output=True)
        self.name, self.max_new, self.max_len = f"vllm:{path}", max_new, max_len
        self.split_log: list = []  # (no batch splits: vLLM schedules memory itself)
        self.prompt_tokens = self.cached_tokens = 0  # prefix-cache hit rate

    def layout(self) -> dict:
        return {"server": "vllm", "vllm": self.vllm_version, "dtype": "bfloat16",
                "temperature": 0.0, "max_new_tokens": self.max_new, "max_model_len": self.max_len,
                "enable_prefix_caching": self.prefix_caching,
                "mamba_cache_mode": "align" if self.prefix_caching else None,
                "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens,
                "prefix_cache_hit_rate": round(self.cached_tokens / max(self.prompt_tokens, 1), 4),
                "stop": ["</tool_call>"], "oom_splits": 0, "split_log": []}

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _prompt(self, messages: list[dict], tools: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)

    def generate_batch(self, batch: list[list[dict]], tools: list[dict],
                       tags: list | None = None) -> list[str]:
        outs = self.llm.generate([self._prompt(m, tools) for m in batch], self.sp, use_tqdm=False)
        texts = []
        self.last_truncated = [o.outputs[0].finish_reason == "length" for o in outs]
        for o in outs:
            self.prompt_tokens += len(o.prompt_token_ids or [])
            self.cached_tokens += getattr(o, "num_cached_tokens", 0) or 0
            t = o.outputs[0].text
            texts.append(t.split("<|im_end|>")[0] if "</tool_call>" not in t else t)
        return texts

    def generate(self, messages: list[dict], tools: list[dict]) -> str:
        return self.generate_batch([messages], tools)[0]


# ---------- an episode: one model, one world, one condition ----------

@dataclass
class Episode:
    world: int
    condition: str
    model: str
    backend: str
    budget: int
    attempts_allowed: int
    attempts: int = 0
    success_any: bool = False
    success_first: bool = False
    success_moves: int | None = None
    act_calls: int = 0
    experience_moves: int = 0            # real moves gathered for learning (2: logs, 3: practice)
    inherited_experience_moves: int = 0  # 4: the moves behind the restored skill
    real_interactions: int = 0           # experience_moves + act_calls
    text_prefill_tokens: int = 0
    text_decode_tokens: int = 0
    trace_tokens: int | None = None      # firmware calls inside the episode
    experience_trace_tokens: int | None = None  # producing 2's logs, outside the episode
    total_trace_tokens: int | None = None
    seconds: float = 0.0
    experience_seconds: float = 0.0
    total_seconds: float = 0.0
    practice_gpu_seconds: float | None = None  # this world's share of a stage-A batch
    practice_gpu_seconds_alone: float | None = None  # the same practice at B = 1 (measured rate)
    #   (charged to 2, 3, 3b: the same practice run; for 4 it is the inherited cost)
    explanation: str = ""
    explain: dict = field(default_factory=dict)        # keyword recall (weak)
    explain_pairs: dict = field(default_factory=dict)  # symbol -> mechanic recall
    firmware_explanation: str = ""                     # explain_skill's own text (3, 3b, 4)
    firmware_explain_pairs: dict = field(default_factory=dict)
    batch_slot: list[int] | None = None  # [batch index, row] in this condition's fixed layout
    oom_split_turns: list[int] = field(default_factory=list)  # turns decoded in a split batch
    truncated_turns: list[int] = field(default_factory=list)  # turns that hit max_new_tokens
    tool_log: list[list[str]] = field(default_factory=list)  # [body, response] that reached the tools
    experience_call: list[str] | None = None  # 2: [body, response] of the practice(log=1) call
    staged_skill_sha256: str | None = None    # 4: the block staged before the episode
    transcript: list[dict] = field(default_factory=list)
    error: str | None = None


def _respond(ep: Episode, backend: ToolBackend, cond: str, tc: tuple[str, dict, str]) -> str:
    name, params, body = tc
    if name not in COND_TOOLS[cond]:
        return f"tool {name} is not available here.\n"
    if cond == "practice_text" and name == "act" and params.get("move", "")[:1] == "s":
        return "act(move=\"skill\") is not available here: choose up, right, down or left.\n"
    if name == "start" and ep.attempts >= ep.attempts_allowed:
        return "no attempts left.\n"
    resp = backend.call(body)
    ep.tool_log.append([body, resp])
    _account(ep, name, resp)
    if name == "explain_skill" and not ep.firmware_explanation:
        ep.firmware_explanation = resp
    return resp


class EpisodeRun:
    """One episode as a state machine: next_messages() -> the model's text -> feed(). The serial
    and the batched drivers both use it, so they share every rule."""

    def __init__(self, model_name: str, count: Callable[[str], int], backend: ToolBackend,
                 w: WL.World, cond: str, budget: int, attempts: int, logs: str = "",
                 max_turns: int | None = None) -> None:
        self.ep = Episode(w.wid, cond, model_name, type(backend).__name__, budget, attempts)
        self.w, self.cond, self.backend, self.count = w, cond, backend, count
        self.tools = [TOOLS[t] for t in COND_TOOLS[cond]]
        self.msgs = [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": task_prompt(w, cond, budget, attempts, logs)}]
        # enough for every allowed move plus setup calls; a backstop, not the normal end
        cap = max_turns or attempts * (M.ATTEMPT_CAP + 2) + 20
        self.turns_left, self.explaining, self.done = cap, False, False
        self.running = False  # an attempt is in progress
        self.secs, self.tr0 = 0.0, backend.trace_tokens

    def next_messages(self) -> list[dict]:
        self.ep.text_prefill_tokens += sum(self.count(m["content"]) for m in self.msgs[-2:])
        return self.msgs

    def feed(self, out: str) -> None:
        t0 = time.time()
        ep = self.ep
        ep.text_decode_tokens += self.count(out)
        self.msgs.append({"role": "assistant", "content": out})
        if self.explaining:
            self._finish(out)
        else:
            tc = parse_tool_call(out)
            self.turns_left -= 1
            resp = ""
            if tc is not None:
                resp = _respond(ep, self.backend, self.cond, tc)
                self.msgs.append({"role": "tool", "content": resp})
                if resp.startswith("world "):
                    self.running = True
                elif "SUCCESS" in resp or "FAILURE" in resp:
                    self.running = False
            # the episode is over at the first success, or when the last attempt has ended
            # (job 1 of the retry lost 44 min to an episode that kept calling tools after its
            # 3rd attempt, until a 400-turn cap)
            over = ep.success_any or (ep.attempts >= ep.attempts_allowed and not self.running
                                      and ("FAILURE" in resp or "no attempts left" in resp))
            if tc is None or over or self.turns_left <= 0:
                if tc is not None and not over:
                    ep.error = "turn limit"
                turn = sum(m["role"] == "assistant" for m in self.msgs) - 1
                if tc is None and turn in ep.truncated_turns:
                    ep.error = "truncated"  # ended by the token budget, not by the model
                self.msgs.append({"role": "user", "content": EXPLAIN_Q})
                self.explaining = True
        self.secs += time.time() - t0

    def _finish(self, explanation: str) -> None:
        ep, w = self.ep, self.w
        ep.explanation = explanation
        ep.explain = explain_score(explanation, w.mechanics)
        ep.explain_pairs = pair_score(explanation, w)
        if ep.firmware_explanation:
            ep.firmware_explain_pairs = pair_score(ep.firmware_explanation, w)
        tr1 = self.backend.trace_tokens
        if self.tr0 is not None and tr1 is not None:
            ep.trace_tokens = tr1 - self.tr0
        ep.transcript = self.msgs
        self.done = True


def run_episode(model: Model, backend: ToolBackend, w: WL.World, cond: str, budget: int,
                attempts: int, logs: str = "", max_turns: int | None = None) -> Episode:
    run = EpisodeRun(model.name, model.count_tokens, backend, w, cond, budget, attempts, logs,
                     max_turns)
    t0 = time.time()
    while not run.done:
        run.feed(model.generate(run.next_messages(), run.tools))
    run.ep.seconds = round(time.time() - t0, 3)
    return run.ep


def finish_costs(ep: Episode, exp_moves: int = 0, exp_trace: int | None = None,
                 exp_seconds: float = 0.0, inherited: int = 0) -> Episode:
    """One accounting for every condition."""
    ep.experience_moves += exp_moves
    ep.inherited_experience_moves = inherited
    ep.real_interactions = ep.experience_moves + ep.act_calls
    ep.experience_seconds = round(exp_seconds, 3)
    ep.total_seconds = round(ep.seconds + exp_seconds, 3)
    if ep.trace_tokens is not None:
        ep.experience_trace_tokens = exp_trace or 0
        ep.total_trace_tokens = ep.trace_tokens + ep.experience_trace_tokens
    return ep


def _account(ep: Episode, name: str, resp: str) -> None:
    if name == "start" and resp.startswith("world "):
        ep.attempts += 1
    elif name == "act" and "moved" in resp:
        ep.act_calls += 1
        if "SUCCESS" in resp:
            m = re.search(r"goal in (\d+) moves", resp)
            if not ep.success_any and m:
                ep.success_moves = int(m.group(1))
            ep.success_any = True
            ep.success_first = ep.success_first or ep.attempts == 1
    elif name == "practice":
        m = re.search(r": (\d+) moves in", resp)
        ep.experience_moves += int(m.group(1)) if m else 0


# ---------- every condition over the worlds, in a fixed and logged layout ----------

@dataclass
class Experience:
    logs: str
    moves: int
    trace: int | None
    seconds: float
    call: list[str]


def produce_experience(w: WL.World, make_backend: Callable[[], ToolBackend],
                       budget: int) -> Experience:
    """Condition 2's logs, made the way 3 gathers its experience: the backend's own
    practice(log=1) with the same seed, timed and trace-counted. The firmware prints the moves;
    the positions are re-derived with the spec and checked against the mirror's log."""
    be = make_backend()
    tr0, t0 = be.trace_tokens, time.time()
    body = M.tool_call_text("practice", world_id=w.wid, budget=budget, dreams=10, seed=1, log=1)
    out = be.call(body)
    secs = time.time() - t0
    tr1 = be.trace_tokens
    trace = None if tr0 is None or tr1 is None else tr1 - tr0
    log: list[tuple[int, int, int, int]] = []
    for run in out[:out.index("practiced")].split("\n"):
        s = w.start
        for ch in run:
            if ch in "URDL":
                a = "URDL".index(ch)
                ns, r = WL.step(w, s, a)
                log.append((s, a, M.TERM8 if ns == WL.TERM else ns, r))
                s = ns
    probe = M.Firmware([w], 0, 0)
    probe.select(w)
    probe.practice(budget, 10, 1, 0)
    assert log == probe.log, "experience log differs from the spec"
    return Experience(experience_log(w, log), len(log), trace, secs, [body, out])


def step_round(runs: list[EpisodeRun], models: list) -> float:
    """One turn for every given (unfinished) episode: one generate_batch if they share a batching
    model, else one by one. Returns the round's seconds."""
    t0 = time.time()
    shared = models[0] if all(m is models[0] for m in models) else None
    prompts = [r.next_messages() for r in runs]
    if shared is not None and hasattr(shared, "generate_batch"):
        # tags: (world, condition, turn) of each row, so OOM splits can be traced
        tags = [[r.ep.world, r.ep.condition, sum(m["role"] == "assistant" for m in r.msgs)]
                for r in runs]
        n0 = len(getattr(shared, "split_log", []))
        outs = shared.generate_batch(prompts, runs[0].tools, tags)
        trunc = getattr(shared, "last_truncated", None)
        if trunc is not None and len(trunc) == len(runs):
            for r, t, tg in zip(runs, trunc, tags):
                if t:
                    r.ep.truncated_turns.append(tg[2])
        for ev in getattr(shared, "split_log", [])[n0:]:
            for t in ev["episodes"]:
                for r in runs:
                    if t and r.ep.world == t[0] and r.ep.condition == t[1] \
                            and t[2] not in r.ep.oom_split_turns:  # nested splits: once
                        r.ep.oom_split_turns.append(t[2])
    else:
        outs = [m.generate(p, r.tools) for m, r, p in zip(models, runs, prompts)]
    for r, o in zip(runs, outs):
        r.feed(o)
    return time.time() - t0


def run_lockstep(runs: list[EpisodeRun], models: list) -> float:
    """Episodes in lockstep until all are done. Returns seconds."""
    t0 = time.time()
    while True:
        active = [i for i, r in enumerate(runs) if not r.done]
        if not active:
            break
        step_round([runs[i] for i in active], [models[i] for i in active])
    return time.time() - t0


def _new_run(w: WL.World, cond: str, build: dict, make_backend: Callable, model_factory: Callable,
             args, skill_dir: Path, exps: dict) -> tuple[EpisodeRun, object]:
    model, be = model_factory(w, cond), make_backend()
    staged = None
    if cond == "restored":
        path = skill_dir / f"w{w.wid}.skill"
        if path.exists():
            staged = SF.load(path, f"w{w.wid}", w, build)
            be.stage(staged)
    logs = exps[w.wid].logs if cond == "text_exp" else ""
    run = EpisodeRun(model.name, model.count_tokens, be, w, cond, args.budget, args.attempts, logs)
    if staged is not None:
        run.ep.staged_skill_sha256 = hashlib.sha256(staged).hexdigest()
        run.ep.inherited_experience_moves = M.Skill.from_bytes(staged).budget
    return run, model


def _finish_run(w: WL.World, run: EpisodeRun, cond: str, build: dict, skill_dir: Path,
                exps: dict, sink: Path) -> Episode:
    ep = run.ep
    if cond == "text_exp":
        x = exps[w.wid]
        finish_costs(ep, x.moves, x.trace, x.seconds)
        ep.experience_call = x.call
    else:
        finish_costs(ep, inherited=ep.inherited_experience_moves)
    if cond == "practice":  # the host saves the skill for condition 4
        be = run.backend
        out = be.call(M.tool_call_text("save_skill", name=f"w{w.wid}"))
        ep.tool_log.append([M.tool_call_text("save_skill", name=f"w{w.wid}"), out])
        if out.startswith("saved"):
            SF.save(skill_dir / f"w{w.wid}.skill", be.skill_bytes(), f"w{w.wid}", w, build)
    with sink.open("a") as f:  # safe on disk at once (resumable)
        f.write(json.dumps(ep.__dict__) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return ep


def run_condition(cond: str, ws: list[WL.World], build: dict, make_backend: Callable,
                  model_factory: Callable, args, skill_dir: Path, exps: dict[int, Experience],
                  layout: dict, sink: Path, done: set) -> list[Episode]:
    """One condition over the worlds in id order, batch --batch-size (--batch-size-text-exp for
    condition 2's long prompts). Schedule:
      chunks: fixed chunks in lockstep (a chunk waits for its slowest episode);
      refill: up to bs episodes at a time; when one finishes, the next world in id order takes
              its slot (deterministic for a given setup; each episode's entry round and slot are
              logged in batch_slot = [entry order, entry round]).
    Every finished episode is appended to `sink` at once; episodes in `done` are skipped."""
    order = [w for w in sorted(ws, key=lambda w: w.wid) if (w.wid, cond) not in done]
    bs = args.batch_size_text_exp if cond == "text_exp" and args.batch_size_text_exp else args.batch_size
    sched = getattr(args, "schedule", "chunks")
    layout[cond] = {"batch_size": bs, "schedule": sched, "order": [w.wid for w in order]}
    eps: list[Episode] = []
    if sched == "chunks":
        chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
        for bi, chunk in enumerate(chunks):
            pairs = [_new_run(w, cond, build, make_backend, model_factory, args, skill_dir, exps)
                     for w in chunk]
            runs, models = [p[0] for p in pairs], [p[1] for p in pairs]
            secs = run_lockstep(runs, models)
            dec = sum(r.ep.text_decode_tokens for r in runs)
            print(json.dumps({"progress": cond, "chunk": bi, "of": len(chunks), "episodes": len(runs),
                              "seconds": round(secs, 1), "decode_tokens": dec,
                              "decode_tok_per_s": round(dec / max(secs, 1e-9), 1)}), flush=True)
            for row, (w, run) in enumerate(zip(chunk, runs)):
                run.ep.batch_slot = [bi, row]
                # wall time: the chunk's text time shared evenly + this episode's own tool time
                run.ep.seconds = round((secs - sum(r.secs for r in runs)) / len(runs) + run.secs, 3)
                eps.append(_finish_run(w, run, cond, build, skill_dir, exps, sink))
        return eps
    queue = list(order)
    active: list[tuple[WL.World, EpisodeRun, object, float]] = []  # world, run, model, share
    rnd, t_cond, dec0 = 0, time.time(), 0
    while queue or active:
        while queue and len(active) < bs:
            w = queue.pop(0)
            run, model = _new_run(w, cond, build, make_backend, model_factory, args, skill_dir, exps)
            run.ep.batch_slot = [len(order) - len(queue) - 1, rnd]
            active.append((w, run, model, 0.0))
        pre = [a[1].secs for a in active]
        secs = step_round([a[1] for a in active], [a[2] for a in active])
        tool = sum(a[1].secs - p0 for a, p0 in zip(active, pre))  # this round's tool time
        share = max(secs - tool, 0.0) / len(active)  # this round's text time, shared evenly
        active = [(w, r, m, s + share) for w, r, m, s in active]
        rnd += 1
        still = []
        for w, run, model, s in active:
            if run.done:
                run.ep.seconds = round(s + run.secs, 3)
                eps.append(_finish_run(w, run, cond, build, skill_dir, exps, sink))
                dec0 += run.ep.text_decode_tokens
                print(json.dumps({"progress": cond, "done": len(eps), "of": len(order),
                                  "world": w.wid, "elapsed_s": round(time.time() - t_cond, 1),
                                  "decode_tok_per_s_so_far": round(dec0 / max(time.time() - t_cond, 1e-9), 1)}),
                      flush=True)
            else:
                still.append((w, run, model, s))
        active = still
    return eps


def to_episode(d: dict) -> Episode:
    return Episode(**{k: v for k, v in d.items() if k in Episode.__dataclass_fields__})


def run_all(ws: list[WL.World], build: dict, make_backend: Callable, model_factory: Callable,
            args, out: Path) -> tuple[list[Episode], dict]:
    """Every condition; resumable: episodes already in OUT/episodes_partial.jsonl are kept and
    their chunks skipped, and condition 4 restores the skill files kept in OUT/skills."""
    layout: dict = {}
    sink, skill_dir = out / "episodes_partial.jsonl", out / "skills"
    skill_dir.mkdir(exist_ok=True)
    prior = [to_episode(json.loads(l)) for l in sink.open()] if sink.exists() else []
    done = {(e.world, e.condition) for e in prior}
    if prior:
        print(json.dumps({"resumed_episodes": len(prior)}), flush=True)
    exps = {w.wid: produce_experience(w, make_backend, args.budget) for w in ws}
    eps: list[Episode] = list(prior)
    for cond in CONDITIONS:  # 4 after 3: it restores 3's saved skills
        eps += run_condition(cond, ws, build, make_backend, model_factory, args, skill_dir,
                             exps, layout, sink, done)
    order = {c: i for i, c in enumerate(CONDITIONS)}
    eps.sort(key=lambda e: (order[e.condition], e.world))
    return eps, layout


def export_sleep_data(out: Path, budget: int, n: int) -> dict:
    """Condition 5's training data: learned-policy trajectories on TRAIN worlds only."""
    train = WL.load_split(WORLDS / "train.random_glyphs.jsonl")[:n]
    fw = M.Firmware(train, 0, 0)
    rows = solved = 0
    with out.open("w") as f:
        for w in train:
            assert w.split == "train"
            fw.select(w)
            fw.practice(budget, 10, 1, 0)
            ok, _ = fw.evaluate()
            if ok == 1:
                solved += 1
                f.write(json.dumps({"world": w.wid, "map": draw_map(w),
                                    "moves": [WL.MOVES[a] for a in fw.route]}) + "\n")
            rows += 1
    return {"train_worlds": rows, "trajectories": solved, "file": str(out)}


# ---------- summaries ----------

def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def _med(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None


def _per_mechanic(e: list[Episode], worlds: dict[int, WL.World]) -> dict:
    out = {}
    for m in WL.MECHANICS:
        em = [x for x in e if m in worlds[x.world].mechanics]
        k = sum(x.success_any for x in em)
        out[m] = {"n": len(em), "success_any": round(k / len(em), 3) if em else None,
                  "ci95": wilson(k, len(em))}
    return out


def summarize(eps: list[Episode], worlds: dict[int, WL.World]) -> dict:
    out = {}
    for c in CONDITIONS:
        e = [x for x in eps if x.condition == c]
        if not e:
            continue
        k = sum(x.success_any for x in e)
        fw = [x.firmware_explain_pairs["recall"] for x in e if x.firmware_explain_pairs]
        n = len(e)
        out[c] = {
            "n": n, "success_any": round(k / n, 3), "success_any_ci95": wilson(k, n),
            "success_first": round(sum(x.success_first for x in e) / n, 3),
            "median_moves_when_solved": _med(x.success_moves for x in e),
            "median_real_interactions": _med(x.real_interactions for x in e),
            "median_experience_moves": _med(x.experience_moves for x in e),
            "median_inherited_experience_moves": _med(x.inherited_experience_moves for x in e),
            "median_act_calls": _med(x.act_calls for x in e),
            "median_text_prefill_tokens": _med(x.text_prefill_tokens for x in e),
            "median_text_decode_tokens": _med(x.text_decode_tokens for x in e),
            "median_total_trace_tokens": _med(x.total_trace_tokens for x in e),
            "median_total_seconds": _med(x.total_seconds for x in e),
            "median_practice_gpu_seconds_batch_share": _med(x.practice_gpu_seconds for x in e),
            "median_practice_gpu_seconds_alone": _med(x.practice_gpu_seconds_alone for x in e),
            "explain_keyword_recall_mean": round(sum(x.explain["recall"] for x in e) / n, 3),
            "explain_pair_recall_mean": round(sum(x.explain_pairs["recall"] for x in e) / n, 3),
            "explain_copied_firmware_text": sum(x.explain_pairs["copied_firmware_text"] for x in e),
            "firmware_explanation_pair_recall_mean": round(sum(fw) / len(fw), 3) if fw else None,
            "per_mechanic": _per_mechanic(e, worlds),
            "episodes_with_oom_split_turns": sum(bool(x.oom_split_turns) for x in e),
            "episodes_with_truncated_turns": sum(bool(x.truncated_turns) for x in e),
            "episodes_ended_by_truncation": sum(x.error == "truncated" for x in e),
            "errors": sum(x.error is not None for x in e)}
    return out


def write_blind(eps: list[Episode], worlds: dict[int, WL.World], out: Path, seed: int = 0) -> int:
    """Explanations for hand or judge grading with the condition hidden: shuffled items with
    only the map and the text; the key (condition, true mechanics and their symbols) apart."""
    items = list(range(len(eps)))
    random.Random(f"blind-{seed}").shuffle(items)
    with (out / "explanations_blind.jsonl").open("w") as fb, \
            (out / "explanations_key.jsonl").open("w") as fk:
        for item, i in enumerate(items):
            e, w = eps[i], worlds[eps[i].world]
            fb.write(json.dumps({"item": item, "map": draw_map(w), "explanation": e.explanation,
                                 "grade": "for each symbol: which rule, if any, it states"}) + "\n")
            fk.write(json.dumps({"item": item, "world": e.world, "condition": e.condition,
                                 "mechanics": world_glyphs(w)}) + "\n")
    return len(items)


def attach_gpu_costs(eps: list[Episode], path: Path) -> int:
    """Charge each world's measured GPU practice time (gpu_practice.py) to the conditions whose
    experience is that practice: 2 (its logs), 3, 3b; record it as inherited for 4."""
    rows = {r["world"]: r for r in json.loads(path.read_text())["rows"] if r["exact"]}
    n = 0
    for e in eps:
        r = rows.get(e.world)
        if r and e.condition in ("text_exp", "practice", "practice_text", "restored"):
            e.practice_gpu_seconds = r["gpu_seconds"]
            e.practice_gpu_seconds_alone = r.get("gpu_seconds_alone")
            n += 1
    return n


def split_counts(model_factory) -> dict:
    """Batch splits per condition and kind ("tokens": over the padded-token budget, decided
    before running; "oom": CUDA ran out of memory anyway), from the model's split log."""
    log = getattr(model_factory, "layout", lambda: {})().get("split_log", [])
    out: dict = {}
    for ev in log:
        conds = {t[1] for t in ev["episodes"] if t}
        for c in conds:
            out.setdefault(c, {"tokens": 0, "oom": 0})
            out[c][ev.get("split", "oom")] += 1
    return out


def make_models(args) -> Callable:
    if args.model == "stub":
        def stub_factory(w: WL.World, cond: str) -> StubModel:
            m = StubModel()
            m.budget, m.k = args.budget, args.attempts
            m.reset(WL.World.from_json(w.to_json()), cond)
            return m
        return stub_factory
    if args.model.startswith("hf:"):
        hf = HFModel(args.model[3:])

        def hf_factory(w: WL.World, cond: str) -> HFModel:
            return hf
        hf_factory.layout = hf.layout  # type: ignore[attr-defined]
        return hf_factory
    if args.model.startswith("vllm:"):
        vm = VLLMModel(args.model[5:], prefix_caching=not args.no_prefix_cache)

        def vllm_factory(w: WL.World, cond: str) -> VLLMModel:
            return vm
        vllm_factory.layout = vm.layout  # type: ignore[attr-defined]
        return vllm_factory
    raise SystemExit(f"unknown model {args.model}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stub")
    ap.add_argument("--backend", default="mirror", choices=("mirror", "ref"))
    ap.add_argument("--splits", default="test,testb", help="held-out splits to play")
    ap.add_argument("--glyphs", default="random", choices=("random", "plain"))
    ap.add_argument("--worlds", type=int, default=0, help="first N worlds (0 = all)")
    ap.add_argument("--skip", type=int, default=0, help="skip the first K worlds (to split jobs)")
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="episodes per lockstep batch (fixed, logged layout per condition)")
    ap.add_argument("--calibration", action="store_true",
                    help="allow the dev split (settings calibration; never a result)")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="vllm: disable prefix caching (the check that caching is exact enough)")
    ap.add_argument("--schedule", default="chunks", choices=("chunks", "refill"),
                    help="refill: a finished episode's slot goes to the next world at once")
    ap.add_argument("--batch-size-text-exp", type=int, default=0,
                    help="batch for condition 2 (long log prompts); 0 = --batch-size")
    ap.add_argument("--build", default=None,
                    help="default: code/e3/build (random glyphs) or code/e3/build_plain")
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "harness_stub"))
    ap.add_argument("--sleep-export", type=int, default=0, help="train worlds to export for 5")
    ap.add_argument("--practice-costs", default=None,
                    help="gpu_practice.py summary.json: charge measured GPU practice seconds")
    args = ap.parse_args()
    suffix = ".random_glyphs" if args.glyphs == "random" else ""
    build_dir = Path(args.build or HERE / ("build" if args.glyphs == "random" else "build_plain"))
    build = json.loads((build_dir / "e3_bridge.json").read_text())
    bank = [w for sp in SPLIT_FILES for w in WL.load_split(WORLDS / f"{sp}{suffix}.jsonl")]
    want = args.splits.split(",")
    # results come from held-out splits only; dev is allowed for calibration runs, explicitly
    assert "train" not in want and ("dev" not in want or args.calibration), \
        "play held-out splits only (dev needs --calibration)"
    ws = [w for w in bank if w.split in want]
    ws = ws[args.skip:]
    ws = ws[: args.worlds] if args.worlds else ws
    make_backend: Callable[[], ToolBackend] = (
        (lambda: MirrorBackend(bank, build)) if args.backend == "mirror"
        else (lambda: RefBackend(build_dir)))
    model_factory = make_models(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    key = {k: getattr(args, k) for k in ("model", "backend", "splits", "glyphs", "worlds", "skip",
                                         "budget", "attempts", "batch_size", "batch_size_text_exp",
                                         "schedule", "no_prefix_cache")}
    key["build_id"] = build["build_id"]
    # the code that shapes episodes: a resume after any change to it is refused
    key["code_sha256"] = hashlib.sha256(b"".join(
        (HERE / f).read_bytes() for f in ("harness.py", "mirror.py", "worlds.py", "skillfile.py"))
    ).hexdigest()
    argf = out / "run_args.json"
    if argf.exists() and json.loads(argf.read_text()) != key:  # never resume into another layout
        raise SystemExit(f"{out} holds a run with other arguments: {argf.read_text()}")
    argf.write_text(json.dumps(key, indent=1) + "\n")
    eps, layout = run_all(ws, build, make_backend, model_factory, args, out)
    gpu_attached = attach_gpu_costs(eps, Path(args.practice_costs)) if args.practice_costs else 0
    with (out / "episodes.jsonl").open("w") as f:
        for ep in eps:
            f.write(json.dumps(ep.__dict__) + "\n")
    worlds = {w.wid: w for w in ws}
    summary = {"command": " ".join(sys.argv), "model": args.model, "backend": args.backend,
               "splits": want, "glyphs": args.glyphs, "worlds": len(ws),
               "world_ids": [w.wid for w in ws], "budget": args.budget,
               "dreams": 10, "practice_seed": 1, "attempts": args.attempts, "build": build,
               "text_token_count": "chars/4 approximation" if args.model == "stub" else "tokenizer",
               "seconds": round(time.time() - t0, 1), "conditions": summarize(eps, worlds),
               "blind_explanations": write_blind(eps, worlds, out),
               "splits_by_condition": split_counts(model_factory),
               "gpu_practice_costs_attached": gpu_attached,
               "batch_layout": {"per_condition": layout,
                                "model": getattr(model_factory, "layout", lambda: {})()},
               "sleep": "not run (needs GPU LoRA)"}
    if args.sleep_export:
        summary["sleep_export"] = export_sleep_data(out / "sleep_train.jsonl", args.budget,
                                                    args.sleep_export)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({c: {k: v for k, v in d.items() if k != "per_mechanic"}
                      for c, d in summary["conditions"].items()}, indent=1))


if __name__ == "__main__":
    main()
