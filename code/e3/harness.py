"""E3 harness: the five conditions on the same test worlds (BRIEF section 5, E3).

  python3 -I code/e3/harness.py --model stub --backend mirror --split test --worlds 100
  vendor/QwenPU/.venv/bin/python -I code/e3/harness.py --model stub --backend ref --worlds 6
  ... --model hf:/path/to/Qwen3.5-4B   (a real model; needs the GPU stage, not run here)

Conditions (each world, the same budget B of real practice moves, the same k attempts):
  1 alone      the map + start/act; k attempts with success/failure feedback
  2 text_exp   as 1, plus the B real moves the inner learner made, as episode logs in context
               (the exact same experience: the mirror's practice log, proven equal to the
               firmware's in verify_ref.py). The key baseline.
  3 practice   practice(world, B) on the inner computer, explain_skill, then act
  4 restored   fresh machine, the skill file from 3 staged by the host, load_skill, act; no practice
  5 sleep      optional, needs a GPU (LoRA on learned trajectories); here only its training
               data is exported (train split only), the condition itself is not run
After acting, each condition is asked to state the hidden rules; the answer is scored against
the world's true mechanics (keyword rubric, explain_score()).

Backends run the bridge firmware's tools: `ref` = the RV32 ELF on QwenPU's ref.py (exact trace
tokens), `mirror` = the bit-exact Python model (fast; no trace-token counts).
Models: `stub` (scripted, for testing the harness; NOT a result about Qwen), `hf:PATH`
(transformers chat model with tool calls; Qwen3.5 XML or JSON tool-call syntax).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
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
CONDITIONS = ("alone", "text_exp", "practice", "restored")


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
              "restored": ["load_skill", "explain_skill", "start", "act"]}


class ToolBackend(Protocol):
    trace_tokens: int | None

    def call(self, body: str) -> str: ...


class MirrorBackend:
    def __init__(self, bank: list[WL.World], build: dict) -> None:
        self.fw = M.Firmware(bank, int(build["build_id"], 16), int(build["bank_hash"], 16))
        self.trace_tokens = None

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
    def trace_tokens(self) -> int:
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
              "'[k]' marks positions where that player held the k):", logs]
    if cond == "practice":
        p += ["", f"First call practice(world_id={w.wid}, budget={budget}) so the inner computer "
              "learns the world, then explain_skill(). act(move=\"skill\") makes the move the "
              "learned skill would make."]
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

    lines, cur, n = [], [], 1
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


def explain_score(text: str, mechanics: list[str]) -> dict:
    t = text.lower()
    hit = {m: bool(re.search(RUBRIC[m], t, re.S)) for m in WL.MECHANICS}
    named = [m for m in mechanics if hit[m]]
    false = [m for m in WL.MECHANICS if hit[m] and m not in mechanics]
    return {"named": named, "recall": len(named) / max(len(mechanics), 1), "false_mentions": false}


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
      alone:    BFS on the drawn map ('#' blocked, everything else floor); after a failed
                attempt, cells where it died or got stuck are treated as walls.
      text_exp: the same, but first builds a transition table from the logs and plans on it.
      practice / restored: practice or load_skill, explain_skill, then act(skill) to the end.
    """

    name = "stub"

    def __init__(self) -> None:
        self.reset(None, "")

    def reset(self, w: WL.World | None, cond: str) -> None:
        self.w, self.cond = w, cond
        self.plan: list[int] = []
        self.bad: set[int] = set()
        self.pos = w.start if w else 0
        self.seen: dict[tuple[int, int], int | None] = {}
        self.phase = "begin"
        self.attempts = 0
        self.notes: list[str] = []

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text)

    def _bfs(self) -> list[int]:
        w = self.w
        assert w is not None
        rows = w.rows()
        goal = next(y * w.w + x for y in range(w.h) for x in range(w.w) if rows[y][x] == "G")
        prev: dict[int, tuple[int, int] | None] = {w.start: None}
        frontier = [w.start]
        while frontier:
            nxt = []
            for p in frontier:
                for a in range(4):
                    if (p, a) in self.seen:
                        q = self.seen[(p, a)]
                    else:
                        x, y = p % w.w + WL.DX[a], p // w.w + WL.DY[a]
                        q = y * w.w + x if 0 <= x < w.w and 0 <= y < w.h else p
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

    def _read_logs(self, text: str) -> None:
        w = self.w
        assert w is not None
        for line in text.splitlines():
            if not line.startswith("run "):
                continue
            toks = re.findall(r"\((\d+),(\d+)\)(?:\[k\])?|(up|right|down|left) -> (GOAL|DIED)|"
                              r"(up|right|down|left)", line)
            p, a = None, None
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
        w = self.w
        assert w is not None
        last = messages[-1]["content"]
        if messages[-1]["role"] == "user" and last == EXPLAIN_Q:
            return self._explain()
        if self.cond == "text_exp" and self.phase == "begin":
            self._read_logs(messages[-1]["content"])
        if messages[-1]["role"] != "tool":
            last = ""  # only tool responses carry feedback
        if self.cond in ("practice", "restored"):
            return self._skill_turn(last)
        return self._plan_turn(last)

    def _skill_turn(self, last: str) -> str:
        w = self.w
        assert w is not None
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
        elif "SUCCESS" in last:
            return "Done."
        elif "FAILURE" not in last and ("now at" in last or "you are at" in last):
            return call_text("act", move="skill")
        elif "FAILURE" not in last:
            return "The skill could not act."
        if self.attempts >= self.k:
            return "Out of attempts."
        self.phase = "act"
        self.attempts += 1
        return call_text("start", world_id=w.wid)

    def _plan_turn(self, last: str) -> str:
        w = self.w
        assert w is not None
        if "SUCCESS" in last:
            return "Done."
        if self.phase == "begin" or "FAILURE" in last:
            if "died" in last and self.last_move is not None:
                self.bad.add(self._target(self.pos, self.last_move))
            if self.attempts >= self.k:
                return "Out of attempts."
            self.phase = "act"
            self.attempts += 1
            self.pos, self.plan, self.last_move = w.start, [], None
            return call_text("start", world_id=w.wid)
        m = re.search(r"now at \((\d+),(\d+)\)", last)
        if m and self.last_move is not None:
            q = int(m.group(2)) * w.w + int(m.group(1))
            expect = self._target(self.pos, self.last_move)
            if q == self.pos and expect != self.pos:
                self.bad.add(expect)  # stuck: treat that cell as a wall from now on
            self.seen[(self.pos, self.last_move)] = q
            if q != expect:
                self.plan = []
            self.pos = q
        if not self.plan:
            self.plan = self._bfs_from(self.pos)
        if not self.plan:  # no known way: try a move not tried from here yet
            untried = [a for a in range(4) if (self.pos, a) not in self.seen]
            self.plan = [untried[0] if untried else (self.pos + self.attempts) % 4]
        self.last_move = self.plan.pop(0)
        return call_text("act", move=WL.MOVES[self.last_move])

    last_move: int | None = None
    budget = 800
    k = 3

    def _target(self, p: int, a: int) -> int:
        w = self.w
        assert w is not None
        x, y = p % w.w + WL.DX[a], p // w.w + WL.DY[a]
        return y * w.w + x if 0 <= x < w.w and 0 <= y < w.h else p

    def _bfs_from(self, p: int) -> list[int]:
        w = self.w
        assert w is not None
        s0 = w.start
        w.start = p
        try:
            return self._bfs()
        finally:
            w.start = s0

    def _explain(self) -> str:
        if self.cond in ("practice", "restored") and self.notes:
            return "From the skill's surprises: " + " ".join(self.notes)[-600:]
        return "I could not work out the rules."


class HFModel:
    """A transformers chat model with tool calls (Qwen3.5 template). For the GPU stage; on the
    compiled QwenPU checkpoint use chipformer.rv.chat.RvChat instead, which runs the tools inside
    the model (see README)."""

    def __init__(self, path: str, max_new: int = 400) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype="auto").eval()
        self.name = f"hf:{path}"
        self.max_new = max_new

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def generate(self, messages: list[dict], tools: list[dict]) -> str:
        ids = self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                           return_tensors="pt", enable_thinking=False)
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new, do_sample=False)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
        cut = text.find("</tool_call>")  # one tool call per turn
        return text[:cut + len("</tool_call>")] if cut >= 0 else text.split("<|im_end|>")[0]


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
    practice_moves: int = 0
    real_interactions: int = 0
    text_tokens_in: int = 0
    text_tokens_out: int = 0
    trace_tokens: int | None = None
    seconds: float = 0.0
    explanation: str = ""
    explain: dict = field(default_factory=dict)
    transcript: list[dict] = field(default_factory=list)
    error: str | None = None


def run_episode(model: Model, backend: ToolBackend, w: WL.World, cond: str, budget: int,
                attempts: int, logs: str = "", max_turns: int = 400) -> Episode:
    ep = Episode(w.wid, cond, model.name, type(backend).__name__, budget, attempts)
    tools = [TOOLS[t] for t in COND_TOOLS[cond]]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": task_prompt(w, cond, budget, attempts, logs)}]
    t0 = time.time()
    tr0 = backend.trace_tokens
    for _ in range(max_turns):
        ep.text_tokens_in += sum(model.count_tokens(m["content"]) for m in msgs[-2:])
        out = model.generate(msgs, tools)
        ep.text_tokens_out += model.count_tokens(out)
        msgs.append({"role": "assistant", "content": out})
        tc = parse_tool_call(out)
        if tc is None:
            break
        name, params, body = tc
        if name not in COND_TOOLS[cond]:
            resp = f"tool {name} is not available here.\n"
        else:
            if name == "start" and ep.attempts >= attempts:
                resp = "no attempts left.\n"
            else:
                resp = backend.call(body)
                _account(ep, name, resp)
        msgs.append({"role": "tool", "content": resp})
    else:
        ep.error = "turn limit"
    msgs.append({"role": "user", "content": EXPLAIN_Q})
    ep.text_tokens_in += model.count_tokens(EXPLAIN_Q)
    ep.explanation = model.generate(msgs, tools)
    ep.text_tokens_out += model.count_tokens(ep.explanation)
    msgs.append({"role": "assistant", "content": ep.explanation})
    ep.explain = explain_score(ep.explanation, w.mechanics)
    ep.seconds = round(time.time() - t0, 3)
    if tr0 is not None:
        ep.trace_tokens = backend.trace_tokens - tr0
    ep.real_interactions = ep.practice_moves + ep.act_calls
    ep.transcript = msgs
    return ep


def _account(ep: Episode, name: str, resp: str) -> None:
    if name == "start" and resp.startswith("world "):
        ep.attempts += 1
    elif name == "act" and "moved" in resp:
        ep.act_calls += 1
        if "SUCCESS" in resp:
            if not ep.success_any:
                ep.success_moves = int(re.search(r"goal in (\d+) moves", resp).group(1))
            ep.success_any = True
            ep.success_first = ep.success_first or ep.attempts == 1
    elif name == "practice":
        m = re.search(r": (\d+) moves in", resp)
        ep.practice_moves += int(m.group(1)) if m else 0


# ---------- a world through every condition ----------

def run_world(w: WL.World, bank: list[WL.World], build: dict, make_backend: Callable,
              model_factory: Callable, budget: int, attempts: int, skill_dir: Path) -> list[Episode]:
    eps = []
    # the experience condition 2 gets: exactly the real moves practice() will make (same seed)
    probe = M.Firmware(bank, int(build["build_id"], 16), int(build["bank_hash"], 16))
    probe.select(w)
    probe.practice(budget, 10, 1, 0)
    logs = experience_log(w, probe.log)
    for cond in ("alone", "text_exp", "practice"):
        model, be = model_factory(w, cond), make_backend()
        ep = run_episode(model, be, w, cond, budget, attempts, logs if cond == "text_exp" else "")
        eps.append(ep)
        if cond == "practice":
            out = be.call(M.tool_call_text("save_skill", name=f"w{w.wid}"))  # the host saves it
            if out.startswith("saved"):
                SF.save(skill_dir / f"w{w.wid}.skill", be.skill_bytes(), f"w{w.wid}", w, build)
    model, be = model_factory(w, "restored"), make_backend()  # a fresh machine
    path = skill_dir / f"w{w.wid}.skill"
    if path.exists():
        be.stage(SF.load(path, f"w{w.wid}", w, build))
    eps.append(run_episode(model, be, w, "restored", budget, attempts))
    return eps


def export_sleep_data(out: Path, budget: int, n: int) -> dict:
    """Condition 5's training data: learned-policy trajectories on TRAIN worlds only."""
    train = WL.load_split(WORLDS / "train.jsonl")[:n]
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


def summarize(eps: list[Episode]) -> dict:
    out = {}
    for c in CONDITIONS:
        e = [x for x in eps if x.condition == c]
        if not e:
            continue

        def med(v):
            v = sorted(x for x in v if x is not None)
            return v[len(v) // 2] if v else None

        out[c] = {"n": len(e), "success_any": sum(x.success_any for x in e) / len(e),
                  "success_first": sum(x.success_first for x in e) / len(e),
                  "median_moves_when_solved": med(x.success_moves for x in e),
                  "median_real_interactions": med(x.real_interactions for x in e),
                  "median_text_tokens": med(x.text_tokens_in + x.text_tokens_out for x in e),
                  "median_trace_tokens": med(x.trace_tokens for x in e),
                  "median_seconds": med(x.seconds for x in e),
                  "explain_recall_mean": sum(x.explain["recall"] for x in e) / len(e),
                  "errors": sum(x.error is not None for x in e)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stub")
    ap.add_argument("--backend", default="mirror", choices=("mirror", "ref"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--worlds", type=int, default=100)
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--build", default=str(HERE / "build"))
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "harness_stub"))
    ap.add_argument("--sleep-export", type=int, default=0, help="train worlds to export for 5")
    args = ap.parse_args()
    build = json.loads((Path(args.build) / "e3_bridge.json").read_text())
    bank = WL.load_split(WORLDS / "test.jsonl") + WL.load_split(WORLDS / "dev.jsonl")
    ws = [w for w in bank if w.split == args.split][: args.worlds]
    make_backend = ((lambda: MirrorBackend(bank, build)) if args.backend == "mirror"
                    else (lambda: RefBackend(Path(args.build))))
    if args.model == "stub":
        def model_factory(w, cond):
            m = StubModel()
            m.budget, m.k = args.budget, args.attempts
            m.reset(WL.World.from_json(w.to_json()), cond)
            return m
    elif args.model.startswith("hf:"):
        hf = HFModel(args.model[3:])

        def model_factory(w, cond):
            return hf
    else:
        raise SystemExit(f"unknown model {args.model}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps: list[Episode] = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td, (out / "episodes.jsonl").open("w") as f:
        for w in ws:
            for ep in run_world(w, bank, build, make_backend, model_factory, args.budget,
                                args.attempts, Path(td)):
                eps.append(ep)
                f.write(json.dumps(ep.__dict__) + "\n")
    summary = {"command": " ".join(sys.argv), "model": args.model, "backend": args.backend,
               "split": args.split, "worlds": len(ws), "budget": args.budget, "dreams": 10,
               "practice_seed": 1, "attempts": args.attempts, "build": build,
               "seconds": round(time.time() - t0, 1), "conditions": summarize(eps),
               "sleep": "not run (needs GPU LoRA)"}
    if args.sleep_export:
        summary["sleep_export"] = export_sleep_data(out / "sleep_train.jsonl", args.budget,
                                                    args.sleep_export)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["conditions"], indent=1))


if __name__ == "__main__":
    main()
