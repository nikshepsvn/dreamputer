"""A bit-exact Python model of firmware/e3.c: the same learner, the same tool texts, the same
skill-block bytes. verify_ref.py checks it against the RV32 build on QwenPU's ref.py.

Uses: (1) the spec the firmware is checked against; (2) a fast tool backend for harness tests;
(3) the source of condition 2's experience logs (the exact real moves `practice` makes, which
are proven equal to the firmware's via practice(log=1) in verify_ref.py).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import worlds as WL

NA, ONE, R_STEP, GAMMA_NUM = 4, 4096, -41, 3891
EP_CAP, ATTEMPT_CAP, EVALSTEPS = 100, 50, 100
TERM8 = 0xFF
SKILL_MAGIC, SKILL_VERSION = 0x4B533345, 1
MAXS = 2 * WL.MAXW * WL.MAXH
RC_NONE, RC_STEP, RC_GOAL, RC_LAVA = 0, 1, 2, 3
KIND = ("died", "blocked", "slid", "jumped", "picked up", "passed")
K_DIED, K_BLOCKED, K_SLID, K_JUMPED, K_PICKED, K_PASSED = range(6)
HDR = struct.Struct("<IHHIIIIHHIHHI")  # 40 bytes, as struct Skill
SKILL_BYTES = HDR.size + MAXS * NA * (2 + 1 + 1 + 2)
FNV0 = 2166136261


def fnv(data: bytes, h: int = FNV0) -> int:
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def world_hash32(w: WL.World) -> int:
    return fnv(bytes(w.cells), fnv(bytes([w.w, w.h, w.start])))


@dataclass
class Skill:
    magic: int = 0
    version: int = 0
    world_id: int = 0
    build_id: int = 0
    bank_hash: int = 0
    world_hash: int = 0
    name_hash: int = 0
    budget: int = 0
    dreams: int = 0
    seed: int = 0
    nvis: int = 0
    pad: int = 0
    checksum: int = 0
    q: list[int] = field(default_factory=lambda: [0] * (MAXS * NA))
    nxt: list[int] = field(default_factory=lambda: [0] * (MAXS * NA))
    rc: list[int] = field(default_factory=lambda: [0] * (MAXS * NA))
    vis: list[int] = field(default_factory=lambda: [0] * (MAXS * NA))

    def to_bytes(self) -> bytes:
        h = HDR.pack(self.magic, self.version, self.world_id, self.build_id, self.bank_hash,
                     self.world_hash, self.name_hash, self.budget, self.dreams, self.seed,
                     self.nvis, self.pad, self.checksum)
        n = MAXS * NA
        return (h + struct.pack(f"<{n}h", *self.q) + bytes(self.nxt) + bytes(self.rc)
                + struct.pack(f"<{n}H", *self.vis))

    @classmethod
    def from_bytes(cls, b: bytes) -> "Skill":
        assert len(b) == SKILL_BYTES
        k = cls(*HDR.unpack_from(b, 0))
        n, o = MAXS * NA, HDR.size
        k.q = list(struct.unpack_from(f"<{n}h", b, o))
        k.nxt = list(b[o + 2 * n:o + 3 * n])
        k.rc = list(b[o + 3 * n:o + 4 * n])
        k.vis = list(struct.unpack_from(f"<{n}H", b, o + 4 * n))
        return k

    def checksum_now(self) -> int:
        b = self.to_bytes()
        return fnv(b[40:], fnv(b[:36]))


def name_hash(s: str) -> int:
    return fnv(s.encode())


# ---------- the tool-call parser (as e3.c's) ----------

def _find(buf: str, frm: int, p: str) -> int:
    i = buf.find(p, frm)
    return -1 if i < 0 else i + len(p)


def param(buf: str, key: str) -> str | None:
    i = _find(buf, 0, "<parameter=")
    while i >= 0:
        if buf.startswith(key, i) and buf[i + len(key):i + len(key) + 1] == ">":
            i += len(key) + 1
            while i < len(buf) and buf[i] in " \n\r\t":
                i += 1
            v = []
            while i < len(buf) and buf[i] != "<" and len(v) < 39:
                v.append(buf[i])
                i += 1
            return "".join(v).rstrip(" \n\r\t")
        i = _find(buf, i, "<parameter=")
    return None


def num_param(buf: str, key: str, dflt: int) -> int:
    v = param(buf, key)
    if not v:
        return dflt
    neg = v[0] == "-"
    n = 0
    for ch in v[1:] if neg else v:
        if not "0" <= ch <= "9":
            break
        n = n * 10 + ord(ch) - 48
    return -n if neg else n


def tool_call_text(fn: str, /, **params) -> str:
    """The body Qwen writes between <tool_call> and </tool_call> (Qwen3.5 syntax)."""
    s = f"\n<function={fn}>\n"
    for k, v in params.items():
        s += f"<parameter={k}>\n{v}\n</parameter>\n"
    return s + "</function>\n"


# ---------- the firmware ----------

class Firmware:
    def __init__(self, bank: list[WL.World], build_id: int, bank_hash: int) -> None:
        self.bank = {w.wid: w for w in bank}
        self.build_id, self.bank_hash = build_id, bank_hash
        self.A, self.B = Skill(), Skill()
        self._w: WL.World | None = None
        self.at_s = self.at_moves = self.at_running = self.at_count = 0
        self.rng = 0
        self.route: list[int] = []
        self.log: list[tuple[int, int, int, int]] = []  # practice: (s, a, next or TERM, reward)
        self.qminmax = [0, 0]

    # learner
    def rnd(self) -> int:
        r = self.rng
        r ^= (r << 13) & 0xFFFFFFFF
        r ^= r >> 17
        r ^= (r << 5) & 0xFFFFFFFF
        self.rng = r
        return r

    def step(self, s: int, a: int) -> tuple[int, int]:
        ns, r = WL.step(self.W, s, a)
        return (TERM8 if ns == WL.TERM else ns), r

    def maxq(self, s: int) -> int:
        return max(self.A.q[s * NA:s * NA + NA])

    def greedy(self, s: int) -> int:
        q = self.A.q
        off = self.rnd() & 3
        best, m = off, q[s * NA + off]
        for i in range(1, NA):
            a = (off + i) & 3
            if q[s * NA + a] > m:
                m, best = q[s * NA + a], a
        return best

    def greedy_fixed(self, s: int) -> int:
        q = self.A.q
        best, m = 0, q[s * NA]
        for a in range(1, NA):
            if q[s * NA + a] > m:
                m, best = q[s * NA + a], a
        return best

    def update(self, sa: int, r: int, ns: int) -> None:
        t = r
        if ns != TERM8:
            t += (self.maxq(ns) * GAMMA_NUM) >> 12
        q = self.A.q[sa]
        v = q + ((t - q) >> 1)
        assert -32768 <= v <= 32767, "Q12 overflow"
        self.qminmax[0] = min(self.qminmax[0], v)
        self.qminmax[1] = max(self.qminmax[1], v)
        self.A.q[sa] = v

    def dream(self, k: int) -> None:
        A = self.A
        for _ in range(k):
            sa = A.vis[self.rnd() % A.nvis]
            rc = A.rc[sa]
            self.update(sa, ONE if rc == RC_GOAL else -ONE if rc == RC_LAVA else R_STEP, A.nxt[sa])

    def evaluate(self) -> tuple[int, int]:
        s, n = self.W.start, 0
        self.route = []
        while n < EVALSTEPS:
            a = self.greedy_fixed(s)
            ns, r = self.step(s, a)
            self.route.append(a)
            n += 1
            if ns == TERM8:
                return (1 if r == ONE else 0), n
            s = ns
        return -1, n

    def xy(self, pos: int) -> str:
        return f"({pos % self.W.w},{pos // self.W.w})"

    @property
    def W(self) -> WL.World:
        assert self._w is not None, "no world selected"
        return self._w

    def select(self, w: WL.World) -> None:
        if w is not self._w:
            self.at_count = 0
        self._w = w

    # tools
    def practice(self, budget: int, dreams: int, seed: int, log: int) -> str:
        self.A = A = Skill()
        self.rng = (seed * 2654435761 + 12345) & 0xFFFFFFFF
        self.log = []
        out = []
        steps = eps = goals = deaths = 0
        W = self.W
        while steps < budget:
            s, n = W.start, 0
            eps += 1
            while n < EP_CAP and steps < budget:
                a = (self.rnd() & 3) if (self.rnd() & 15) < 2 else self.greedy(s)
                ns, r = self.step(s, a)
                sa = s * NA + a
                if A.rc[sa] == RC_NONE:
                    A.vis[A.nvis] = sa
                    A.nvis += 1
                A.nxt[sa] = ns
                A.rc[sa] = RC_GOAL if r == ONE else RC_LAVA if r == -ONE else RC_STEP
                self.update(sa, r, ns)
                self.dream(dreams)
                self.log.append((s, a, ns, r))
                n += 1
                steps += 1
                if log:
                    out.append("URDL"[a])
                if ns == TERM8:
                    if r == ONE:
                        goals += 1
                    else:
                        deaths += 1
                    if log:
                        out.append("+" if r == ONE else "x")
                    break
                s = ns
            if log:
                out.append("\n")
        A.magic, A.version, A.world_id = SKILL_MAGIC, SKILL_VERSION, W.wid
        A.build_id, A.bank_hash, A.world_hash = self.build_id, self.bank_hash, world_hash32(W)
        A.budget, A.dreams, A.seed = budget & 0xFFFF, dreams & 0xFFFF, seed & 0xFFFFFFFF
        out.append(f"practiced world {W.wid}: {steps} moves in {eps} attempts ({goals} reached "
                   f"the goal, {deaths} died).\n")
        ok, n = self.evaluate()
        out.append("learned route: " + (f"reaches the goal in {n} moves.\n" if ok == 1 else
                                        "dies; needs more practice.\n" if ok == 0 else
                                        "does not reach the goal yet.\n"))
        return "".join(out)

    def explain(self) -> str:
        A, W = self.A, self.W
        if A.magic != SKILL_MAGIC:
            return "no skill: practice or load_skill first.\n"
        if A.world_id != W.wid:
            return f"refused: skill is for world {A.world_id}, not world {W.wid}.\n"
        NS = W.ns
        ev_n = [[0] * 6 for _ in range(WL.NCODES)]
        ev_sa = [[0] * 6 for _ in range(WL.NCODES)]
        tried = 0
        for sa in range(2 * NS * NA):
            rc = A.rc[sa]
            if rc == RC_NONE:
                continue
            tried += 1
            s, a = divmod(sa, NA)
            pos, key = s % NS, s // NS
            x, y = pos % W.w + WL.DX[a], pos // W.w + WL.DY[a]
            if x < 0 or x >= W.w or y < 0 or y >= W.h:
                continue
            t = y * W.w + x
            g = W.cells[t]
            if g == WL.WALL or rc == RC_GOAL:
                continue
            if rc == RC_LAVA:
                k = K_DIED
            else:
                ns = A.nxt[sa]
                np_, nk = ns % NS, ns // NS
                if np_ == pos:
                    k = K_BLOCKED
                elif np_ == t:
                    if nk != key:
                        k = K_PICKED
                    elif g == WL.DOOR:
                        k = K_PASSED
                    else:
                        continue
                else:
                    dx, dy = np_ % W.w - pos % W.w, np_ // W.w - pos // W.w
                    if WL.DX[a]:
                        along = dy == 0 and dx * WL.DX[a] > 1
                    else:
                        along = dx == 0 and dy * WL.DY[a] > 1
                    k = K_SLID if along else K_JUMPED
            if ev_n[g][k] == 0:
                ev_sa[g][k] = sa
            ev_n[g][k] += 1
        out = [f"skill for world {A.world_id}: {A.budget} practice moves, {tried} situations tried.\n"]
        ok, n = self.evaluate()
        if ok == 1:
            out.append(f"route ({n} moves):" + "".join(" " + WL.MOVES[a] for a in self.route) + "\n")
        else:
            out.append("route: none found yet.\n")
        out.append("surprises:\n")
        anyev = False
        for g in range(WL.NCODES):
            for k in range(6):
                if not ev_n[g][k]:
                    continue
                anyev = True
                sa = ev_sa[g][k]
                s, a = divmod(sa, NA)
                line = (f" '{W.glyphs[g]}' {KIND[k]} {ev_n[g][k]}x, e.g. {WL.MOVES[a]} from "
                        f"{self.xy(s % NS)}")
                if s >= NS:
                    line += " with k"
                if k in (K_SLID, K_JUMPED):
                    line += f" to {self.xy(A.nxt[sa] % NS)}"
                out.append(line + "\n")
        if not anyev:
            out.append(" none\n")
        return "".join(out)

    def save_skill(self, name: str) -> str:
        A = self.A
        if A.magic != SKILL_MAGIC:
            return "no skill to save: practice first.\n"
        A.name_hash = name_hash(name)
        A.checksum = A.checksum_now()
        return (f"saved skill '{name}' for world {A.world_id} ({SKILL_BYTES} bytes, checksum "
                f"0x{A.checksum:08x}).\n")

    def load_skill(self, name: str, wid: int) -> str:
        B, w = self.B, self.bank.get(wid)
        if B.magic != SKILL_MAGIC:
            return "refused: no skill file in the slot.\n"
        if B.version != SKILL_VERSION:
            return f"refused: skill format {B.version}, this computer reads {SKILL_VERSION}.\n"
        if B.build_id != self.build_id:
            return "refused: skill made by another computer build.\n"
        if B.bank_hash != self.bank_hash:
            return "refused: skill made with another world bank.\n"
        if B.checksum != B.checksum_now():
            return "refused: skill file is corrupted.\n"
        if B.name_hash != name_hash(name):
            return f"refused: the skill in the slot is not named '{name}'.\n"
        if w is None:
            return f"refused: unknown world {wid}.\n"
        if B.world_id != wid or B.world_hash != world_hash32(w):
            return f"refused: skill '{name}' is for world {B.world_id}, not world {wid}.\n"
        self.A = Skill.from_bytes(B.to_bytes())
        self.select(w)
        return f"loaded skill '{name}' for world {wid} (learned from {self.A.budget} practice moves).\n"

    def start(self, wid: int) -> str:
        w = self.bank.get(wid)
        if w is None:
            return f"unknown world {wid}.\n"
        self.select(w)
        self.at_s, self.at_moves, self.at_running = w.start, 0, 1
        self.at_count += 1
        return f"world {wid} {w.w}x{w.h}, attempt {self.at_count}: you are at {self.xy(w.start)}.\n"

    def act(self, mv: str) -> str:
        by_skill = mv[:1] == "s"
        if not self.at_running:
            return "no attempt running: call start first.\n"
        if by_skill:
            if self.A.magic != SKILL_MAGIC:
                return "no skill loaded.\n"
            if self.A.world_id != self.W.wid:
                return f"refused: skill is for world {self.A.world_id}, not world {self.W.wid}.\n"
            a = self.greedy_fixed(self.at_s)
        elif mv[:1] in ("u", "r", "d", "l"):
            a = "urdl".index(mv[0])
        else:
            return "unknown move: use up, right, down, left or skill.\n"
        ns, r = self.step(self.at_s, a)
        self.at_moves += 1
        out = ("skill " if by_skill else "") + "moved " + WL.MOVES[a]
        if ns == TERM8:
            self.at_running = 0
            if r == ONE:
                return out + f": reached the goal in {self.at_moves} moves. SUCCESS.\n"
            return out + f": died after {self.at_moves} moves. FAILURE.\n"
        self.at_s = ns
        out += f": now at {self.xy(ns % self.W.ns)}.\n"
        if self.at_moves >= ATTEMPT_CAP:
            self.at_running = 0
            out += f"out of moves ({ATTEMPT_CAP}). FAILURE.\n"
        return out

    def dispatch(self, buf: str) -> str:
        f = _find(buf, 0, "<function=")
        if f < 0:
            return "error: could not read the tool call.\n"

        def is_fn(n: str) -> bool:
            return buf.startswith(n, f) and buf[f + len(n):f + len(n) + 1] == ">"

        if is_fn("start"):
            return self.start(num_param(buf, "world_id", -1))
        if is_fn("act"):
            return self.act(param(buf, "move") or "")
        if is_fn("practice"):
            wid = num_param(buf, "world_id", -1)
            budget, dreams = num_param(buf, "budget", 400), num_param(buf, "dreams", 10)
            seed, log = num_param(buf, "seed", 1), num_param(buf, "log", 0)
            w = self.bank.get(wid)
            if w is None:
                return f"unknown world {wid}.\n"
            if budget < 1 or budget > 20000 or dreams < 0 or dreams > 100:
                return "error: budget 1..20000, dreams 0..100.\n"
            self.select(w)
            self.at_running = 0
            return self.practice(budget, dreams, seed, log)
        if is_fn("explain_skill"):
            return self.explain()
        if is_fn("save_skill"):
            nm = param(buf, "name")
            return self.save_skill(nm) if nm else "error: save_skill needs a name.\n"
        if is_fn("load_skill"):
            wid = num_param(buf, "world_id", -1)
            nm = param(buf, "name")
            return self.load_skill(nm, wid) if nm else "error: load_skill needs a name.\n"
        return "unknown tool. tools: start, act, practice, explain_skill, save_skill, load_skill.\n"

    def call(self, buf: str) -> str:
        """One tool call: the text the firmware prints between <tool_response> markers."""
        return self.dispatch(buf)
