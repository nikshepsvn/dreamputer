"""E6: QwenPU's reference machine (chipformer/rv/ref.py, by Divyansh Agrawal, MIT) plus a modelled
fused fixed-point Q-learning (TD) update instruction, in two encodings.

A fork by subclassing: vendor/QwenPU is never edited. Every other instruction goes through the
unmodified ``ref.Machine.record``, so the rest of the trace is the vendor's own.

Both are custom-3 (opcode 0x7B), R-type, funct7 = 0. All three register slots are read (the
regfile's three read ports, as stores read RD); no register is written. 4 actions, Q in int16.

  TDQ   funct3 0   rd  = r (bits 0-15, signed) | ash (16-19) | g (20-31)
                   rs1 = byte address of Q[s, a]
                   rs2 = byte address of Q[s', 0], or 0: s' is terminal
  TDQI  funct3 1   rd  = Qbase (bits 0-14, byte address of Q[0, 0]) | ash (15-18) | g (19-30)
                   rs1 = sa (bits 0-15) | r << 16 (signed)
                   rs2 = s' (0xFF: terminal);  Q[s, a] at Qbase + 2 sa, Q[s', k] at Qbase + 8 s' + 2k

  target = r + (s' terminal ? 0 : (max_k Q[s', k] * g) >> 12)      (arithmetic shift)
  Q[s, a] = (Q[s, a] + ((target - Q[s, a]) >> ash)) mod 2^16

g is gamma in Q12 and alpha = 2^-ash: exactly the phase-1 learner's ``update()``.

The record (the modelled trace cost; no circuit for it exists):

  non-terminal  VE x 4    Q[s', 0..3], one RAM halfword read a token, the max in a tracker
                VE        Q[s, a]
                VH        target (one multiply chain: m * g >> 12, then + r)
                V V V SS  the halfword store, the same merged-word record as SH
                = 10 tokens ("core")
  terminal      VE VH V V V SS = 6 tokens

"core" assumes the op sits by the register file and RAM (layers 5-9) and needs no
configuration tokens. Two other pricings are reported from the same run, as constants per op:
  lean  the 4 row reads in 1 token (a 4-wide RAM read with an in-token max): -3 per non-terminal
  unit  a VX-style unit in the early layers, which cannot see registers (docs/vx.md rule 3),
        streams its 3 operands first as VC tokens (12 data bits each): +6 per op
"""

from chipformer.rv import ref
from chipformer.rv import spec as S

OPCODE = 0x7B
NAMES = {0: "TDQ", 1: "TDQI"}
UOPS = {"TDQ": 81, "TDQI": 82}  # the next free custom uops (ref.CUSTOM uses 64..80)
TERM_STATE = 0xFF
UNIT_EXTRA, LEAN_SAVING = 6, 3


def td_op(word: int) -> str | None:
    if word & 0x7F == OPCODE and word >> 25 == 0:
        return NAMES.get(word >> 12 & 7)
    return None


def target_of(r: int, row: list[int] | None, g: int) -> int:
    t = r if row is None else r + ((max(row) * g) >> 12)
    assert -(1 << 15) <= t < 1 << 15, ("TD target overflows its 16-bit VH token", t)
    return t


def new_q(q: int, target: int, ash: int) -> int:
    return (q + ((target - q) >> ash)) & 0xFFFF


def operands(op: str, rd: int, rs1: int, rs2: int) -> tuple[int, int | None, int, int, int]:
    """(address of Q[s,a], address of Q[s',0] or None, r, g, ash) from the register values."""
    if op == "TDQ":
        return rs1, rs2 or None, ref.sx(rd, 16), rd >> 20 & 0xFFF, rd >> 16 & 15
    base = rd & 0x7FFF
    row = None if rs2 == TERM_STATE else base + 8 * rs2
    return base + 2 * (rs1 & 0xFFFF), row, ref.sx(rs1 >> 16, 16), rd >> 19 & 0xFFF, rd >> 15 & 15


def rom_word_td(w: int, pc: int) -> int:
    """The ROM word, with the TD ops packed as R-type under their own uops (the format fits)."""
    op = td_op(w)
    if op is None:
        return ref.rom_word(w, pc)
    return UOPS[op] | (w >> 7 & 31) << 11 | (w >> 15 & 31) << 19 | (w >> 20 & 31) << 27


class TdMachine(ref.Machine):
    """ref.Machine that also executes TDQ / TDQI. Counts their records."""

    n_td: int = 0
    n_td_term: int = 0

    def half(self, ea: int) -> int | None:
        """sx16 of the RAM halfword at ea, or None (misaligned or not RAM)."""
        i = self.ram_index(ea)
        if ea % 2 or i is None:
            return None
        return ref.sx(self.ram[i] >> 8 * (ea & 3) & 0xFFFF, 16)

    def record(self) -> list[int]:
        if self.n == S.N_MAX:
            return super().record()
        pc = self.pc
        word = self.rom[(pc - S.ROM_BASE) >> 2]
        op = td_op(word)
        return super().record() if op is None else self.td(op, pc, word)

    def td(self, op: str, pc: int, word: int) -> list[int]:
        x = self.x
        qa, rowa, r, g, ash = operands(op, x[word >> 7 & 31], x[word >> 15 & 31],
                                       x[word >> 20 & 31])
        self.steps += 1

        def fault(ea: int) -> list[int]:
            cause = "misaligned load" if ea % 2 else "load out of range"
            self.halted, self.fault = True, (S.FAULTS.index(cause), pc)
            return S.fault_record(S.FAULTS.index(cause), pc)

        toks: list[int] = []
        row = None
        if rowa is not None:
            vals = [self.half(rowa + 2 * k) for k in range(4)]
            if None in vals:
                return fault(rowa)
            row = [v for v in vals if v is not None]
            toks += [S.tok("VE", v & 0xFFFF) for v in row]
        q = self.half(qa)
        if q is None:
            return fault(qa)
        target = target_of(r, row, g)
        new = new_q(q, target, ash)
        toks += [S.tok("VE", q & 0xFFFF), S.tok("VH", target & 0xFFFF)]
        i = self.ram_index(qa)
        assert i is not None
        sh = 8 * (qa & 3)
        m = self.ram[i] & ~(0xFFFF << sh) & ref.M32 | new << sh
        self.ram[i] = m
        self.n += 1
        self.n_td += 1
        self.n_td_term += row is None
        return toks + [S.tok("V", m & 0x7FFF), S.tok("V", m >> 15 & 0x7FFF), S.tok("V", m >> 30),
                       S.tok(f"SS{i >> 4 & 1}")]


def td_counts(m: TdMachine) -> dict:
    """The op counts and the token deltas of the lean and unit pricings (vs core)."""
    return {"td_ops": m.n_td, "td_terminal": m.n_td_term,
            "lean_delta": -LEAN_SAVING * (m.n_td - m.n_td_term), "unit_delta": UNIT_EXTRA * m.n_td}
