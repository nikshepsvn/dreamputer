"""E6 fork of code/phase1/emu.py: the same emulator plus the modelled TDQ instruction
(custom-3, opcode 0x7B; semantics in code/e6/ref_td.py). Counts TDQ as one instruction.

A small RV32IM (+Zba) emulator for the chipformer RV32 address map, written to count
instructions: per program counter, so cost can be split by function, and at every printed line,
so cost can be tied to episodes.

Syscalls (as the chipformer machine): ecall a7=1 putchar(a0), a7=93 exit(a0).
"""
import struct
import subprocess

MEM_SIZE = 0x80000
STACK_TOP = 0x8000
M32 = 0xFFFFFFFF


def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def load_elf(path):
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF" and data[4] == 1, "need a 32-bit ELF"
    entry, phoff = struct.unpack_from("<II", data, 24)
    phentsize, phnum = struct.unpack_from("<HH", data, 42)
    segs = []
    for i in range(phnum):
        p_type, off, vaddr, _pa, filesz, memsz, _fl, _al = struct.unpack_from("<8I", data, phoff + i * phentsize)
        if p_type == 1:
            segs.append((vaddr, data[off:off + filesz], memsz))
    return entry, segs


def symbols(path):
    out = subprocess.run(["/opt/homebrew/opt/llvm/bin/llvm-nm", "-n", "-S", path], capture_output=True, text=True).stdout
    syms = []
    for line in out.splitlines():
        f = line.split()
        if len(f) == 4 and f[2] in "tT":
            syms.append((int(f[0], 16), int(f[1], 16), f[3]))
    return syms


class Machine:
    def __init__(self, elf, ram_init=None):
        self.mem = bytearray(MEM_SIZE)
        entry, segs = load_elf(elf)
        for vaddr, blob, memsz in segs:
            self.mem[vaddr:vaddr + len(blob)] = blob
        if ram_init:
            for addr, blob in ram_init.items():
                self.mem[addr:addr + len(blob)] = blob
        self.x = [0] * 32
        self.x[2] = STACK_TOP
        self.pc = entry
        self.out = []
        self.line_marks = []   # (instructions so far, text of the line)
        self.count = 0
        self.tdq = 0
        self.pc_hits = {}
        self.exit_code = None
        self._line = []

    def run(self, max_instr=2_000_000_000):
        mem, x = self.mem, self.x
        hits = self.pc_hits
        pc = self.pc
        n = 0
        cache = {}
        while n < max_instr:
            d = cache.get(pc)
            if d is None:
                w = int.from_bytes(mem[pc:pc + 4], "little")
                d = self._decode(w)
                cache[pc] = d
            hits[pc] = hits.get(pc, 0) + 1
            n += 1
            op, rd, a, b, imm = d
            npc = pc + 4
            if op == 0:    # OP-IMM: (kind in imm tuple)
                k, iv = imm
                v = x[a]
                if k == 0: r = (v + iv) & M32
                elif k == 1: r = (v << iv) & M32
                elif k == 2: r = 1 if sx(v, 32) < iv else 0
                elif k == 3: r = 1 if v < (iv & M32) else 0
                elif k == 4: r = v ^ (iv & M32)
                elif k == 5: r = v >> iv
                elif k == 6: r = (sx(v, 32) >> iv) & M32
                elif k == 7: r = v | (iv & M32)
                else: r = v & (iv & M32)
                if rd: x[rd] = r
            elif op == 1:  # OP (R-type): imm = kind
                v1, v2 = x[a], x[b]
                k = imm
                if k == 0: r = (v1 + v2) & M32
                elif k == 1: r = (v1 - v2) & M32
                elif k == 2: r = (v1 << (v2 & 31)) & M32
                elif k == 3: r = 1 if sx(v1, 32) < sx(v2, 32) else 0
                elif k == 4: r = 1 if v1 < v2 else 0
                elif k == 5: r = v1 ^ v2
                elif k == 6: r = v1 >> (v2 & 31)
                elif k == 7: r = (sx(v1, 32) >> (v2 & 31)) & M32
                elif k == 8: r = v1 | v2
                elif k == 9: r = v1 & v2
                elif k == 10: r = (v1 * v2) & M32
                elif k == 11: r = ((sx(v1, 32) * sx(v2, 32)) >> 32) & M32
                elif k == 12: r = ((sx(v1, 32) * v2) >> 32) & M32
                elif k == 13: r = ((v1 * v2) >> 32) & M32
                elif k == 14:
                    s1, s2 = sx(v1, 32), sx(v2, 32)
                    if s2 == 0: r = M32
                    elif s1 == -(1 << 31) and s2 == -1: r = v1
                    else:
                        q = abs(s1) // abs(s2)
                        r = (q if (s1 < 0) == (s2 < 0) else -q) & M32
                elif k == 15: r = M32 if v2 == 0 else v1 // v2
                elif k == 16:
                    s1, s2 = sx(v1, 32), sx(v2, 32)
                    if s2 == 0: r = v1
                    elif s1 == -(1 << 31) and s2 == -1: r = 0
                    else:
                        rr = abs(s1) % abs(s2)
                        r = (rr if s1 >= 0 else -rr) & M32
                elif k == 17: r = v1 if v2 == 0 else v1 % v2
                elif k == 18: r = ((v1 << 1) + v2) & M32  # sh1add
                elif k == 19: r = ((v1 << 2) + v2) & M32  # sh2add
                else: r = ((v1 << 3) + v2) & M32           # sh3add
                if rd: x[rd] = r
            elif op == 2:  # LOAD: imm = (kind, offset)
                k, off = imm
                ad = (x[a] + off) & M32
                if k == 0: r = sx(mem[ad], 8) & M32
                elif k == 1: r = sx(mem[ad] | mem[ad + 1] << 8, 16) & M32
                elif k == 2: r = int.from_bytes(mem[ad:ad + 4], "little")
                elif k == 4: r = mem[ad]
                else: r = mem[ad] | mem[ad + 1] << 8
                if rd: x[rd] = r
            elif op == 3:  # STORE
                k, off = imm
                ad = (x[a] + off) & M32
                v = x[b]
                if k == 0: mem[ad] = v & 0xFF
                elif k == 1: mem[ad] = v & 0xFF; mem[ad + 1] = (v >> 8) & 0xFF
                else: mem[ad:ad + 4] = v.to_bytes(4, "little")
            elif op == 4:  # BRANCH
                k, off = imm
                v1, v2 = x[a], x[b]
                if k == 0: t = v1 == v2
                elif k == 1: t = v1 != v2
                elif k == 4: t = sx(v1, 32) < sx(v2, 32)
                elif k == 5: t = sx(v1, 32) >= sx(v2, 32)
                elif k == 6: t = v1 < v2
                else: t = v1 >= v2
                if t: npc = (pc + off) & M32
            elif op == 5:  # JAL
                if rd: x[rd] = npc
                npc = (pc + imm) & M32
            elif op == 6:  # JALR
                t = (x[a] + imm) & ~1 & M32
                if rd: x[rd] = npc
                npc = t
            elif op == 7:  # LUI
                if rd: x[rd] = imm
            elif op == 8:  # AUIPC
                if rd: x[rd] = (pc + imm) & M32
            elif op == 9:  # ECALL
                if x[17] == 1:
                    c = chr(x[10] & 0xFF)
                    self.out.append(c)
                    if c == "\n":
                        self.line_marks.append((n, "".join(self._line)))
                        self._line = []
                    else:
                        self._line.append(c)
                elif x[17] == 93:
                    self.exit_code = sx(x[10], 32)
                    pc = npc
                    break
                else:
                    raise RuntimeError(f"unknown ecall {x[17]} at {pc:#x}")
            elif op == 10:  # TDQ / TDQI (E6), imm = funct3; semantics in code/e6/ref_td.py
                cfg, v1, v2 = x[rd], x[a], x[b]
                if imm == 0:
                    qa, ra, r = v1, v2, sx(cfg, 16)
                    g, ash = cfg >> 20 & 0xFFF, cfg >> 16 & 15
                else:
                    base = cfg & 0x7FFF
                    qa, r = base + 2 * (v1 & 0xFFFF), sx(v1 >> 16, 16)
                    ra = 0 if v2 == 0xFF else base + 8 * v2
                    g, ash = cfg >> 19 & 0xFFF, cfg >> 15 & 15
                target = r
                if ra:
                    m = max(sx(mem[ra + 2 * k] | mem[ra + 2 * k + 1] << 8, 16) for k in range(4))
                    target += (m * g) >> 12
                q = sx(mem[qa] | mem[qa + 1] << 8, 16)
                v = (q + ((target - q) >> ash)) & 0xFFFF
                mem[qa] = v & 0xFF; mem[qa + 1] = v >> 8
                self.tdq += 1
            else:
                raise RuntimeError(f"bad instruction at {pc:#x}")
            pc = npc
        self.pc = pc
        self.count += n
        return self

    @staticmethod
    def _decode(w):
        opc = w & 0x7F
        rd, f3, rs1, rs2, f7 = (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31, (w >> 20) & 31, w >> 25
        if opc == 0x13:
            iv = sx(w >> 20, 12)
            if f3 == 0: return (0, rd, rs1, 0, (0, iv))
            if f3 == 1: return (0, rd, rs1, 0, (1, rs2))
            if f3 == 2: return (0, rd, rs1, 0, (2, iv))
            if f3 == 3: return (0, rd, rs1, 0, (3, iv))
            if f3 == 4: return (0, rd, rs1, 0, (4, iv))
            if f3 == 5: return (0, rd, rs1, 0, (6 if f7 == 0x20 else 5, rs2))
            if f3 == 6: return (0, rd, rs1, 0, (7, iv))
            return (0, rd, rs1, 0, (8, iv))
        if opc == 0x33:
            if f7 == 1:
                return (1, rd, rs1, rs2, 10 + f3)
            if f7 == 0x10 and f3 in (2, 4, 6):  # Zba
                return (1, rd, rs1, rs2, {2: 18, 4: 19, 6: 20}[f3])
            table = {(0, 0): 0, (0, 0x20): 1, (1, 0): 2, (2, 0): 3, (3, 0): 4, (4, 0): 5,
                     (5, 0): 6, (5, 0x20): 7, (6, 0): 8, (7, 0): 9}
            return (1, rd, rs1, rs2, table[(f3, f7)])
        if opc == 0x03:
            return (2, rd, rs1, 0, (f3, sx(w >> 20, 12)))
        if opc == 0x23:
            return (3, 0, rs1, rs2, (f3, sx(((w >> 25) << 5) | ((w >> 7) & 31), 12)))
        if opc == 0x63:
            off = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
            return (4, 0, rs1, rs2, (f3, sx(off, 13)))
        if opc == 0x6F:
            off = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
            return (5, rd, 0, 0, sx(off, 21))
        if opc == 0x67:
            return (6, rd, rs1, 0, sx(w >> 20, 12))
        if opc == 0x37:
            return (7, rd, 0, 0, w & 0xFFFFF000)
        if opc == 0x17:
            return (8, rd, 0, 0, w & 0xFFFFF000)
        if w == 0x73:
            return (9, 0, 0, 0, 0)
        if opc == 0x7B and f3 in (0, 1) and f7 == 0:  # TDQ / TDQI (E6)
            return (10, rd, rs1, rs2, f3)
        raise RuntimeError(f"unsupported instruction {w:#010x}")

    def by_function(self, elf):
        syms = symbols(elf)
        tally = {}
        for pc, c in self.pc_hits.items():
            name = "?"
            for addr, size, nm in syms:
                if addr <= pc < addr + max(size, 4):
                    name = nm
                    break
            tally[name] = tally.get(name, 0) + c
        return dict(sorted(tally.items(), key=lambda kv: -kv[1]))
