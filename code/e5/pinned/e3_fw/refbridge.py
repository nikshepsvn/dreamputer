"""Drive the E3 bridge firmware on QwenPU's reference machine (chipformer.rv.ref).

The text buffer is filled the way the circuit captures a tool call (bridge.py): row i
(TEXT_ADDR + 16 i, i = 1..CAP_MAX) holds the i-th token's bytes, NUL-padded to 16. Without the
Qwen3.5 tokenizer we split the call into token-like pieces (words, spaces, punctuation runs,
each at most 16 bytes); `bridge_session.py` does the same through bridge.Session with the real
tokenizer, token for token.

The tool response is read from the trace itself: every putchar is a BYTE record (values 256..259
are <tool_response>, </tool_response>, <think>, </think>).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from chipformer.rv import bridge as BR
from chipformer.rv import elf, ref
from chipformer.rv import spec as S

HERE = Path(__file__).parent
SPECIAL = {256: "<tool_response>", 257: "</tool_response>", 258: "<think>", 259: "</think>"}


def pieces(text: str) -> list[bytes]:
    out = []
    for m in re.finditer(r"[A-Za-z0-9_]+|\s+|[^A-Za-z0-9_\s]+", text):
        b = m.group().encode()
        out += [b[i:i + S.TEXT_ROW] for i in range(0, len(b), S.TEXT_ROW)]
    return out


def body_of(response: str) -> str:
    """The text between <tool_response>\\n and </tool_response>."""
    a = response.index("<tool_response>\n") + len("<tool_response>\n")
    return response[a:response.index("</tool_response>")]


class RefFirmware:
    """The ELF on ref.Machine, parked between calls. `call(text)` returns the tool response."""

    def __init__(self, build_dir: str | Path = HERE / "build") -> None:
        self.dir = Path(build_dir)
        self.info = json.loads((self.dir / "e3_bridge.json").read_text())
        self.m = ref.Machine.from_program(elf.program(self.dir / self.info["elf"]))
        toks = BR.park(self.m)
        self.boot_tokens = len(toks)
        self.trace_tokens = 0  # tokens of all calls so far (GO .. HALT each)
        self.instructions = 0
        self.last_stats: dict = {}

    def set_text(self, text: str) -> None:
        rows = [bytes(S.TEXT_ROW)] * S.TEXT_ROWS
        ps = pieces(text)
        assert len(ps) <= S.CAP_MAX, f"tool call too long: {len(ps)} pieces"
        for i, p in enumerate(ps):
            rows[i + 1] = p.ljust(S.TEXT_ROW, b"\0")
        self.m.text = rows

    def run(self, max_records: int = 10**8) -> tuple[str, list[int]]:
        m = self.m
        m.halted = False
        toks = m.run(max_records)
        assert m.halted and m.fault is None, (m.fault, m.out[-200:])
        out = []
        for t in toks:
            fam, p = S.family(t)
            if fam == "BYTE":
                out.append(SPECIAL.get(p, chr(p)) if p >= 256 else chr(p))
        st = ref.trace_stats(toks)
        self.trace_tokens += st["tokens"]
        self.instructions += st["instructions"]
        self.last_stats = st
        return "".join(out), toks

    def call(self, text: str) -> str:
        """`text`: the tool call's body (between <tool_call> and </tool_call>)."""
        self.set_text(text)
        resp, _ = self.run()
        return resp

    # skill blocks: the host side of save_skill / load_skill
    def read_block(self, addr: int, n: int) -> bytes:
        w0 = addr >> 2
        words = self.m.ram[w0:w0 + (n + 3) // 4]
        return b"".join(x.to_bytes(4, "little") for x in words)[:n]

    def write_block(self, addr: int, data: bytes) -> None:
        assert addr % 4 == 0
        data = data + bytes(-len(data) % 4)
        w0 = addr >> 2
        ram = self.m.ram
        for i in range(0, len(data), 4):
            ram[w0 + i // 4] = int.from_bytes(data[i:i + 4], "little")

    def skill_bytes(self) -> bytes:
        return self.read_block(self.info["skill_addr"], self.info["skill_bytes"])

    def stage(self, data: bytes) -> None:
        self.write_block(self.info["stage_addr"], data)
