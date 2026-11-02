"""Read RAM words straight out of a live circuit executor's DeltaNet state (review E3-9).

The mapping is E5's (code/e5/tap_check.py on worktree-dp-e5-design), from QwenPU's
core.snapshot (Divyansh Agrawal, MIT). RAM word wi sits in table ram{h},
h = (wi & 15) | (wi >> 12) << 4, value head x = (wi >> 4) & 1, state row (wi >> 5) & 127, as 32
bits, each A_BIT * bit. A row has two 32-bit blocks (core.py, "L7-8: RAM"): columns 2..33
hold words written by SW, columns 34..65 the merged word written by SB/SH; the circuit's read
sums the two (outs into mem[(col - 2) % 32]). So a word is block A + block B. Reading block A
only (as in E5's prototype) gets byte-stored words wrong; circuit_tap_selftest.json shows both
decodings on the budget-3 dry-run practice program run to HALT (3 moves, 19
non-zero skill-block words; the 800-move read-backs come from gpu_practice.py on the GPU). Works for fastexec.Executor (eager) and
tritonexec.Executor2 (Triton): both keep each head step's state as st["S"][batch, j, row, col].

Self-test (CPU, small): run the circuit for a short prefix ending on a record boundary, tap ALL
8,192 RAM words, compare with ref.py's RAM after the same records.
  vendor/QwenPU/.venv/bin/python -I code/e3/circuit_tap.py ELF [--records 400] [--vx] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from chipformer.q35.ir import A_BIT
from chipformer.rv import spec as S


def ram_slot(wi: int) -> tuple[int, int, int]:
    """RAM word index -> (ram table index, value head, state row)."""
    return (wi & 15) | (wi >> 12) << 4, (wi >> 4) & 1, (wi >> 5) & 127


def bits_to_word(vec, blocks: str = "AB") -> int:
    v = np.asarray(vec, dtype=np.float64)
    s = v[2:34] + (v[34:66] if blocks == "AB" else 0)
    bits = np.rint(s / A_BIT).astype(int)
    if not set(bits.tolist()) <= {0, 1}:
        raise ValueError(f"not a clean bit row: {bits.tolist()}")
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def head_index(ex) -> dict:
    """(id(table node), value head) -> (step, j) for either executor."""
    where = {}
    for st in ex.steps:
        if not isinstance(st, dict) or "heads" not in st:
            continue  # ffn steps (tuples in Executor, {"kind": "ffn"} in Executor2)
        j = 0
        for n in st["heads"]:
            for x in range(len(n.vheads())):
                where[(id(n), x)] = (st, j)
                j += 1
    return where


def tap_words(ex, c, words, row: int = 0, blocks: str = "AB") -> list[int]:
    where = head_index(ex)
    out = []
    for wi in words:
        h, x, r = ram_slot(wi)
        st, j = where[(id(c.tables[f"ram{h}"]), x)]
        out.append(bits_to_word(st["S"][row, j, r].double().cpu().numpy(), blocks))
    return out


def tap_bytes(ex, c, addr: int, n: int, row: int = 0) -> bytes:
    w0 = addr >> 2
    ws = tap_words(ex, c, range(w0, w0 + (n + 3) // 4), row)
    return b"".join(w.to_bytes(4, "little") for w in ws)[:n]


def main() -> None:
    import torch

    from chipformer.rv import core, elf, fastexec, ref

    ap = argparse.ArgumentParser()
    ap.add_argument("elf")
    ap.add_argument("--records", type=int, default=0, help="0 = run to HALT")
    ap.add_argument("--vx", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    m = ref.Machine.from_program(elf.program(a.elf))
    toks = [S.tok("GO")]
    count = 0
    while not m.halted and (a.records == 0 or count < a.records):
        toks += m.record()
        count += 1
    n = len(toks) - 1
    t0 = time.time()
    c = core.build(vx=a.vx)
    core.snapshot(c, ref.Machine.from_program(elf.program(a.elf)))
    fr = fastexec.FreeRun(c, 1, "cpu", compile_=False)
    fr.load(0, S.tok("GO"))
    with torch.no_grad():
        got = [int(x) for x in np.asarray(fr.run(n)[0])]
    bad = next((i for i in range(n) if got[i] != toks[i + 1]), None)
    tapped = tap_words(fr.ex, c, range(S.RAM_WORDS))
    diff = [i for i in range(S.RAM_WORDS) if tapped[i] != m.ram[i]]
    try:
        a_only = tap_words(fr.ex, c, range(S.RAM_WORDS), blocks="A")
        diff_a = [i for i in range(S.RAM_WORDS) if a_only[i] != m.ram[i]]
    except ValueError as e:
        diff_a = [f"not clean bits: {e}"]
    rec = {"elf": a.elf, "vx": a.vx, "records": a.records, "steps": n, "exact": bad is None,
           "first_mismatch": bad, "ram_words": S.RAM_WORDS,
           "nonzero_ram_words": sum(1 for w in m.ram if w),
           "nonzero_skill_block_words": sum(1 for w in m.ram[0x3000 // 4:(0x3000 + 4840) // 4] if w),
           "halted": m.halted,
           "tap_equals_ref_ram": not diff, "differing_words": diff[:20],
           "block_A_only_differing_words": diff_a[:20],
           "skill_block_tap_equals_ref": tapped[0x3000 // 4:(0x3000 + 4840) // 4]
                                        == m.ram[0x3000 // 4:(0x3000 + 4840) // 4],
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(rec, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
