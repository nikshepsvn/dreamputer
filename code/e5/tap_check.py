"""E5 readout tap, prototype check (CPU only).

The computer's RAM lives in DeltaNet state: RAM word wi sits in key head h = (wi & 15) | (wi >> 12) << 4
of the ram tables, value head x = (wi >> 4) & 1, state row (key dim) (wi >> 5) & 127. Each row has
TWO 32-bit value blocks (QwenPU core.py "L7-8: RAM"; Divyansh Agrawal, MIT): block A, columns 2..33,
holds words written by SW; block B, columns 34..65, holds the word merged by SB/SH. The circuit's
read sums them (into = mem[(col - 2) % 32]), so the tap decodes bit i as (A_i + B_i) / A_BIT.
Reading block A alone is wrong for any word last written by a byte or halfword store (found by
@dp-e3-worlds on a full E3 run: 15 of 8,192 words wrong). A fixed-address read of K words is
still a fixed linear map of the state: no training, no circuit change.

This script checks, for one firmware build:
  1. native output == ref.py output (byte for byte), and the readout words ref.py leaves in RAM
     equal the ones the native build printed;
  2. the tap, applied to the circuit state that core.snapshot builds from ref.py's final machine,
     returns exactly those words;
  3. optionally (--exec N), the tap applied to a LIVE executor's state: run the circuit
     (fastexec eager, CPU) from GO for the whole trace and tap at the end.

  vendor/QwenPU/.venv/bin/python -I code/e5/tap_check.py ELF NATIVE [--exec] [--vx] [--json OUT]
"""
import argparse
import json
import subprocess
import time

import numpy as np

from chipformer.q35.ir import A_BIT
from chipformer.rv import core, elf, ref
from chipformer.rv import spec as S

READOUT_ADDR, K = 0x6F00, 32
RDO_MAGIC = 0x52444F31


def s32(w: int) -> int:
    return w - (1 << 32) if w & 0x80000000 else w


def ram_slot(wi: int) -> tuple[int, int, int]:
    """RAM word index -> (ram table, value head, state row)."""
    return (wi & 15) | (wi >> 12) << 4, (wi >> 4) & 1, (wi >> 5) & 127


def bits_to_word(vec, block_a_only: bool = False) -> int:
    """Block A (SW, cols 2..33) + block B (SB/SH merge, cols 34..65), as the circuit's read sums them.
    block_a_only reproduces the old (wrong) decode, kept only to measure what it got wrong."""
    v = np.asarray(vec, dtype=np.float64)
    bits = np.rint((v[2:34] + (0 if block_a_only else v[34:66])) / A_BIT).astype(int)
    assert set(bits.tolist()) <= {0, 1}, bits
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def tap_snapshot(c, words: range) -> list[int]:
    """Readout words from the snapshot (head init rows) of the circuit's ram tables."""
    out = []
    for wi in words:
        h, x, row = ram_slot(wi)
        init = c.tables[f"ram{h}"].init or [{}, {}]
        vec = init[x].get(row)
        out.append(0 if vec is None else bits_to_word(vec))
    return out


def tap_executor(ex, c, words: range, b: int = 0, block_a_only: bool = False) -> list[int]:
    """Readout words from a live fastexec.Executor's DeltaNet state (batch row b)."""
    where = {}
    for st in ex.steps:
        if isinstance(st, tuple):
            continue
        j = 0
        for n in st["heads"]:
            for x in range(len(n.vheads())):
                where[(id(n), x)] = (st, j)
                j += 1
    out = []
    for wi in words:
        h, x, row = ram_slot(wi)
        st, j = where[(id(c.tables[f"ram{h}"]), x)]
        out.append(bits_to_word(st["S"][b, j, row].double().cpu().numpy(), block_a_only))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("elf")
    ap.add_argument("native")
    ap.add_argument("--exec", action="store_true", help="also run the circuit (eager, CPU)")
    ap.add_argument("--vx", action="store_true", help="QwenPU's circuit (with the vector unit)")
    ap.add_argument("--json")
    a = ap.parse_args()
    words = range(READOUT_ADDR // 4, READOUT_ADDR // 4 + 2 + K)
    rec: dict = {"elf": a.elf, "vx": a.vx}

    nat = subprocess.run([a.native], capture_output=True, text=True).stdout
    m = ref.Machine.from_program(elf.program(a.elf))
    toks = m.run(10**9)
    out = bytes(m.out).decode()
    rec["ref_stats"] = ref.trace_stats(toks)
    rec["native_eq_ref_output"] = nat == out
    printed = [int(v) for v in nat.split("READOUT")[1].split()]
    in_ram = [s32(m.ram[wi]) for wi in words]
    rec["readout"] = in_ram
    rec["ref_ram_eq_native_printed"] = in_ram == printed
    rec["magic_ok"] = in_ram[0] == s32(RDO_MAGIC)

    t = time.time()
    c = core.build(vx=a.vx)
    rec["circuit_build_s"] = round(time.time() - t, 1)
    core.snapshot(c, m)
    rec["snapshot_tap_eq_ref_ram"] = [s32(w) for w in tap_snapshot(c, words)] == in_ram

    if a.exec:
        import torch

        from chipformer.rv import fastexec

        core.snapshot(c, ref.Machine.from_program(elf.program(a.elf)))  # the program's start
        fr = fastexec.FreeRun(c, 1, "cpu", compile_=False)
        fr.load(0, S.tok("GO"))
        n = len(toks) - 1
        t = time.time()
        with torch.no_grad():
            got = [int(x) for x in np.asarray(fr.run(n)[0])]
        rec["exec_s"] = round(time.time() - t, 1)
        rec["exec_steps"] = n
        bad = next((i for i in range(n) if got[i] != toks[i + 1]), None)
        rec["exec_exact"] = bad is None
        rec["exec_first_mismatch"] = bad
        rec["exec_tap_eq_ref_ram"] = [s32(w) for w in tap_executor(fr.ex, c, words)] == in_ram
        allw = range(S.RAM_WORDS)  # every RAM word, not just the readout (catches SB/SH words)
        tapped = tap_executor(fr.ex, c, allw)
        bad_w = [wi for wi in allw if tapped[wi] != m.ram[wi] & 0xFFFFFFFF]
        rec["exec_full_ram_words"] = len(allw)
        rec["exec_full_ram_wrong"] = len(bad_w)
        rec["exec_full_ram_first_wrong"] = bad_w[:20]
        old = tap_executor(fr.ex, c, allw, block_a_only=True)
        rec["exec_full_ram_wrong_block_a_only"] = sum(old[wi] != m.ram[wi] & 0xFFFFFFFF for wi in allw)

    print(json.dumps(rec, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
