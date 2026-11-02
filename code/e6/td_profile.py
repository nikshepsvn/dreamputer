"""E6: trace tokens and instructions per function (and per TDQ) of an ELF on ref_td.TdMachine.

  vendor/QwenPU/.venv/bin/python -I code/e6/td_profile.py ELF [--json OUT]

Runs the vendor ref.Machine logic (via TdMachine, which only adds TDQ) one record at a time and
charges each record's tokens to the function holding its PC (R refreshes to the next PC's).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT / "vendor" / "QwenPU", ROOT.parent.parent.parent / "vendor" / "QwenPU", HERE):
    sys.path.insert(0, str(p))

from chipformer.rv import elf, ref  # noqa: E402
from chipformer.rv import spec as S  # noqa: E402
import ref_td  # noqa: E402

NM = "/opt/homebrew/opt/llvm/bin/llvm-nm"


def functions(path: str) -> list[tuple[int, int, str]]:
    out = subprocess.run([NM, "-n", "-S", path], capture_output=True, text=True, check=True).stdout
    return [(int(f[0], 16), int(f[1], 16), f[3]) for f in map(str.split, out.splitlines())
            if len(f) == 4 and f[2] in "tT"]


def profile(path: str) -> dict:
    fns = functions(path)
    m = ref_td.TdMachine.from_program(elf.program(path))
    by_pc: dict[int, list[int]] = {}
    total = 1  # GO
    while not m.halted:
        pc = m.pc
        toks = m.record()
        total += len(toks)
        e = by_pc.setdefault(pc, [0, 0])
        e[0] += len(toks)
        e[1] += sum(1 for t in toks if S.family(t)[0] in S.FINAL and S.family(t)[0] != "R")
    tally: dict[str, list[int]] = {}
    for pc, (t, i) in by_pc.items():
        name = next((n for a, s, n in fns if a <= pc < a + max(s, 4)), "?")
        e = tally.setdefault(name, [0, 0])
        e[0] += t
        e[1] += i
    return {"elf": path, "tokens": total, "td_ops": m.n_td, "td_terminal": m.n_td_term,
            "by_function": {k: {"tokens": v[0], "instructions": v[1]}
                            for k, v in sorted(tally.items(), key=lambda kv: -kv[1][0])}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("elf")
    ap.add_argument("--json")
    a = ap.parse_args()
    r = profile(a.elf)
    print(json.dumps(r, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
