"""Run one E4 ELF on QwenPU's reference RV32 machine (chipformer.rv.ref, by Divyansh Agrawal)
with a seed written into cfg_seed (RAM 0x100), and attribute every trace token to the function
whose code produced it: L_* = learner, U_* = user simulator, the rest = harness (loop, logging,
the final report).

Each record's tokens are charged to the function holding the PC at which the record starts
(an R refresh record is charged to the code it refreshes into).

Usage (as a module from run_e4.py, or):
  vendor/QwenPU/.venv/bin/python -I code/e4/refrun_e4.py ELF SEED
"""
import bisect
import json
import subprocess
import sys

from chipformer.rv import elf, ref
from chipformer.rv import spec as S

NM = "/opt/homebrew/opt/llvm/bin/llvm-nm"
CFG_ADDR = 0x100


def symbols(path: str) -> tuple[list[int], list[str]]:
    rows = subprocess.run([NM, "-n", path], capture_output=True, text=True, check=True).stdout
    addrs, names = [], []
    for line in rows.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in "tT":
            addrs.append(int(parts[0], 16))
            names.append(parts[2])
    return addrs, names


def group(name: str) -> str:
    if name.startswith("L_"):
        return "learner"
    if name.startswith("U_"):
        return "user"
    return "harness"


def run(path: str, seed: int, ram_patch: dict[int, int] | None = None,
        max_records: int = 50_000_000) -> dict:
    addrs, names = symbols(path)
    m = ref.Machine.from_program(elf.program(path))
    m.ram[(CFG_ADDR - S.RAM_BASE) >> 2] = seed
    for idx, word in (ram_patch or {}).items():
        m.ram[idx] = word
    by_fn: dict[str, int] = {}
    ntok = 1  # GO
    records = 0
    while not m.halted and records < max_records:
        pc = m.pc
        i = bisect.bisect_right(addrs, pc) - 1
        fn = names[i] if i >= 0 else "?"
        k = len(m.record())
        by_fn[fn] = by_fn.get(fn, 0) + k
        ntok += k
        records += 1
    groups: dict[str, int] = {}
    for fn, k in by_fn.items():
        groups[group(fn)] = groups.get(group(fn), 0) + k
    return {"elf": path, "seed": seed, "halted": m.halted, "exit": m.exit_code,
            "fault": m.fault, "instructions": m.steps, "tokens": ntok,
            "tokens_by_group": groups, "tokens_by_fn": by_fn,
            "out": m.out.decode(errors="replace"), "machine": m}


def main() -> None:
    r = run(sys.argv[1], int(sys.argv[2]))
    r.pop("machine")
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__":
    main()
