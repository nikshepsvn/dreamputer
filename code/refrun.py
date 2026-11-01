"""Run an RV32 ELF on QwenPU's reference machine (chipformer.rv.ref) and print trace stats.

Usage: vendor/QwenPU/.venv/bin/python -I code/refrun.py ELF [--max N] [--json OUT]
"""
import argparse
import json
import time

from chipformer.rv import elf, ref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("elf")
    ap.add_argument("--max", type=int, default=10**9)
    ap.add_argument("--json")
    args = ap.parse_args()
    m = ref.Machine.from_program(elf.program(args.elf))
    t = time.time()
    toks = m.run(args.max)
    dt = time.time() - t
    st = ref.trace_stats(toks)
    rec = {"elf": args.elf, "seconds": round(dt, 2), "out": m.out.decode(errors="replace"), **st}
    print(json.dumps(rec, indent=1, default=str))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f, indent=1, default=str)


if __name__ == "__main__":
    main()
