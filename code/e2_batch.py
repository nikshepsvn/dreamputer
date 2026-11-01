"""E2: B independent learners side by side on the circuit executor's batch dimension.

Row r runs ELF r (a different seed). Each row gets its own snapshot (core.snapshot, then
load(row)), the whole batch runs free for the longest row's trace length, and every row is
checked against its own reference trace up to its HALT (tokens a row makes after its HALT are
not checked or counted as useful).

  python -I code/e2_batch.py ELF [ELF ...] --batch B [--exec fused|triton] [--json OUT]
"""
import argparse
import json
import time

import numpy as np
import torch

from chipformer.rv import core, elf, fastexec, ref
from chipformer.rv import spec as S


def runner(c, batch: int, mode: str):
    if mode == "fused":
        from chipformer.rv import fusedexec
        return fusedexec.FreeRun3(c, batch, "cuda")
    return fastexec.FreeRun(c, batch, "cuda", compile_=False, v2=True)


def first_bad(got: np.ndarray, want: list[int]) -> int | None:
    """First step where a row's tokens differ from want[1:] (want[0] is GO)."""
    w = np.asarray(want[1:], dtype=np.int64)
    diff = np.nonzero(got[: len(w)] != w)[0]
    return int(diff[0]) if len(diff) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("elfs", nargs="+")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--exec", default="fused", choices=("fused", "triton"))
    ap.add_argument("--vx", action="store_true")
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--json")
    args = ap.parse_args()
    paths = args.elfs[: args.batch]
    assert len(paths) == args.batch, "need one ELF per row"

    progs = [elf.program(p) for p in paths]
    wants = [ref.Machine.from_program(p).run(10**9) for p in progs]
    n = max(len(w) for w in wants) - 1
    c = core.build(vx=args.vx)
    fr = runner(c, args.batch, args.exec)
    for row, p in enumerate(progs):
        core.snapshot(c, ref.Machine.from_program(p))
        fr.load(row, S.tok("GO"))
    fr.capture()
    torch.cuda.synchronize()

    parts, t0 = [], time.time()
    done = 0
    while done < n:
        k = min(args.chunk, n - done)
        parts.append(np.asarray(fr.run(k)))  # [B, k]
        done += k
    dt = time.time() - t0
    got = np.concatenate(parts, 1)

    rows = []
    for r, (p, w) in enumerate(zip(paths, wants)):
        bad = first_bad(got[r], w)
        rows.append({"elf": p, "trace_tokens": len(w) - 1, "exact": bad is None,
                     "first_mismatch": None if bad is None else
                     {"step": bad, "got": S.name(int(got[r, bad])), "want": S.name(w[bad + 1])}})
    useful = sum(r["trace_tokens"] for r in rows)
    import sys

    import triton

    rec = {"batch": args.batch, "exec": args.exec, "vx": args.vx,
           "command": " ".join(sys.argv), "torch": torch.__version__,
           "cuda": torch.version.cuda, "triton": triton.__version__,
           "device": torch.cuda.get_device_name(), "steps": n, "seconds": round(dt, 3),
           "ms_per_step": round(dt / n * 1e3, 4),
           "row_tok_per_s": round(n / dt, 1),            # one learner's speed
           "total_tok_per_s": round(args.batch * n / dt, 1),  # all rows, incl. after HALT
           "useful_tok_per_s": round(useful / dt, 1),    # only tokens up to each row's HALT
           "all_exact": all(r["exact"] for r in rows), "rows": rows}
    print(json.dumps({k: v for k, v in rec.items() if k != "rows"}, indent=1), flush=True)
    bad_rows = [r for r in rows if not r["exact"]]
    if bad_rows:
        print("MISMATCH rows:", json.dumps(bad_rows[:5], indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
