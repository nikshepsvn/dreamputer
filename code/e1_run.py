"""E1: run a learner ELF free on QwenPU's compiled chip layers (circuit executor) and check every
generated token against the reference machine (chipformer.rv.ref).

Modeled on QwenPU's guests/stories260k/storyrun.py (Divyansh Agrawal, MIT).

  python -I code/e1_run.py ELF [--vx] [--device cuda|cpu] [--exec fused|triton|compile|eager]
                           [--steps N] [--chunk N] [--json OUT]

--vx builds QwenPU's circuit (RV32IM+Zba + bignum + vector unit, the 13 layers in the
checkpoint); without it, the P2/P3 Qwenputer core. The learner uses no vector ops, so the
reference trace is the same either way.
"""
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import torch

from chipformer.rv import core, elf, fastexec, ref
from chipformer.rv import spec as S


def reference(path: str) -> tuple[list[int], dict, str]:
    m = ref.Machine.from_program(elf.program(path))
    toks = m.run(10**9)
    return toks, ref.trace_stats(toks), m.out.decode(errors="replace")


def make_runner(c, device: str, mode: str):
    if mode == "fused":
        from chipformer.rv import fusedexec
        return fusedexec.FreeRun3(c, 1, device)
    return fastexec.FreeRun(c, 1, device, compile_=mode == "compile", v2=mode == "triton")


def run_free(fr, n: int, chunk: int, want: list[int]) -> tuple[list[int], float, int | None]:
    """Generate n steps in chunks; stop at the first chunk containing a mismatch."""
    got: list[int] = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    bad = None
    while len(got) < n:
        part = [int(x) for x in np.asarray(fr.run(min(chunk, n - len(got)))[0])]
        start = len(got)
        got += part
        bad = next((i for i in range(start, len(got)) if got[i] != want[i + 1]), None)
        if bad is not None:
            break
        print(f"  {len(got):,}/{n:,} steps exact", flush=True)
    return got, time.time() - t, bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("elf")
    ap.add_argument("--vx", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--exec", default="fused", choices=("fused", "triton", "compile", "eager"))
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--json")
    args = ap.parse_args()

    sha = hashlib.sha256(open(args.elf, "rb").read()).hexdigest()
    t0 = time.time()
    want, st, out = reference(args.elf)
    print(f"reference: {st} in {time.time() - t0:.1f} s; output tail {out[-120:]!r}", flush=True)
    t0 = time.time()
    c = core.build(vx=args.vx)
    t_build = time.time() - t0
    fr = make_runner(c, args.device, args.exec)
    core.snapshot(c, ref.Machine.from_program(elf.program(args.elf)))
    fr.load(0, S.tok("GO"))
    if args.device != "cpu":
        fr.capture()
    print(f"circuit built in {t_build:.0f} s, runner ready in {time.time() - t0:.0f} s", flush=True)

    n = args.steps or len(want) - 1  # want[0] is GO
    got, dt, bad = run_free(fr, n, args.chunk, want)
    def text(toks: list[int]) -> str:
        return "".join(chr(S.family(x)[1]) for x in toks if S.family(x)[0] == "BYTE")

    gen, gen_ref = text(got), text(want[1:len(got) + 1])
    rec = {
        "elf": args.elf, "elf_sha256": sha, "vx": args.vx, "exec": args.exec,
        "device": torch.cuda.get_device_name() if args.device != "cpu" else platform.processor(),
        "ref_stats": st, "steps_requested": n, "steps_run": len(got), "exact": bad is None,
        "first_mismatch": None if bad is None else
        {"step": bad, "got": S.name(got[bad]), "want": S.name(want[bad + 1])},
        "seconds": round(dt, 3), "tok_per_s": round(len(got) / dt, 1),
        "output_matches_ref": gen == gen_ref, "output_bytes": len(gen),
        "full_run": len(got) == len(want) - 1, "output_full_matches_program": gen == out,
    }
    print(json.dumps(rec, indent=1), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
