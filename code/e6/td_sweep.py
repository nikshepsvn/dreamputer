"""E6: the phase-1 token sweep, unfused vs fused (TDQ, TDQI) learner, on the reference machine.

For every (world, dreams, seed) of the phase-1 token sweep (3 worlds x 5 dream settings x 8
seeds; EVAL=0, EPISODES = solved_ep + 4 from the phase-1 native sweep):
  - build learner.c with FUSED=0, 1 (TDQ), 2 (TDQI) (code/e6/build_rv.sh)
  - run FUSED=0 on the unmodified QwenPU ref.Machine, the fused builds on ref_td.TdMachine
  - check: no fault, exit reached, same output bytes and exit code, and the learned block P
    (Q table, model, visit list) bit-identical to the unfused run; and the forked phase-1
    emulator (emu_td) agrees with the reference fork on instructions, output and op count
  - record trace tokens and instructions of both, and the TDQ counts

Usage (from the repo root; QwenPU on the path):
  PYTHONPATH=vendor/QwenPU:code/e6 vendor/QwenPU/.venv/bin/python -I code/e6/td_sweep.py \
      [--jobs 4] [--only MAZE/NPLAN/SEED] [--out results/e6/td_sweep.json]
(-I drops PYTHONPATH, so the script adds the two paths itself.)
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "vendor" / "QwenPU"), str(HERE)]
if not (ROOT / "vendor" / "QwenPU").exists():  # a worktree: vendor/ lives in the main checkout
    sys.path.insert(0, str(ROOT.parent.parent.parent / "vendor" / "QwenPU"))

from chipformer.rv import elf, ref  # noqa: E402
import emu_td  # noqa: E402
import ref_td  # noqa: E402

BIN = HERE / "bin"
NM = "/opt/homebrew/opt/llvm/bin/llvm-nm"
SEEDS = range(1, 9)
NPLANS = [0, 5, 10, 20, 50]
MAZES = {0: "cliff 12x4", 1: "lava 8x5", 2: "lava 12x8"}
NATIVE = json.loads((ROOT / "code" / "phase1" / "native_results.json").read_text())


def build(out: Path, maze: int, npl: int, seed: int, eps: int, fused: int) -> None:
    subprocess.run([str(HERE / "build_rv.sh"), str(out), f"-DMAZE={maze}", f"-DNPLAN={npl}",
                    f"-DSEED={seed}", f"-DEPISODES={eps}", "-DEVAL=0", f"-DFUSED={fused}"],
                   check=True, capture_output=True)


def persist_span(path: Path) -> tuple[int, int]:
    """(address, size) of the learned block P, from the symbol table."""
    for line in subprocess.run([NM, "-S", str(path)], capture_output=True, text=True,
                               check=True).stdout.splitlines():
        f = line.split()
        if len(f) == 4 and f[3] == "P":
            return int(f[0], 16), int(f[1], 16)
    raise RuntimeError(f"no symbol P in {path}")


def block(m: ref.Machine, addr: int, size: int) -> bytes:
    words = m.ram[addr // 4:(addr + size + 3) // 4]
    return b"".join(w.to_bytes(4, "little") for w in words)[addr % 4:addr % 4 + size]


def run(machine_cls, path: Path) -> tuple[ref.Machine, dict, float]:
    m = machine_cls.from_program(elf.program(str(path)))
    t = time.time()
    st = ref.trace_stats(m.run(max_records=10**9))
    return m, st, time.time() - t


VARIANTS = {0: "unfused", 1: "TDQ", 2: "TDQI"}


def one(job: tuple[int, int, int, int]) -> dict:
    maze, npl, seed, eps = job
    BIN.mkdir(exist_ok=True)
    rec: dict = {"world": MAZES[maze], "maze": maze, "dreams": npl, "seed": seed,
                 "episodes": eps}
    base = None
    for f, name in VARIANTS.items():
        path = BIN / f"td_m{maze}_p{npl}_s{seed}_f{f}.elf"
        build(path, maze, npl, seed, eps, f)
        m, st, secs = run(ref.Machine if f == 0 else ref_td.TdMachine, path)
        addr, size = persist_span(path)
        blk = block(m, addr, size)
        v = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "tokens": st["tokens"], "instructions": st["instructions"], "secs": round(secs, 1),
             "fault": m.fault, "exit": m.exit_code,
             "reached_exit": b"REACHED EXIT" in bytes(m.out),
             "block_sha256": hashlib.sha256(blk).hexdigest()}
        if f:
            v |= ref_td.td_counts(m)
            e = emu_td.Machine(str(path)).run()  # the phase-1 emulator, forked
            v["emu_instructions"] = e.count
            v["emu_matches_ref"] = (e.count == st["instructions"]
                                    and "".join(e.out).encode() == bytes(m.out)
                                    and e.tdq == m.n_td)
            v["identical_to_unfused"] = (bytes(m.out) == base[0] and m.exit_code == base[1]
                                         and (addr, size, blk) == base[2])
        else:
            base = (bytes(m.out), m.exit_code, (addr, size, blk))
        rec[name] = v
    return rec


def all_ok(r: dict) -> bool:
    return all(r[n]["fault"] is None and r[n]["reached_exit"] for n in VARIANTS.values()) and \
        all(r[n]["identical_to_unfused"] and r[n]["emu_matches_ref"] for n in ("TDQ", "TDQI"))


def jobs() -> list[tuple[int, int, int, int]]:
    out = []
    for maze in MAZES:
        for npl in NPLANS:
            runs = {r["seed"]: r for r in NATIVE[f"{maze}/{npl}"]["runs"]}
            for seed in SEEDS:
                out.append((maze, npl, seed, runs[seed]["solved_ep"] + 4))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", help="MAZE/NPLAN/SEED")
    ap.add_argument("--out", default=str(ROOT / "results" / "e6" / "td_sweep.json"))
    args = ap.parse_args()
    todo = jobs()
    if args.only:
        want = tuple(map(int, args.only.split("/")))
        todo = [j for j in todo if j[:3] == want]
    # longest first, so the pool finishes together
    todo.sort(key=lambda j: -(j[3] * (1 + j[1]) * (3 if j[0] == 2 else 1)))
    results = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(one, todo):
            u = r["unfused"]["tokens"]
            print(f"{r['world']:11s} d={r['dreams']:2d} s={r['seed']} tok {u:>9,}  "
                  f"TDQ {u / r['TDQ']['tokens']:.3f}x  TDQI {u / r['TDQI']['tokens']:.3f}x  "
                  f"ok={all_ok(r)}", flush=True)
            results.append(r)
    results.sort(key=lambda r: (r["maze"], r["dreams"], r["seed"]))
    Path(args.out).write_text(json.dumps({"command": sys.argv, "runs": results}, indent=1))


if __name__ == "__main__":
    main()
