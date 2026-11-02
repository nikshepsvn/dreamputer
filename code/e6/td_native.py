"""E6: native check over the full phase-1 sweep (3 worlds x 5 dream settings x 30 seeds,
300 episodes, per-episode evaluation on): the unfused learner vs the fused-op semantics in C
(learner.c FUSED=1 with -DNATIVE: the instruction as a C function). The whole stdout, which
includes every episode's evaluation, the final policy and an FNV-1a hash of the learned block
(-DPHASH), must be identical. Also checks the solved episodes against phase 1's native sweep.

  python3 -I code/e6/td_native.py [--out results/e6/td_native.json]
"""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BIN = HERE / "bin"
SEEDS = range(1, 31)
NPLANS = [0, 5, 10, 20, 50]
MAZES = {0: "cliff 12x4", 1: "lava 8x5", 2: "lava 12x8"}
EPISODES = 300
PHASE1 = json.loads((ROOT / "code" / "phase1" / "native_results.json").read_text())


def one(job: tuple[int, int, int]) -> dict:
    maze, npl, seed = job
    outs = {}
    for fused in (0, 1):
        exe = BIN / f"native_m{maze}_p{npl}_s{seed}_f{fused}"
        subprocess.run(["cc", "-O2", "-DNATIVE", "-DPHASH", f"-DMAZE={maze}", f"-DNPLAN={npl}",
                        f"-DEPISODES={EPISODES}", f"-DSEED={seed}", f"-DFUSED={fused}", "-o",
                        str(exe), str(HERE / "learner.c")], check=True)
        outs[fused] = subprocess.run([str(exe)], capture_output=True, text=True).stdout
        exe.unlink()
    line = next(x for x in outs[1].splitlines() if x.startswith("solved_at_episode")).split()
    ref = next(r for r in PHASE1[f"{maze}/{npl}"]["runs"] if r["seed"] == seed)
    return {"maze": maze, "dreams": npl, "seed": seed,
            "identical": outs[0] == outs[1],
            "stdout_sha256": hashlib.sha256(outs[1].encode()).hexdigest(),
            "phash": next(x for x in outs[1].splitlines() if x.startswith("phash")).split()[1],
            "solved_ep": int(line[1]), "steps_to_solve": int(line[3]),
            "matches_phase1": (int(line[1]), int(line[3])) == (ref["solved_ep"],
                                                               ref["steps_to_solve"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "e6" / "td_native.json"))
    args = ap.parse_args()
    BIN.mkdir(exist_ok=True)
    jobs = [(m, p, s) for m in MAZES for p in NPLANS for s in SEEDS]
    with ThreadPoolExecutor(4) as ex:
        runs = list(ex.map(one, jobs))
    summary = {"runs": len(runs), "identical": sum(r["identical"] for r in runs),
               "matches_phase1": sum(r["matches_phase1"] for r in runs),
               "solved": sum(r["solved_ep"] > 0 for r in runs)}
    print(summary)
    Path(args.out).write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
