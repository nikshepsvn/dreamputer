"""Native sweep: how many real steps until the greedy policy solves each world, by dream count."""
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
BIN = HERE / "bin"
SEEDS = range(1, 31)
NPLANS = [0, 5, 10, 20, 50]
MAZES = {0: "cliff 12x4", 1: "lava 8x5", 2: "lava 12x8"}
EPISODES = 300

results = {}
for maze in MAZES:
    for npl in NPLANS:
        exe = BIN / f"n_m{maze}_p{npl}"
        runs = []
        for seed in SEEDS:
            subprocess.run(["gcc", "-O2", "-DNATIVE", f"-DMAZE={maze}", f"-DNPLAN={npl}",
                            f"-DEPISODES={EPISODES}", f"-DSEED={seed}", "-o", str(exe),
                            str(HERE / "learner.c")], check=True)
            outp = subprocess.run([str(exe)], capture_output=True, text=True).stdout
            line = next(l for l in outp.splitlines() if l.startswith("solved_at_episode"))
            f = line.split()
            final_ok = "REACHED EXIT" in outp
            ret = next(l for l in outp.splitlines() if l.startswith("final:")).split()[2]
            runs.append({"seed": seed, "solved_ep": int(f[1]), "steps_to_solve": int(f[3]),
                         "final_ok": final_ok, "final_return": float(ret)})
        solved = [r for r in runs if r["solved_ep"] > 0]
        st = [r["steps_to_solve"] for r in solved]
        results[f"{maze}/{npl}"] = {
            "maze": MAZES[maze], "nplan": npl, "runs": runs,
            "solved": len(solved), "n": len(runs),
            "median_steps": statistics.median(st) if st else None,
            "median_episodes": statistics.median(r["solved_ep"] for r in solved) if solved else None,
            "final_ok": sum(r["final_ok"] for r in runs),
        }
        r = results[f"{maze}/{npl}"]
        print(f"{r['maze']:11s} dreams={npl:2d}  solved {r['solved']}/{r['n']}  "
              f"median real steps {r['median_steps']}  median episodes {r['median_episodes']}  "
              f"final ok {r['final_ok']}", flush=True)

(HERE / "native_results.json").write_text(json.dumps(results, indent=1))
