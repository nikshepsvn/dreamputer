"""Exact trace-token cost of learning each world, on the QwenPU reference RV32 machine.

For every (world, dreams, seed) the native sweep found the episode at which the greedy policy
became reliable (solved_ep). Evaluation never touches the RNG, so a build with no per-episode
evaluation (EVAL=0) that trains for exactly solved_ep episodes repeats the same learning.
Its trace, from start to exit (including one final check and the policy printout), is the cost
of learning the skill on the machine inside the model.
"""
import json
import statistics
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
REPO = sys.argv[1]
SEEDS = range(1, 9)
NPLANS = [0, 5, 10, 20, 50]
MAZES = {0: "cliff 12x4", 1: "lava 8x5", 2: "lava 12x8"}
native = json.loads((HERE / "native_results.json").read_text())


def one(job):
    maze, npl, seed, eps = job
    elf = HERE / "bin" / f"cost_m{maze}_p{npl}_s{seed}.elf"
    subprocess.run([str(HERE / "build_rv.sh"), str(elf), f"-DMAZE={maze}", f"-DNPLAN={npl}",
                    f"-DSEED={seed}", f"-DEPISODES={eps}", "-DEVAL=0"], check=True)
    r = subprocess.run([sys.executable, "-I", str(HERE / "ref_tokens.py"), REPO, str(elf)],
                       capture_output=True, text=True, check=True).stdout
    last = r.strip().splitlines()[-1]
    stats = eval(last[last.index("{"):last.index("}") + 1])
    ok = "REACHED EXIT" in r
    return maze, npl, seed, eps, stats["tokens"], stats["instructions"], ok


# (dreamputer: __main__ guard added; macOS spawns pool workers, which re-run the module)
if __name__ == "__main__":
    jobs = []
    for maze in MAZES:
        for npl in NPLANS:
            runs = {r["seed"]: r for r in native[f"{maze}/{npl}"]["runs"]}
            for seed in SEEDS:
                jobs.append((maze, npl, seed, runs[seed]["solved_ep"] + 4))  # +4: the confirming episodes

    out = {}
    with ProcessPoolExecutor(2) as ex:
        for maze, npl, seed, eps, toks, ins, ok in ex.map(one, jobs):
            out.setdefault(f"{maze}/{npl}", []).append(
                {"seed": seed, "episodes": eps, "tokens": toks, "instructions": ins, "ok": ok})

    summary = {}
    for key, runs in out.items():
        maze, npl = map(int, key.split("/"))
        t = [r["tokens"] for r in runs]
        summary[key] = {"world": MAZES[maze], "dreams": npl, "n": len(runs),
                        "all_ok": all(r["ok"] for r in runs),
                        "median_tokens": statistics.median(t), "max_tokens": max(t),
                        "median_instructions": statistics.median(r["instructions"] for r in runs),
                        "median_minutes_at_3300": statistics.median(t) / 3300 / 60,
                        "median_minutes_at_5500": statistics.median(t) / 5500 / 60}
        s = summary[key]
        print(f"{s['world']:11s} dreams={npl:2d} ok={s['all_ok']} median tokens {s['median_tokens']:>10,.0f} "
              f"(max {s['max_tokens']:>10,}) = {s['median_minutes_at_3300']:.1f} min @3.3k tok/s, "
              f"{s['median_minutes_at_5500']:.1f} min @5.5k", flush=True)

    (HERE / "token_results.json").write_text(json.dumps({"runs": out, "summary": summary}, indent=1))
