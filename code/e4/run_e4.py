"""E4 CPU stage: build every learner / baseline variant of pref.c, run each over many seeds on
QwenPU's reference RV32 machine (ref.py, by Divyansh Agrawal) with per-function token
attribution, and check every run's output byte for byte against the native build.

  vendor/QwenPU/.venv/bin/python -I code/e4/run_e4.py [--seeds 200] [--seed-start 1] [--tag _dev]
      [--workers 6] [--only a,b]

Writes results/e4/runs/<config>.json (one record per seed).
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "results" / "e4" / "runs"
sys.path.insert(0, str(HERE))
import refrun_e4  # noqa: E402

# name -> build flags. Primary set fixed before any run; "sweep" entries are secondary.
CONFIGS = {
    "random": ["-DALGO=0"],
    "fixed": ["-DALGO=1"],
    "oracle": ["-DALGO=4"],
    "ctxfree_ts": ["-DALGO=2", "-DCTX=0"],
    "ts": ["-DALGO=2"],
    "ts_d95": ["-DALGO=2", "-DDECAY=3891"],
    "ucb": ["-DALGO=3"],
    "ucb_d95": ["-DALGO=3", "-DDECAY=3891"],
    # sweep (secondary)
    "ts_d90": ["-DALGO=2", "-DDECAY=3686"],
    "ts_d98": ["-DALGO=2", "-DDECAY=4014"],
    "ts_d99": ["-DALGO=2", "-DDECAY=4055"],
    "ucb_c050": ["-DALGO=3", "-DUCB_C=128"],
    "ucb_c025": ["-DALGO=3", "-DUCB_C=64"],
    "ucb_c025_d95": ["-DALGO=3", "-DUCB_C=64", "-DDECAY=3891"],
    "ucb_c025_d98": ["-DALGO=3", "-DUCB_C=64", "-DDECAY=4014"],
}


def build(name: str) -> None:
    subprocess.run([str(HERE / "build.sh"), name, *CONFIGS[name]], check=True)


def one(job: tuple[str, int]) -> dict:
    name, seed = job
    elf = HERE / "bin" / f"{name}.elf"
    r = refrun_e4.run(str(elf), seed)
    r.pop("machine")
    native = subprocess.run([str(HERE / "bin" / f"{name}.native"), str(seed)],
                            capture_output=True, text=True, check=True).stdout
    r["native_match"] = native == r["out"]
    r["elf"] = f"code/e4/bin/{name}.elf"
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--tag", default="", help="suffix for the output file (e.g. _dev)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    names = args.only.split(",") if args.only else list(CONFIGS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        build(name)
    for name in names:
        t = time.time()
        jobs = [(name, s) for s in range(args.seed_start, args.seed_start + args.seeds)]
        with ProcessPoolExecutor(args.workers) as ex:
            runs = list(ex.map(one, jobs))
        bad = [r["seed"] for r in runs if not (r["native_match"] and r["halted"] and r["exit"] == 0)]
        meta = {"config": name, "flags": CONFIGS[name], "seeds": [args.seed_start, args.seed_start + args.seeds - 1],
                "command": "vendor/QwenPU/.venv/bin/python -I code/e4/run_e4.py " + " ".join(sys.argv[1:]),
                "mismatch_or_fault_seeds": bad}
        (OUT / f"{name}{args.tag}.json").write_text(json.dumps({"meta": meta, "runs": runs}))
        print(f"{name:14s} {len(runs)} runs  {time.time() - t:6.1f}s  native mismatches/faults: {bad}",
              flush=True)


if __name__ == "__main__":
    main()
