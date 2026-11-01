"""Rebuild configs from the current pref.c and compare ref.py output and exact token counts with
the stored primary runs (guards against a source edit made after the primary run).

  vendor/QwenPU/.venv/bin/python -I code/e4/check_rebuild.py ts,ucb_c025 1-5
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refrun_e4  # noqa: E402
from run_e4 import CONFIGS  # noqa: E402

names = sys.argv[1].split(",")
lo, hi = map(int, sys.argv[2].split("-"))
for name in names:
    subprocess.run([str(HERE / "build.sh"), f"chk_{name}", *CONFIGS[name]], check=True)
    old = {r["seed"]: r for r in json.loads(
        (HERE.parent.parent / "results/e4/runs" / f"{name}.json").read_text())["runs"]}
    for seed in range(lo, hi + 1):
        r = refrun_e4.run(str(HERE / "bin" / f"chk_{name}.elf"), seed)
        same_out = r["out"] == old[seed]["out"]
        same_tok = r["tokens"] == old[seed]["tokens"]
        print(name, seed, f"output same={same_out} tokens same={same_tok} "
              f"({r['tokens']} vs {old[seed]['tokens']})", flush=True)
