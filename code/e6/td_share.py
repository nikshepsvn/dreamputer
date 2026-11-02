"""E6: share of trace tokens spent in dream() for the unfused seed-1 build of every sweep cell
(after td_sweep.py has built the ELFs). An upper bound on what any fused op confined to the
dream loop could save is 1 / (1 - share).

  vendor/QwenPU/.venv/bin/python -I code/e6/td_share.py   -> results/e6/dream_share.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import td_profile  # noqa: E402

ROOT = HERE.parent.parent
MAZES = {0: "cliff 12x4", 1: "lava 8x5", 2: "lava 12x8"}
out, detail = {}, {}
for maze, world in MAZES.items():
    for d in (0, 5, 10, 20, 50):
        p = td_profile.profile(str(HERE / "bin" / f"td_m{maze}_p{d}_s1_f0.elf"))
        dream = p["by_function"].get("dream", {"tokens": 0})["tokens"]
        out[f"{world}/{d}"] = dream / p["tokens"]
        detail[f"{world}/{d}"] = p
        print(world, d, f"{100 * dream / p['tokens']:.1f}%", flush=True)
(ROOT / "results" / "e6" / "dream_share.json").write_text(json.dumps(out, indent=1))
(ROOT / "results" / "e6" / "profile_s1_unfused.json").write_text(json.dumps(detail, indent=1))
