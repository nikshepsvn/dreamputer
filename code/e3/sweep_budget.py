"""How much practice does the inner learner need? Sweep on the DEV split only (the test split is
not used to choose anything), with the bit-exact mirror (verify_ref.py checks it equals the
RV32 build on ref.py).

  python3 -I code/e3/sweep_budget.py [--split dev] [--seeds 5] [--out results/e3/budget_sweep_dev.json]

Per (budget, dreams): fraction of (world, seed) runs whose learned greedy route reaches the goal,
and whose route is optimal (length = BFS optimum).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror as M  # noqa: E402
import worlds as WL  # noqa: E402

ROOT = HERE.parents[1]


def run(ws: list[WL.World], budget: int, dreams: int, seeds: int) -> dict:
    fw = M.Firmware(ws, 0, 0)
    ok = optimal = 0
    per_world = {}
    for w in ws:
        fw.select(w)
        wins = 0
        for seed in range(1, seeds + 1):
            fw.practice(budget, dreams, seed, 0)
            res, n = fw.evaluate()
            ok += res == 1
            wins += res == 1
            optimal += res == 1 and n == w.meta["opt_len"]
        per_world[w.wid] = wins
    n = len(ws) * seeds
    return {"budget": budget, "dreams": dreams, "runs": n, "route_reaches_goal": ok / n,
            "route_optimal": optimal / n, "per_world_wins": per_world}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budgets", default="50,100,200,300,400,600,800,1200")
    ap.add_argument("--dreams", default="0,10")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ws = WL.load_split(ROOT / "results" / "e3" / "worlds" / f"{args.split}.jsonl")
    rows = []
    for d in map(int, args.dreams.split(",")):
        for b in map(int, args.budgets.split(",")):
            r = run(ws, b, d, args.seeds)
            rows.append(r)
            print(f"dreams {d:3d} budget {b:5d}: reaches goal {r['route_reaches_goal']:.3f}, "
                  f"optimal {r['route_optimal']:.3f}  (n={r['runs']})", flush=True)
    out = args.out or str(ROOT / "results" / "e3" / f"budget_sweep_{args.split}.json")
    Path(out).write_text(json.dumps({"command": " ".join(sys.argv), "split": args.split,
                                     "seeds": list(range(1, args.seeds + 1)), "rows": rows},
                                    indent=1) + "\n")


if __name__ == "__main__":
    main()
