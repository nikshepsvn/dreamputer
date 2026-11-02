"""Apply the sweep selection rule (code/e5/pod/sweep.sh): highest mean of T1, T2, T4 accuracy
on the first 100 A-dev worlds under the model's own condition; ties go to the smaller scale.

  python3 -I code/e5/select_lr.py results/e5/gpu/sweep_s2 s2 correct
"""
import json
import sys
from pathlib import Path


def main() -> None:
    d, mode, cond = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    rows = {}
    for s in ("0.25", "0.5", "1", "2", "4"):
        c = json.loads((d / f"sweep_{mode}_x{s}" / "eval_dev100" / "summary.json").read_text())
        r = c["conds"][cond]
        rows[s] = {"T1": r["T1"]["acc"], "T2": r["T2"]["acc"], "T4": r["T4"]["acc"],
                   "mean": round((r["T1"]["acc"] + r["T2"]["acc"] + r["T4"]["acc"]) / 3, 4)}
    best = max(rows, key=lambda s: (rows[s]["mean"], -float(s)))
    out = {"mode": mode, "cond": cond, "rule": __doc__.split("\n\n")[0], "rows": rows,
           "chosen_scale": float(best), "lr_lora": 1e-4 * float(best), "lr_proj": 1e-3 * float(best)}
    (d / "selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
