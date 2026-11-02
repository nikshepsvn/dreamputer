"""KD weight selection (documented deviation, docs/e5/DESIGN.md §3.1). Rule, fixed before any KD
run: for lambda in (0.3, 1, 3), S2 trained on 10% of A-train (600 worlds, 2 epochs, design lrs
LoRA 1e-4 / P 1e-3) is measured on generic_text.py's SELECT set (never the H5 prompts). The
chosen lambda is the smallest with (a) mean KL(base || model, r = 0) <= 0.02 nats and top-1
agreement >= 0.97 on that set; if none qualifies, the largest. The same lambda is used for all
four models (S1, S2, condition 5, B2).

  python -I code/e5/select_kd.py runs/kd_sel   (reads runs/kd_sel/lam_*/select_kl.json)
"""
import json
import sys
from pathlib import Path

LAMS = (0.3, 1.0, 3.0)


def main() -> None:
    d = Path(sys.argv[1])
    rows = {}
    for lam in LAMS:
        r = json.loads((d / f"lam_{lam}" / "select_kl.json").read_text())
        rows[str(lam)] = {k: round(r[k], 5) for k in ("a_kl_mean", "a_top1_mean", "b_kl_mean",
                                                       "b_top1_mean")}
    ok = [lam for lam in LAMS if rows[str(lam)]["a_kl_mean"] <= 0.02
          and rows[str(lam)]["a_top1_mean"] >= 0.97]
    chosen = min(ok) if ok else max(LAMS)
    out = {"rule": __doc__.split("\n\n")[0], "rows": rows, "qualifying": ok, "chosen": chosen}
    (d / "selection.json").write_text(json.dumps(out, indent=1))
    (d.parent / "LAMBDA").write_text(f"{chosen}\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
