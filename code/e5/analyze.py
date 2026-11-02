"""E5 pass bars (docs/e5/DESIGN.md §5) from eval.py outputs. Paired per-decision accuracy
differences, matched by question id, with a 95% percentile cluster bootstrap over worlds
(10,000 resamples, seed 5; stats.py, the same statistic the power gate simulates).

  H1  T4 binding subset, held-out worlds: correct - none >= +15 pts, CI above 0; and
      correct > B1 on that subset (sanity; B1 is near 0 there by definition).
      Reported beside it, no bar: correct vs condition 5 (text).
  H2  T2 held-out-mechanic pairs, seen and differing from the naive rules: correct - none
      >= +10, CI above 0
  H3  T2 (H2 pair set, and held-out-worlds T2): correct > B3, CI above 0
  H4  wrong - none and shuffled - none: upper CI < margin (power_gate.json) for all 12 tests;
      for S1, wrong - null and shuffled - null (review E5-20, user decision 2026-11-02), with
      the other base reported as a secondary (no bar)
  N1  T1 held-out worlds: correct - none >= +20, CI above 0
  N2  T1 held-out mechanic: correct - none CI above 0
H5 (text KL) comes from kl_check.py.

  python3 -I code/e5/analyze.py --world DIR --mech DIR [--b3-world F --b3-mech F] \
      [--text-world DIR] --gate results/e5/power_gate.json --model s2 --out results/e5/bars.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stats as ST  # noqa: E402

REPS = 10_000


def ci(a, b, kind, pred=lambda r: True, seed=5) -> dict:
    S, N = ST.paired(a, b, kind, pred)
    est, lo, hi = ST.boot_ci(S, N, REPS, np.random.default_rng(seed))
    return {"diff": round(float(est), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "worlds": len(S), "decisions": int(N.sum())}


def acc(recs, kind, pred=lambda r: True) -> dict:
    r = [x for x in recs if x["kind"] == kind and pred(x)]
    return {"n": len(r), "acc": round(sum(x["ok"] for x in r) / max(len(r), 1), 4)}


def binding(r) -> bool:
    return bool(r.get("binding"))


def h2_pred(r) -> bool:
    return bool(r.get("seen")) and bool(r.get("differs_naive"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True, help="eval dir on A-test-world (incl. b1)")
    ap.add_argument("--mech", required=True, help="eval dir on A-test-mech")
    ap.add_argument("--b3-world")
    ap.add_argument("--b3-mech")
    ap.add_argument("--text-world", help="condition-5 eval dir on A-test-world")
    ap.add_argument("--gate", required=True)
    ap.add_argument("--model", required=True, help="label in power_gate.json (s1 | s2)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gate = json.loads(Path(a.gate).read_text())
    g = gate["models"][a.model]
    margin, h4_base = g["margin"], g["base_cond"]  # review E5-20: S1 uses null
    conds = ("none", "correct", "wrong", "shuffled")
    opt = ("null",)
    W = {c: ST.load(Path(a.world) / f"{c}.jsonl") for c in conds}
    M = {c: ST.load(Path(a.mech) / f"{c}.jsonl") for c in conds}
    for c in opt:
        for d, ev in ((a.world, W), (a.mech, M)):
            if (Path(d) / f"{c}.jsonl").exists():
                ev[c] = ST.load(Path(d) / f"{c}.jsonl")
    if h4_base not in W or h4_base not in M:
        raise SystemExit(f"H4 for {a.model} needs {h4_base}.jsonl in both eval dirs")
    res: dict = {"model": a.model, "margin": margin, "h4_base": h4_base,
                 "test_n": gate["test_n"], "reps": REPS, "bars": {}}
    B = res["bars"]
    h1 = ci(W["none"], W["correct"], "T4", binding)
    b1p = Path(a.world) / "b1.jsonl"
    if b1p.exists():
        b1 = ST.load(b1p)
        h1["vs_b1"] = ci(b1, W["correct"], "T4", binding)
        h1["b1_acc"] = acc(b1, "T4", binding)
    if a.text_world:
        tx = ST.load(Path(a.text_world) / "text.jsonl")
        h1["correct_minus_text"] = ci(tx, W["correct"], "T4", binding)
    B["H1"] = {**h1, "pass": h1["diff"] >= 0.15 and h1["lo"] > 0
               and ("vs_b1" not in h1 or h1["vs_b1"]["lo"] > 0)}
    h2 = ci(M["none"], M["correct"], "T2", h2_pred)
    B["H2"] = {**h2, "pass": h2["diff"] >= 0.10 and h2["lo"] > 0}
    if a.b3_world and a.b3_mech:
        h3 = {"mech_H2_pairs": ci(ST.load(a.b3_mech), M["correct"], "T2", h2_pred),
              "world_T2": ci(ST.load(a.b3_world), W["correct"], "T2")}
        B["H3"] = {**h3, "pass": all(v["lo"] > 0 for v in h3.values())}
    def h4_tests(base: str) -> dict:
        return {f"{s}:{c}:{t}": ci(ev[base], ev[c], t) for s, ev in (("world", W), ("mech", M))
                for c in ("wrong", "shuffled") for t in ("T1", "T2", "T4")}
    h4 = h4_tests(h4_base)
    B["H4"] = {"base": h4_base, **h4, "pass": all(v["hi"] < margin for v in h4.values())}
    other = "none" if h4_base == "null" else "null"
    if other in W and other in M:  # secondary, no bar
        res["H4_secondary_vs_" + other] = h4_tests(other)
    n1 = ci(W["none"], W["correct"], "T1")
    B["N1"] = {**n1, "pass": n1["diff"] >= 0.20 and n1["lo"] > 0}
    n2 = ci(M["none"], M["correct"], "T1")
    B["N2"] = {**n2, "pass": n2["lo"] > 0}
    res["acc"] = {f"{s}:{c}:{t}": acc(ev[c], t) for s, ev in (("world", W), ("mech", M))
                  for c in ev for t in ("T1", "T2", "T4")}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v.get("pass") for k, v in B.items()}))


if __name__ == "__main__":
    main()
