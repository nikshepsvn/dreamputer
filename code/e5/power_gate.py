"""Gate 3 (docs/e5/DESIGN.md §5): fix the H4 margin and the test n from DEV data only.

H4 passes only if ALL 12 tests pass (wrong and shuffled, minus none; T1, T2, T4; held-out
worlds and held-out mechanic), so the margin is chosen for the JOINT pass probability (review
E5-14). Inputs: eval.py output on A-dev for none, wrong, shuffled (same checkpoint).

Per dev world, the 6 paired statistics (2 controls x 3 tasks; sum of control.ok - none.ok and
the decision count, matched by question id) are kept together, so their correlation survives.
Each statistic is centred on a true effect of 0. One simulation replicate draws n worlds with
replacement twice (one set per test split; dev is the only data, so both splits are modelled
on it), computes all 12 upper bounds with the same statistic analyze.py uses (stats.boot_ci:
percentile cluster bootstrap; here with --inner resamples instead of 10,000, for time), and
records their maximum. H4 passes at margin m iff that maximum < m, so the margin for
P(joint pass | all nulls true) >= 0.8 is the 80th percentile of the maximum. If it exceeds
+5 points, the next n (500, 700, 1,000) is tried.

Also reported per statistic: dev mean difference, discordance, decisions per world, ICC(1).

  python3 -I code/e5/power_gate.py --dev runs/s2_full/eval_dev --out results/e5/power_gate.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stats as ST  # noqa: E402

TASKS = ("T1", "T2", "T4")
CTLS = ("wrong", "shuffled")
NS = (300, 500, 700, 1000)


def icc(none: list[dict], ctl: list[dict], kind: str) -> tuple[float, float]:
    """ICC(1) of the per-decision paired difference across worlds, and the discordance."""
    ck = {ST.key(r): r for r in ctl if r["kind"] == kind}
    g: dict[int, list[int]] = {}
    for r in none:
        if r["kind"] == kind:
            g.setdefault(r["wid"], []).append(int(ck[ST.key(r)]["ok"]) - int(r["ok"]))
    groups = list(g.values())
    flat = [v for x in groups for v in x]
    k, n_tot = len(groups), len(flat)
    grand = sum(flat) / n_tot
    ssb = sum(len(x) * (sum(x) / len(x) - grand) ** 2 for x in groups)
    ssw = sum(sum((v - sum(x) / len(x)) ** 2 for v in x) for x in groups)
    msb, msw = ssb / max(k - 1, 1), ssw / max(n_tot - k, 1)
    n0 = (n_tot - sum(len(x) ** 2 for x in groups) / n_tot) / max(k - 1, 1)
    den = msb + (n0 - 1) * msw
    return ((msb - msw) / den if den > 0 else 0.0), sum(v != 0 for v in flat) / n_tot


def dev_matrix(none, ctls) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    cols, S, N, info = [], [], [], {}
    for c in CTLS:
        for t in TASKS:
            s, n = ST.paired(none, ctls[c], t)
            cols.append(f"{c}:{t}")
            S.append(s)
            N.append(n)
            r, disc = icc(none, ctls[c], t)
            info[f"{c}:{t}"] = {"dev_worlds": len(s), "decisions": int(n.sum()),
                                "decisions_per_world": round(float(n.mean()), 2),
                                "dev_mean_diff": round(float(s.sum() / n.sum()), 4),
                                "discordance": round(disc, 4), "icc": round(r, 4)}
    return np.stack(S, 1), np.stack(N, 1), cols, info


def simulate(S, N, n: int, reps: int, inner: int, rng) -> np.ndarray:
    """Max over the 12 tests of the 95% upper bound, per replicate, under centred nulls."""
    mean = S.sum(0) / N.sum(0)
    Sc = S - mean * N  # true effect 0 for every statistic
    out = np.empty(reps)
    for r in range(reps):
        m = -np.inf
        for _split in range(2):
            idx = rng.integers(0, len(Sc), size=n)
            _, _, hi = ST.boot_ci(Sc[idx], N[idx], inner, rng)
            m = max(m, float(hi.max()))
        out[r] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True, help="eval.py output dir on A-dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--inner", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    d = Path(a.dev)
    none = ST.load(d / "none.jsonl")
    ctls = {c: ST.load(d / f"{c}.jsonl") for c in CTLS}
    S, N, cols, info = dev_matrix(none, ctls)
    rng = np.random.default_rng(a.seed)
    res = {"dev": str(d), "reps": a.reps, "inner": a.inner, "seed": a.seed, "statistics": cols,
           "per_statistic": info, "tried": {}}
    chosen = None
    for n in NS:
        mx = simulate(S, N, n, a.reps, a.inner, rng)
        margin = float(np.quantile(mx, 0.8))
        res["tried"][str(n)] = {"margin_p80_joint": round(margin, 4),
                                "max_upper_quantiles": [round(float(q), 4) for q in
                                                        np.quantile(mx, [0.5, 0.8, 0.95])]}
        print(n, res["tried"][str(n)], flush=True)
        if margin <= 0.05:
            chosen = (n, margin)
            break
    if chosen is None:
        chosen = (NS[-1], res["tried"][str(NS[-1])]["margin_p80_joint"])
    res["test_n"], res["margin"] = chosen[0], round(chosen[1], 4)
    res["margin_points"] = round(100 * chosen[1], 1)
    res["rule"] = ("margin = 80th percentile, over simulated null replicates, of the maximum of "
                   "the 12 H4 upper bounds; smallest n in (300, 500, 700, 1000) with margin <= "
                   "5 points, else n = 1000 and the margin it needs")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"test_n": res["test_n"], "margin_points": res["margin_points"]}))


if __name__ == "__main__":
    main()
