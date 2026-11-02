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

Review E5-20 (user decision 2026-11-02): S1's "none" is base Qwen by construction, so S1's H4
compares against "null" (a valid skill with every value 0); every other model keeps "none".
Each model under H4 gets its own margin; the test n is shared.

  python3 -I code/e5/power_gate.py --model s2 DEV_S2 DEV_S2/none.jsonl \
      --model s1 DEV_S1 DEV_S1_NULL/null.jsonl --out results/e5/power_gate.json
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
    ap.add_argument("--model", nargs=3, action="append", required=True,
                    metavar=("LABEL", "CTL_DIR", "BASE_JSONL"),
                    help="one model under H4: dir with wrong/shuffled.jsonl on A-dev, and the "
                         "primary comparison's base (none.jsonl; null.jsonl for S1, review E5-20)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--inner", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    models = {}
    for label, d, base in a.model:
        ref = ST.load(Path(base))
        ctls = {c: ST.load(Path(d) / f"{c}.jsonl") for c in CTLS}
        S, N, cols, info = dev_matrix(ref, ctls)
        models[label] = {"S": S, "N": N, "res": {
            "ctl_dir": d, "base": base, "base_cond": Path(base).stem, "statistics": cols,
            "per_statistic": info, "tried": {}}}
    rng = np.random.default_rng(a.seed)
    res = {"reps": a.reps, "inner": a.inner, "seed": a.seed, "models": {}}
    chosen = None
    for n in NS:
        ok = True
        for label, m in models.items():
            mx = simulate(m["S"], m["N"], n, a.reps, a.inner, rng)
            margin = float(np.quantile(mx, 0.8))
            m["res"]["tried"][str(n)] = {"margin_p80_joint": round(margin, 4),
                                         "max_upper_quantiles": [round(float(q), 4) for q in
                                                                 np.quantile(mx, [0.5, 0.8, 0.95])]}
            print(label, n, m["res"]["tried"][str(n)], flush=True)
            ok &= margin <= 0.05
        if ok:
            chosen = n
            break
    res["test_n"] = chosen or NS[-1]
    for label, m in models.items():
        mg = m["res"]["tried"][str(res["test_n"])]["margin_p80_joint"]
        res["models"][label] = {**m["res"], "margin": mg, "margin_points": round(100 * mg, 1)}
    res["rule"] = ("per model, margin = 80th percentile, over simulated null replicates, of the "
                   "maximum of its 12 H4 upper bounds; test n = smallest in (300, 500, 700, 1000) "
                   "with every model's margin <= 5 points, else n = 1000 and the margins it needs")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"test_n": res["test_n"],
                      **{k: v["margin_points"] for k, v in res["models"].items()}}))


if __name__ == "__main__":
    main()
