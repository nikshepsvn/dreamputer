"""Gate 3 (docs/e5/DESIGN.md §5): fix the H4 margin and the test n from DEV data only.

Inputs: eval.py output on A-dev for none, wrong and shuffled (same checkpoint). For each task
(T1, T2, T4) and control (wrong, shuffled): per-world paired differences (control - none) over
the decisions both conditions scored. Reported: discordance, decisions per world, the ICC of the
paired difference. Then a cluster-bootstrap simulation under a true effect of 0: resample dev
worlds (with their per-world differences centred on 0) to the planned test n, take the cluster
95% upper bound (mean + 1.96 SE, SE over worlds), and find the smallest margin (0.5-pt grid)
with P(upper < margin) >= 0.8. If that exceeds +5 points, try larger n (up to 1,000).

  python3 -I code/e5/power_gate.py --dev runs/eval_dev_s2 --out results/e5/power_gate.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

TASKS = ("T1", "T2", "T4")
NS = (300, 500, 700, 1000)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def per_world(none: list[dict], ctl: list[dict], task: str) -> list[list[int]]:
    """Paired per-decision differences (ctl - none) grouped by world; records align by order."""
    a = [r for r in none if r["kind"] == task]
    b = [r for r in ctl if r["kind"] == task]
    assert len(a) == len(b), (task, len(a), len(b))
    g: dict[int, list[int]] = defaultdict(list)
    for x, y in zip(a, b):
        assert x["wid"] == y["wid"]
        g[x["wid"]].append(int(y["ok"]) - int(x["ok"]))
    return list(g.values())


def icc(groups: list[list[int]]) -> float:
    """One-way ANOVA ICC(1) of the paired difference across worlds."""
    k = len(groups)
    n_tot = sum(len(g) for g in groups)
    grand = sum(sum(g) for g in groups) / n_tot
    ssb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in groups)
    ssw = sum(sum((v - sum(g) / len(g)) ** 2 for v in g) for g in groups)
    msb, msw = ssb / max(k - 1, 1), ssw / max(n_tot - k, 1)
    n0 = (n_tot - sum(len(g) ** 2 for g in groups) / n_tot) / max(k - 1, 1)
    den = msb + (n0 - 1) * msw
    return (msb - msw) / den if den > 0 else 0.0


def upper(sample: list[tuple[float, int]]) -> float:
    """Ratio mean over worlds (sum diff / decisions), cluster SE, mean + 1.96 SE."""
    S = sum(s for s, _ in sample)
    N = sum(n for _, n in sample)
    m = S / N
    k = len(sample)
    nbar = N / k
    var = sum((s - m * n) ** 2 for s, n in sample) / (k - 1) / (k * nbar ** 2)
    return m + 1.96 * var ** 0.5


def p_pass(groups: list[list[int]], n: int, margin: float, reps: int, rng) -> float:
    mean = sum(sum(g) for g in groups) / sum(len(g) for g in groups)
    centred = [(sum(g) - mean * len(g), len(g)) for g in groups]
    ok = 0
    for _ in range(reps):
        smp = [rng.choice(centred) for _ in range(n)]
        ok += upper(smp) < margin
    return ok / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True, help="eval.py output dir on A-dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    d = Path(a.dev)
    none = load(d / "none.jsonl")
    rng = random.Random(a.seed)
    res = {"dev": str(d), "reps": a.reps, "seed": a.seed, "rule": __doc__.split("\n\n")[1],
           "tasks": {}}
    worst_margin, chosen_n = 0.0, None
    for n in NS:
        need = 0.0
        rows = {}
        for ctl in ("wrong", "shuffled"):
            recs = load(d / f"{ctl}.jsonl")
            for task in TASKS:
                g = per_world(none, recs, task)
                flat = [v for x in g for v in x]
                margin = next((m / 200 for m in range(1, 41)
                               if p_pass(g, n, m / 200, a.reps, rng) >= 0.8), None)
                rows[f"{ctl}:{task}"] = {
                    "dev_worlds": len(g), "decisions": len(flat),
                    "decisions_per_world": round(len(flat) / len(g), 2),
                    "dev_mean_diff": round(sum(flat) / len(flat), 4),
                    "discordance": round(sum(v != 0 for v in flat) / len(flat), 4),
                    "icc": round(icc(g), 4), "margin_for_p80": margin}
                need = max(need, margin if margin is not None else 1.0)
        res["tasks"][str(n)] = rows
        if need <= 0.05:
            worst_margin, chosen_n = need, n
            break
        worst_margin = need
    res["test_n"] = chosen_n if chosen_n else NS[-1]
    res["margin"] = worst_margin
    res["margin_points"] = round(100 * worst_margin, 1)
    res["note"] = ("H4 margin = the largest per-(control, task) margin needed at test_n; "
                   "fixed before any test evaluation")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"test_n": res["test_n"], "margin_points": res["margin_points"]}))


if __name__ == "__main__":
    main()
