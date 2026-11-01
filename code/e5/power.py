"""Power for E5's "does not help" bar (review E5-2): a pre-training simulation, not a result.

WITHDRAWN AS EVIDENCE (review E5-8): independent per-decision noise and 80% pair coupling give
~10% discordance and zero within-world ICC of the paired difference, which is optimistic. The
real margin comes from the dev-based power gate in docs/e5/DESIGN.md §5.

Model: n worlds x m decisions per world. Each world has a latent difficulty; a decision is correct
with prob sigmoid(base + world effect) under *none*, and under *wrong* with an added true effect
delta (in probability points, applied by shifting the logit). Paired: same worlds, same decisions;
the two conditions share the world effect and a per-decision effect (so discordance is moderate).
Statistic: mean per-decision accuracy difference (wrong - none), 95% upper bound by cluster
bootstrap over worlds. Bar: upper bound < margin.

  python3 -I code/e5/power.py [--json OUT]
"""
import argparse
import json
import math
import random


def sim(n, m, delta, sd_world, sd_dec, p0, rng, boots=400):
    logit = math.log(p0 / (1 - p0))
    diffs = []
    for _ in range(n):
        u = rng.gauss(0, sd_world)
        d = 0.0
        for _ in range(m):
            e = rng.gauss(0, sd_dec)
            r = rng.random()  # shared uniform: paired decisions
            a = r < 1 / (1 + math.exp(-(logit + u + e)))
            pb = min(max(1 / (1 + math.exp(-(logit + u + e))) + delta, 0.0), 1.0)
            b = r < pb if rng.random() < 0.8 else rng.random() < pb  # 80% coupled
            d += b - a
        diffs.append(d / m)
    est = sum(diffs) / n
    bs = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(boots))
    return est, bs[int(0.975 * boots)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    rng = random.Random(5)
    out = []
    for n, m in [(300, 1), (300, 20)]:
        for margin in (0.05, 0.03):
            for delta in (0.0, 0.05):
                reps = 200
                ok = sum(sim(n, m, delta, 1.0, 1.0, 0.5, rng)[1] < margin for _ in range(reps))
                out.append({"worlds": n, "decisions_per_world": m, "margin": margin,
                            "true_effect": delta, "p_pass": ok / reps, "reps": reps})
                print(out[-1], flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"assumptions": "p0=0.5, sd_world=1, sd_decision=1 (logit), 80% coupled "
                       "pairs, 400 cluster-bootstrap resamples, seed 5", "rows": out}, f, indent=1)


if __name__ == "__main__":
    main()
