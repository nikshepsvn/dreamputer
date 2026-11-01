"""E5 pass bars (docs/e5/DESIGN.md §5), from eval.py outputs. Paired per-decision accuracy
differences with a 95% cluster bootstrap over worlds (10,000 resamples, seed 5).

  H1  T4 binding subset, held-out worlds: correct - none >= +15 pts, CI above 0
  H2  T2 held-out-mechanic pairs, seen and differing from the naive rules: correct - none >= +10, CI > 0
  H3  T2 (H2 pair set, and held-out-worlds T2): correct > B3, CI above 0
  H4  wrong - none and shuffled - none: upper CI < margin (power_gate.json) on T1, T2, T4
  N1  T1 held-out worlds: correct - none >= +20, CI above 0
  N2  T1 held-out mechanic: correct - none CI above 0
H5 (text KL) comes from kl_check.py.

  python3 -I code/e5/analyze.py --world DIR --mech DIR --b3-world F.jsonl --b3-mech F.jsonl \
      --gate results/e5/power_gate.json --out results/e5/bars.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

REPS = 10_000


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l]


def subset(recs, kind, pred=lambda r: True):
    return [r for r in recs if r["kind"] == kind and pred(r)]


def paired(a: list[dict], b: list[dict]) -> list[tuple[float, int]]:
    """Per-world (sum of b.ok - a.ok, decisions); records aligned by order within each world."""
    assert len(a) == len(b), (len(a), len(b))
    g: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for x, y in zip(a, b):
        assert x["wid"] == y["wid"]
        g[x["wid"]][0] += int(y["ok"]) - int(x["ok"])
        g[x["wid"]][1] += 1
    return [tuple(v) for v in g.values()]


def ci(groups: list[tuple[float, int]], seed: int = 5) -> dict:
    rng = random.Random(seed)
    N = sum(n for _, n in groups)
    est = sum(s for s, _ in groups) / N
    bs = []
    for _ in range(REPS):
        smp = [rng.choice(groups) for _ in groups]
        bs.append(sum(s for s, _ in smp) / sum(n for _, n in smp))
    bs.sort()
    return {"diff": round(est, 4), "lo": round(bs[int(0.025 * REPS)], 4),
            "hi": round(bs[int(0.975 * REPS) - 1], 4), "worlds": len(groups), "decisions": N}


def acc(recs) -> dict:
    return {"n": len(recs), "acc": round(sum(r["ok"] for r in recs) / max(len(recs), 1), 4)}


def h2_pred(r) -> bool:
    return bool(r.get("seen")) and bool(r.get("differs_naive"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True, help="eval dir on A-test-world")
    ap.add_argument("--mech", required=True, help="eval dir on A-test-mech")
    ap.add_argument("--b3-world")
    ap.add_argument("--b3-mech")
    ap.add_argument("--gate", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gate = json.loads(Path(a.gate).read_text())
    margin = gate["margin"]
    W = {c: load(Path(a.world) / f"{c}.jsonl") for c in ("none", "correct", "wrong", "shuffled")}
    M = {c: load(Path(a.mech) / f"{c}.jsonl") for c in ("none", "correct", "wrong", "shuffled")}
    res: dict = {"margin": margin, "test_n": gate["test_n"], "reps": REPS, "bars": {}}
    B = res["bars"]
    bind = lambda r: bool(r.get("binding"))  # noqa: E731
    h1 = ci(paired(subset(W["none"], "T4", bind), subset(W["correct"], "T4", bind)))
    B["H1"] = {**h1, "pass": h1["diff"] >= 0.15 and h1["lo"] > 0}
    h2 = ci(paired(subset(M["none"], "T2", h2_pred), subset(M["correct"], "T2", h2_pred)))
    B["H2"] = {**h2, "pass": h2["diff"] >= 0.10 and h2["lo"] > 0}
    if a.b3_world and a.b3_mech:
        h3 = {}
        for name, ev, b3p, pred in (("mech_H2_pairs", M, a.b3_mech, h2_pred),
                                    ("world_T2", W, a.b3_world, lambda r: True)):
            b3 = subset(load(Path(b3p)), "T2", pred)
            h3[name] = ci(paired(b3, subset(ev["correct"], "T2", pred)))
        B["H3"] = {**h3, "pass": all(v["lo"] > 0 for v in h3.values())}
    h4 = {}
    for split, ev in (("world", W), ("mech", M)):
        for ctl in ("wrong", "shuffled"):
            for task in ("T1", "T2", "T4"):
                h4[f"{split}:{ctl}:{task}"] = ci(paired(subset(ev["none"], task),
                                                        subset(ev[ctl], task)))
    B["H4"] = {**h4, "pass": all(v["hi"] < margin for v in h4.values())}
    n1 = ci(paired(subset(W["none"], "T1"), subset(W["correct"], "T1")))
    B["N1"] = {**n1, "pass": n1["diff"] >= 0.20 and n1["lo"] > 0}
    n2 = ci(paired(subset(M["none"], "T1"), subset(M["correct"], "T1")))
    B["N2"] = {**n2, "pass": n2["lo"] > 0}
    res["acc"] = {f"{s}:{c}:{t}": acc(subset(ev[c], t)) for s, ev in (("world", W), ("mech", M))
                  for c in ev for t in ("T1", "T2", "T4")}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v.get("pass") for k, v in B.items()}))


if __name__ == "__main__":
    main()
