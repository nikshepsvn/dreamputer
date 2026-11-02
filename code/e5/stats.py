"""Shared statistics for E5's bars (analyze.py) and the power gate (power_gate.py), so both use
the same pairing and the same bootstrap statistic.

Pairing: records of two conditions are matched by question id (wid, kind, q), never by order.
Statistic: the paired per-decision accuracy difference (sum over worlds / decisions), with a
95% percentile cluster bootstrap over worlds.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(p: Path | str) -> list[dict]:
    recs = [json.loads(l) for l in Path(p).read_text().splitlines() if l]
    return add_qids(recs)


def add_qids(recs: list[dict]) -> list[dict]:
    """Outputs written before question ids existed: T1/T2 records are in item order within a
    world, T4 records in episode order, so the ids can be rebuilt exactly."""
    if all("q" in r for r in recs):
        return recs
    qa, t4 = defaultdict(int), defaultdict(int)
    for r in recs:
        if "q" in r:
            continue
        if r["kind"] == "T4":
            r["q"] = f"T4-{t4[r['wid']]}"
            t4[r["wid"]] += 1
        else:
            r["q"] = qa[r["wid"]]
            qa[r["wid"]] += 1
    return recs


def key(r: dict) -> tuple:
    return (r["wid"], r["kind"], str(r["q"]))


def paired(a: list[dict], b: list[dict], kind: str, pred=lambda r: True) -> tuple[np.ndarray, np.ndarray]:
    """Per world: (sum of b.ok - a.ok, decisions) over questions of `kind` passing pred in a,
    matched by question id. Both conditions must have scored every such question."""
    bk = {key(r): r for r in b if r["kind"] == kind}
    s: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in a:
        if r["kind"] != kind or not pred(r):
            continue
        o = bk[key(r)]
        s[r["wid"]][0] += int(o["ok"]) - int(r["ok"])
        s[r["wid"]][1] += 1
    arr = np.array(list(s.values()), dtype=np.float64).reshape(-1, 2)
    return arr[:, 0], arr[:, 1]


def boot_ci(S: np.ndarray, N: np.ndarray, reps: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Paired difference and its 95% percentile cluster-bootstrap interval. S, N: (worlds,)
    or (worlds, k) for k statistics at once (worlds resampled jointly)."""
    est = S.sum(0) / N.sum(0)
    idx = rng.integers(0, len(S), size=(reps, len(S)))
    bs = S[idx].sum(1) / N[idx].sum(1)
    lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
    return est, lo, hi
