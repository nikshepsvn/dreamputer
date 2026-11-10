"""Score a Beat-text entry, or a stored E5 baseline, on the frozen test items.

Prints accuracy per split and subset with a 95% percentile cluster bootstrap over worlds
(10,000 resamples, a fresh numpy default_rng(5) per statistic, worlds in id order), the same
statistic code/e5/analyze.py and code/e5/stats.py use. With --against (default: text, condition
5), it also prints the paired difference entry - baseline on the same questions.

Predictions file: JSON lines (optionally .gz), one per question:
  {"id": "A-test-world/120000/T1/1", "pick": 2}        T1: index into up,right,down,left (or "down")
  {"id": "A-test-world/120000/T2/0", "pick": 1}        T2: index into A-D (or "B")
  {"id": "A-test-world/120000/T4/0", "moves": ["up", "right", ...]}   T4: the moves your model made
T4 move lists are replayed in the environment (beattext.T4Episode), so they score exactly as E5's
closed loop did.

  python3 -I challenge/score.py my_preds.jsonl
  python3 -I challenge/score.py --baseline s2_correct          # a stored E5 condition
  python3 -I challenge/score.py my_preds.jsonl --against s2_correct --json out.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import beattext as BT  # noqa: E402

REPS, SEED = 10_000, 5  # code/e5/analyze.py
LETTERS = ("A", "B", "C", "D")
Outcome = dict[str, bool]  # question id -> correct

SUBSETS: dict[str, Callable[[dict], bool]] = {
    "T1": lambda it: it["kind"] == "T1",
    "T2": lambda it: it["kind"] == "T2",
    "T2_seen_differs": lambda it: it["kind"] == "T2" and it["seen_and_differs"],
    "T4": lambda it: it["kind"] == "T4",
    "T4_binding": lambda it: it["kind"] == "T4" and it["binding"],
}


def read_jsonl(p: Path) -> list[dict]:
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def questions(splits: list[str]) -> dict[str, tuple[dict, dict]]:
    """id -> (world, item or T4 episode)."""
    out = {}
    for s in splits:
        for w in BT.load_worlds(s):
            for it in w["items"] + w["t4"]:
                out[it["id"]] = (w, it)
    return out


def pick_index(it: dict, pick) -> int:
    if isinstance(pick, int):
        return pick
    names = BT.MOVES if it["kind"] == "T1" else LETTERS
    return names.index(str(pick).strip().strip(")").lower() if it["kind"] == "T1"
                       else str(pick).strip().strip(")").upper())


def grade(qs: dict, preds: list[dict]) -> Outcome:
    out: Outcome = {}
    for p in preds:
        if p["id"] not in qs:
            raise SystemExit(f"unknown question id {p['id']!r}")
        w, it = qs[p["id"]]
        if it["kind"] == "T4":
            if "moves" not in p:
                raise SystemExit(f"{p['id']}: T4 needs a 'moves' list")
            out[p["id"]] = BT.replay_t4(w, it, list(p["moves"]))[0]
        else:
            out[p["id"]] = pick_index(it, p["pick"]) in it["gold"]
    return out


def baseline(name: str) -> Outcome:
    p = HERE / "baselines" / f"{name}.jsonl.gz"
    if not p.exists():
        raise SystemExit(f"no stored baseline {name!r} (see challenge/baselines/)")
    return {r["id"]: r["ok"] for r in read_jsonl(p)}


def per_world(qs: dict, ids: list[str], res: Outcome) -> tuple[np.ndarray, np.ndarray]:
    s: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for i in ids:
        s[qs[i][0]["wid"]][0] += int(res[i])
        s[qs[i][0]["wid"]][1] += 1
    arr = np.array([s[k] for k in sorted(s)], dtype=np.float64).reshape(-1, 2)
    return arr[:, 0], arr[:, 1]


def boot(S: np.ndarray, N: np.ndarray) -> tuple[float, float, float]:
    """code/e5/stats.py boot_ci: ratio of sums, percentile interval, worlds resampled."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(S), size=(REPS, len(S)))
    bs = S[idx].sum(1) / N[idx].sum(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(S.sum() / N.sum()), float(lo), float(hi)


def score(qs: dict, res: Outcome, ref: Outcome | None, splits: list[str]) -> dict:
    report: dict = {}
    for split in splits:
        for name, pred in SUBSETS.items():
            ids = sorted(i for i, (w, it) in qs.items() if w["split"] == split and pred(it)
                         and i in res)
            if not ids:
                continue
            S, N = per_world(qs, ids, res)
            acc, lo, hi = boot(S, N)
            row = {"n": len(ids), "worlds": len(S), "acc": acc, "lo": lo, "hi": hi}
            if ref is not None and all(i in ref for i in ids):
                Sa, _ = per_world(qs, ids, res)
                Sb, _ = per_world(qs, ids, ref)
                d, dlo, dhi = boot(Sa - Sb, N)
                row["vs"] = {"ref_acc": float(Sb.sum() / N.sum()), "diff": d, "lo": dlo, "hi": dhi}
            report[f"{split}:{name}"] = row
    return report


def print_report(report: dict, label: str, against: str | None) -> None:
    head = f"{'split:subset':<30} {'n':>5} {'worlds':>6}  {'accuracy [95% CI]':<22}"
    if against:
        head += f"  {against:>6}  {'entry - ' + against + ' [95% CI]'}"
    print(f"== {label}\n{head}")
    for k, r in report.items():
        line = f"{k:<30} {r['n']:>5} {r['worlds']:>6}  {r['acc']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]"
        if "vs" in r:
            v = r["vs"]
            line += f"  {v['ref_acc']:.4f}  {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="?", type=Path, help="predictions file (.jsonl or .jsonl.gz)")
    ap.add_argument("--baseline", help="score a stored E5 condition instead (challenge/baselines/)")
    ap.add_argument("--against", default="text", help="stored baseline to pair with ('' for none)")
    ap.add_argument("--splits", default=",".join(BT.SPLITS))
    ap.add_argument("--allow-missing", action="store_true",
                    help="count questions without a prediction as wrong instead of stopping")
    ap.add_argument("--json", type=Path, help="also write the report here")
    a = ap.parse_args()
    if (a.preds is None) == (a.baseline is None):
        raise SystemExit("give a predictions file or --baseline NAME")
    splits = a.splits.split(",")
    qs = questions(splits)
    if a.baseline:
        res, label = baseline(a.baseline), f"stored baseline {a.baseline}"
    else:
        res, label = grade(qs, read_jsonl(a.preds)), str(a.preds)
        # A task left out entirely is not scored (e.g. B1 has no T2); gaps inside a task are.
        kinds = {qs[i][1]["kind"] for i in res}
        skipped = sorted({it["kind"] for _, it in qs.values()} - kinds)
        if skipped:
            print(f"not submitted, not scored: {', '.join(skipped)}")
        missing = [i for i, (_, it) in qs.items() if i not in res and it["kind"] in kinds]
        if missing and not a.allow_missing:
            raise SystemExit(f"{len(missing)} questions have no prediction (first: {missing[0]}); "
                             "use --allow-missing to count them as wrong")
        res.update({i: False for i in missing})
    ref = baseline(a.against) if a.against else None
    report = score(qs, res, ref, splits)
    print_report(report, label, a.against or None)
    if a.json:
        a.json.write_text(json.dumps({"label": label, "against": a.against, "report": report},
                                     indent=1) + "\n")


if __name__ == "__main__":
    main()
