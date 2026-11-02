"""Descriptive (not pre-registered) breakdown of the stage B 3-vs-2 and 3b-vs-2 comparisons:
why the discordant worlds failed, the margin with truncated worlds excluded, and the split counts.
The verdict is only the one in aggregate_stage_b.py; this explains it.

usage: python3 -I code/e3/sensitivity_stage_b.py results/e3/stageB_full_v_job{1,2,3,4} > out.json
"""
import collections
import json
import sys
from pathlib import Path


def load(job_dirs):
    eps = collections.defaultdict(dict)
    for d in job_dirs:
        for line in open(Path(d) / "episodes.jsonl"):
            e = json.loads(line)
            eps[e["condition"]][e["world"]] = e
    return eps


def solved(e):
    return bool(e["success_any"])


def kind(e):
    return e.get("error") or "failed_all_attempts"


def compare(eps, cond):
    base = eps["text_exp"]
    arm = eps[cond]
    worlds = sorted(arm)
    wins = [w for w in worlds if solved(arm[w]) and not solved(base[w])]
    losses = [w for w in worlds if not solved(arm[w]) and solved(base[w])]
    clean = [w for w in worlds if arm[w].get("error") != "truncated" and base[w].get("error") != "truncated"]
    rate = lambda d, ws: round(sum(solved(d[w]) for w in ws) / len(ws), 4)
    splits = {name: [w for w in worlds if lo <= w <= hi] for name, lo, hi in (("test", 1000, 1099), ("testb", 1100, 1159))}
    return {
        "wins": len(wins), "text_exp_failure_kind_in_wins": dict(collections.Counter(kind(base[w]) for w in wins)),
        "losses": len(losses), "arm_failure_kind_in_losses": dict(collections.Counter(kind(arm[w]) for w in losses)),
        "excluding_truncated_either": {"worlds": len(clean), cond: rate(arm, clean), "text_exp": rate(base, clean),
                                       "diff": round(rate(arm, clean) - rate(base, clean), 4)},
        "splits": {n: {"worlds": len(ws), cond: rate(arm, ws), "text_exp": rate(base, ws)} for n, ws in splits.items()},
    }


def main(job_dirs):
    eps = load(job_dirs)
    out = {"command": "code/e3/sensitivity_stage_b.py " + " ".join(job_dirs),
           "errors": {c: dict(collections.Counter(e["error"] for e in d.values() if e.get("error"))) for c, d in eps.items()},
           "practice_vs_text_exp": compare(eps, "practice"),
           "practice_text_vs_text_exp": compare(eps, "practice_text")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
