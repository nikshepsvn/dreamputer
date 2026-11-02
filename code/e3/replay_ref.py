"""Replay every tool call of a harness run on QwenPU's reference machine (ref.py), byte for byte.

Stage B runs the tools on the bit-exact mirror for speed (review E3-8: the conditions' tools are
not on the circuit). This replays each episode's calls (Episode.tool_log, plus condition 2's
experience call) on a fresh ref.py machine in the same order, and requires every response to
match. For condition 4 it rebuilds the skill from the replayed condition-3 episode
(save_skill), checks its sha256 against the one staged in the run, and stages it.

  vendor/QwenPU/.venv/bin/python -I code/e3/replay_ref.py results/e3/harness_stub_mirror \
      [--jobs 4] [--glyphs random]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refbridge as RB  # noqa: E402

BUILD = HERE / "build"


def load_episodes(run_dir: Path) -> list[dict]:
    p = run_dir / "episodes.jsonl"
    opener = (lambda: gzip.open(p.with_suffix(".jsonl.gz"), "rt")) if not p.exists() else p.open
    with opener() as f:
        return [json.loads(l) for l in f if l.strip()]


def replay_calls(calls: list[list[str]], stage: bytes | None = None):
    """(first mismatch or None, number of calls, ref machine)."""
    rf = RB.RefFirmware(BUILD)
    if stage is not None:
        rf.stage(stage)
    for i, (body, want) in enumerate(calls):
        got = RB.body_of(rf.call(body))
        if got != want:
            return {"call": i, "body": body, "want": want, "got": got}, i + 1, rf
    return None, len(calls), rf


def replay_world(args) -> dict:
    wid, eps = args
    out = {"world": wid, "episodes": {}, "calls": 0}
    skill = None
    by = {e["condition"]: e for e in eps}
    for cond in ("alone", "text_exp", "practice", "practice_text", "restored"):
        e = by.get(cond)
        if e is None:
            continue
        calls = list(e["tool_log"])
        if cond == "text_exp" and e.get("experience_call"):
            bad, n, _ = replay_calls([e["experience_call"]])
            out["calls"] += n
            if bad:
                out["episodes"]["text_exp_experience"] = bad
        stage = None
        if cond == "restored" and e.get("staged_skill_sha256"):
            stage = skill
            if stage is None or hashlib.sha256(stage).hexdigest() != e["staged_skill_sha256"]:
                out["episodes"][cond] = {"error": "replayed skill differs from the staged one"}
                continue
        bad, n, rf = replay_calls(calls, stage)
        out["calls"] += n
        out["episodes"][cond] = bad
        if cond == "practice" and bad is None:
            skill = rf.skill_bytes()
    out["all_match"] = all(v is None for v in out["episodes"].values())
    return out


def main() -> None:
    global BUILD
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--build", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run_dir)
    summ = json.loads((run / "summary.json").read_text())
    BUILD = Path(a.build) if a.build else (HERE / ("build" if summ.get("glyphs", "random") ==
                                                   "random" else "build_plain"))
    build = json.loads((BUILD / "e3_bridge.json").read_text())
    assert build["build_id"] == summ["build"]["build_id"], "the run used another firmware build"
    groups: dict[int, list[dict]] = defaultdict(list)
    for e in load_episodes(run):
        groups[e["world"]].append(e)
    t0 = time.time()
    with Pool(a.jobs) as pool:
        rows = pool.map(replay_world, sorted(groups.items()))
    res = {"command": " ".join(sys.argv), "run": str(run), "build_id": build["build_id"],
           "worlds": len(rows), "episodes": sum(len(r["episodes"]) for r in rows),
           "calls_replayed": sum(r["calls"] for r in rows),
           "worlds_all_match": sum(r["all_match"] for r in rows),
           "seconds": round(time.time() - t0, 1),
           "mismatches": [r for r in rows if not r["all_match"]][:10]}
    outp = Path(a.out) if a.out else run / "replay_ref.json"
    outp.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "mismatches"}, indent=1))
    if res["mismatches"]:
        print("MISMATCH:", json.dumps(res["mismatches"][0], indent=1)[:2000])
        sys.exit(1)


if __name__ == "__main__":
    main()
