"""Merge the full stage B jobs into one E3 table, and build one blind grading set.

  python3 -I code/e3/aggregate_stage_b.py results/e3/stageB_full_job1 results/e3/stageB_full_job2 \
      --pilot results/e3/stageB_pilot --out results/e3/stageB_full

Result tables use the full jobs only (the pilot never enters a result table). Blind grading
covers every explanation, the pilot's included: shuffled items with only the map and the text;
the key (source run, world, condition, true mechanics and their symbols) is a separate file.
Both jobs must share the model, the batch size and the build; otherwise it refuses.
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness as H  # noqa: E402
import worlds as WL  # noqa: E402

ROOT = HERE.parents[1]


def load(run: Path) -> tuple[dict, list[dict]]:
    s = json.loads((run / "summary.json").read_text())
    eps = [json.loads(l) for l in (run / "episodes.jsonl").open() if l.strip()]
    return s, eps


def to_episode(d: dict) -> H.Episode:
    fields = H.Episode.__dataclass_fields__
    return H.Episode(**{k: v for k, v in d.items() if k in fields})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--pilot", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "stageB_full"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load(Path(j)) for j in a.jobs]
    s0 = runs[0][0]
    for s, _ in runs[1:]:  # one condition must not mix layouts or builds (review E3-11)
        assert s["model"] == s0["model"] and s["build"]["build_id"] == s0["build"]["build_id"]
        for c in H.CONDITIONS:
            pc, pc0 = s["batch_layout"]["per_condition"][c], s0["batch_layout"]["per_condition"][c]
            assert pc["batch_size"] == pc0["batch_size"], (c, "batch size differs across jobs")
            assert pc.get("schedule", "chunks") == pc0.get("schedule", "chunks"), \
                (c, "schedule (refill vs chunks) differs across jobs")
    bank = {w.wid: w for sp in H.SPLIT_FILES
            for w in WL.load_split(ROOT / f"results/e3/worlds/{sp}.random_glyphs.jsonl")}
    eps = [to_episode(d) for _, e in runs for d in e]
    ids = sorted({e.world for e in eps})
    assert len(ids) * len(H.CONDITIONS) == len(eps), "missing or duplicate episodes"
    worlds = {i: bank[i] for i in ids}
    summary = {"command": " ".join(sys.argv), "jobs": a.jobs, "worlds": len(ids),
               "model": s0["model"], "build": s0["build"],
               "batch_layout": {j: s["batch_layout"] for j, (s, _) in zip(a.jobs, runs)},
               "job_seconds": {j: s["seconds"] for j, (s, _) in zip(a.jobs, runs)},
               "conditions": H.summarize(eps, worlds)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    # blind grading: full jobs + pilot
    items = [(j, d) for j, (_, e) in zip(a.jobs, runs) for d in e]
    if a.pilot:
        items += [(a.pilot, d) for d in load(Path(a.pilot))[1]]
    order = list(range(len(items)))
    random.Random("e3-blind-v1").shuffle(order)
    with (out / "blind_items.jsonl").open("w") as fb, (out / "blind_key.jsonl").open("w") as fk:
        for item, i in enumerate(order):
            src, d = items[i]
            w = bank[d["world"]]
            fb.write(json.dumps({"item": item, "map": H.draw_map(w), "explanation": d["explanation"],
                                 "grade": "for each symbol: which rule, if any, it states"}) + "\n")
            pilot_dup = src == a.pilot and d["world"] in worlds  # same world+condition in a full job
            fk.write(json.dumps({"item": item, "source": src, "world": d["world"],
                                 "condition": d["condition"], "mechanics": H.world_glyphs(w),
                                 "pilot_duplicate": pilot_dup,
                                 "score_for_tables": src != a.pilot,
                                 "copied_firmware_text": d["explain_pairs"]["copied_firmware_text"]})
                     + "\n")
    print(json.dumps({c: {k: v for k, v in x.items() if k != "per_mechanic"}
                      for c, x in summary["conditions"].items()}, indent=1))
    print(f"blind items: {len(items)}")


if __name__ == "__main__":
    main()
