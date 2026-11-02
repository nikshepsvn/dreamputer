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


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b, c discordant pairs (binomial, p = 1/2)."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(eps: list[H.Episode], a: str, b: str, n_boot: int = 10000, seed: int = 0) -> dict:
    """Condition a vs b on the same worlds: success difference, exact McNemar, world bootstrap."""
    sa = {e.world: e.success_any for e in eps if e.condition == a}
    sb = {e.world: e.success_any for e in eps if e.condition == b}
    ws = sorted(set(sa) & set(sb))
    d = [int(sa[w]) - int(sb[w]) for w in ws]
    nb = sum(1 for w in ws if sa[w] and not sb[w])
    nc = sum(1 for w in ws if sb[w] and not sa[w])
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot)) if d else [0]
    return {"worlds": len(ws), "diff": round(sum(d) / max(len(d), 1), 4),
            f"only_{a}": nb, f"only_{b}": nc, "mcnemar_p": round(mcnemar_exact(nb, nc), 6),
            "bootstrap_ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot) - 1], 4)]}


def cost_ratio(eps: list[H.Episode], a: str, b: str) -> dict:
    """Pre-registered cost: per-world medians of GPU-s (B=1 practice + episode time) and decode."""
    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else None

    def gpu(e):
        return (e.practice_gpu_seconds_alone or 0) + e.seconds

    ga, gb = med([gpu(e) for e in eps if e.condition == a]), med([gpu(e) for e in eps if e.condition == b])
    da = med([e.text_decode_tokens for e in eps if e.condition == a])
    db = med([e.text_decode_tokens for e in eps if e.condition == b])
    return {"gpu_s_median": [ga, gb], "gpu_ratio": round(ga / gb, 3) if ga and gb else None,
            "decode_median": [da, db], "decode_ratio": round(da / db, 3) if da and db else None}


def verdict(p: dict, c: dict) -> str:
    margin = p["diff"] >= 0.15 and p["mcnemar_p"] < 0.05
    cheap = (c["gpu_ratio"] is not None and c["gpu_ratio"] <= 2.0
             and c["decode_ratio"] is not None and c["decode_ratio"] <= 2.0)
    return "PASS" if margin and cheap else "FAIL"


def to_episode(d: dict) -> H.Episode:
    fields = H.Episode.__dataclass_fields__
    return H.Episode(**{k: v for k, v in d.items() if k in fields})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--pilot", default=None)
    ap.add_argument("--test", action="store_true", help="skip the partition check (tests only)")
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "stageB_full"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load(Path(j)) for j in a.jobs]
    s0 = runs[0][0]
    for j, (s, _) in zip(a.jobs, runs):  # every job's tool calls replayed on ref.py, 0 mismatches
        rp = Path(j) / "replay_ref.json"
        assert rp.exists(), f"{j}: no replay_ref.json (run replay_ref.py first)"
        r = json.loads(rp.read_text())
        assert r["worlds_all_match"] == r["worlds"] == s["worlds"], f"{j}: replay mismatch {r}"
    keys = ("max_new_tokens", "enable_prefix_caching", "mamba_cache_mode", "vllm", "server")
    m0 = s0["batch_layout"]["model"]
    for j, (s, _) in zip(a.jobs, runs):
        m = s["batch_layout"]["model"]
        assert all(m.get(k) == m0.get(k) for k in keys), (j, "serving settings differ")
        ra = json.loads((Path(j) / "run_args.json").read_text())
        ra0 = json.loads((Path(a.jobs[0]) / "run_args.json").read_text())
        assert ra.get("code_sha256") == ra0.get("code_sha256"), (j, "harness code differs")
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
    if not a.test:  # the pre-declared partition: all of 1000-1159, or a prefix of whole 40-world jobs
        assert ids == list(range(1000, 1000 + len(ids))) and len(ids) % 40 == 0 and len(ids) <= 160, \
            f"world ids are not a prefix of whole jobs of 1000-1159: {ids[:3]}..{ids[-3:]}"
    worlds = {i: bank[i] for i in ids}
    summary = {"command": " ".join(sys.argv), "jobs": a.jobs, "worlds": len(ids),
               "model": s0["model"], "build": s0["build"],
               "batch_layout": {j: s["batch_layout"] for j, (s, _) in zip(a.jobs, runs)},
               "job_seconds": {j: s["seconds"] for j, (s, _) in zip(a.jobs, runs)},
               "conditions": H.summarize(eps, worlds)}
    # pre-registered comparison (results/e3/PREREGISTRATION.md)
    summary["preregistered"] = {}
    for cond in ("practice", "practice_text"):
        pr, cr = paired(eps, cond, "text_exp"), cost_ratio(eps, cond, "text_exp")
        summary["preregistered"][f"{cond}_vs_text_exp"] = {"paired": pr, "cost": cr,
                                                          "verdict": verdict(pr, cr)}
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
