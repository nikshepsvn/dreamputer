"""Build the Beat-text challenge data from E5's frozen test splits, and check it.

Regenerates, deterministically and on CPU, everything E5's test evaluation used for the first 300
worlds of A-test-world and A-test-mech: the readout table per world, the exact T1/T2 sequences
(with condition 5's readout lines tagged), the T4 episodes, and the gold answers. Then it checks
the result against the committed per-item test records in results/e5/:

  1. every item's metadata (kind, question id, state, action, seen, differs-naive, mechanic,
     binding, optimal length) equals condition 5's record for that question;
  2. condition 5's recorded pick scores the same against our gold as it did in E5 (so candidate
     order and gold agree);
  3. the seen flag in each T2 record equals the readout's seen value for that move;
  4. B1 (the computer's greedy policy, first max) recomputed from our readout tables matches
     B1's committed record on every T1 item and every T4 episode;
  5. replaying each T4 gold plan in our environment reaches the goal.

It also writes the committed per-item outcomes of every E5 condition as baseline files.

  python3 -I challenge/build.py            # writes challenge/data and challenge/baselines
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code" / "e5"))
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import beattext as BT  # noqa: E402

N_WORLDS = 300  # results/e5/bars_s2.json test_n
BUDGET, SEED = "high", 0  # as code/e5/eval.py on test
TEST = ROOT / "results" / "e5" / "test"
RUN = {"s2": TEST / "job_s2/runs/test/s2", "s1": TEST / "job_s1/runs/test/s1",
       "text": TEST / "job_text/runs/test/text", "b2": TEST / "job_b2/runs/test/b2",
       "base": TEST / "job_base/runs/test/base"}
B3 = ROOT / "results" / "e5" / "b3"
# baseline name -> (file per split; None where the condition was not run on that split)
BASELINES = {
    "text": lambda s: RUN["text"] / s / "text.jsonl",
    "text_null": lambda s: RUN["text"] / s / "text_null.jsonl",
    "s2_correct": lambda s: RUN["s2"] / s / "correct.jsonl",
    "s2_none": lambda s: RUN["s2"] / s / "none.jsonl",
    "s1_correct": lambda s: RUN["s1"] / s / "correct.jsonl",
    "s1_none": lambda s: RUN["s1"] / s / "none.jsonl",
    "b1": lambda s: RUN["s2"] / s / "b1.jsonl" if s == "A-test-world" else None,
    "b2": lambda s: RUN["b2"] / s / "b2.jsonl",
    "b3": lambda s: B3 / f"b3_{s}.jsonl",
    "base": lambda s: RUN["base"] / s / "base.jsonl",
    "text_zero_shot": lambda s: RUN["base"] / s / "text.jsonl",
}


def item_id(split: str, wid: int, kind: str, q) -> str:
    q = str(q)
    return f"{split}/{wid}/{kind}/{q[3:] if q.startswith('T4-') else q}"


def rec_key(r: dict) -> tuple:
    return (r["wid"], r["kind"], str(r["q"]))


def load_recs(p: Path) -> dict[tuple, dict]:
    return {rec_key(r): r for r in map(json.loads, p.read_text().splitlines())}


# ---------------------------------------------------------------- one world

def tag_pieces(w, table, pieces: list, items: list) -> list[list]:
    """[text, focus, role] per piece. qa_sequence lays out each item as question, readout line,
    ' A:', answer, newline after the map piece; check that layout rather than trust it."""
    roles = ["map"]
    for k, it in enumerate(items):
        q, ro, cue, ans, nl = pieces[1 + 5 * k: 6 + 5 * k]
        s = it.meta["state"]
        assert ro.text == " " + D.render_readout(w, table[s]) and ro.focus == s
        assert cue.text == " A:" and ans.answer and nl.text == "\n" and it.piece == 4 + 5 * k
        roles += ["question", "readout", "cue", "answer", "newline"]
    assert len(roles) == len(pieces)
    return [[p.text, int(p.focus), r] for p, r in zip(pieces, roles)]


def t2_options(question: str) -> list[str]:
    body = question.split("What happens? ", 1)[1]
    opts = re.split(r"(?:^| )[ABCD]\) ", body)[1:]
    assert len(opts) == 4 and question.endswith(" ".join(f"{L}) {o}" for L, o in zip("ABCD", opts)))
    return opts


def item_record(split: str, w, table, pieces: list, it) -> dict:
    s, m = it.meta["state"], it.meta
    q = pieces[it.piece - 3].text
    rec = {"id": item_id(split, w.wid, it.kind, m["q"]), "kind": it.kind, "q": m["q"],
           "answer_piece": it.piece, "question": q, "focus_state": s,
           "readout": [int(x) for x in table[s]],
           "readout_text": D.render_readout(w, table[s]),
           "cands": it.cands, "gold": [int(c) for c in it.correct]}
    if it.kind == "T1":
        rec.update(options=list(BT.MOVES), on_start=bool(m["on_start"]))
    else:
        rec.update(options=t2_options(q), action=BT.MOVES[m["action"]], seen=bool(m["seen"]),
                   differs_naive=bool(m["differs_naive"]), mech_cell=m["mech_cell"],
                   seen_and_differs=bool(m["seen"] and m["differs_naive"]))
    return rec


def world_record(split: str, w) -> dict:
    b = D.world_bundle(w, BUDGET, SEED)
    bt = D.world_bundle(w, BUDGET, SEED, text=True)
    pieces, items = bt["qa"]
    assert [i.meta for i in items] == [i.meta for i in b["qa"][1]]  # text adds lines, not questions
    assert bt["t4"] == b["t4"]
    table = b["table"]
    t4 = [{"id": item_id(split, w.wid, "T4", j), "kind": "T4", "q": f"T4-{j}", "cell": c["cell"],
           "cell_xy": [c["cell"] % w.w, c["cell"] // w.w], "binding": bool(c["binding"]),
           "opt_len": len(c["plan"]), "gold_plan": [BT.MOVES[a] for a in c["plan"]]}
          for j, c in enumerate(b["t4"])]
    return {"split": split, "wid": w.wid, "w": w.w, "h": w.h, "start": w.start,
            "header": D.header(w), "states": b["states"],
            "readout_table": {str(s): [int(x) for x in table[s]] for s in b["states"]},
            "qa_pieces": tag_pieces(w, table, pieces, items),
            "items": [item_record(split, w, table, pieces, it) for it in items], "t4": t4}


# ---------------------------------------------------------------- checks

def check_split(split: str, worlds: list[dict]) -> dict[str, int]:
    text = load_recs(RUN["text"] / split / "text.jsonl")
    b1 = load_recs(RUN["s2"] / split / "b1.jsonl") if split == "A-test-world" else {}
    n = {"items": 0, "t4": 0, "b1_t1": 0, "b1_t4": 0, "b1_t4_vs_text_record": 0, "gold_plan_ok": 0}
    for w in worlds:
        for it in w["items"]:
            r = text[(w["wid"], it["kind"], str(it["q"]))]
            assert r["state"] == it["focus_state"]
            assert r["ok"] == (r["pick"] in it["gold"])
            if it["kind"] == "T1":
                assert r["on_start"] == it["on_start"]
                pick = max(range(4), key=lambda a: (it["readout"][a], -a))  # first max
                if b1:
                    assert b1[(w["wid"], "T1", str(it["q"]))]["ok"] == (pick in it["gold"])
                    n["b1_t1"] += 1
            else:
                a = BT.MOVES.index(it["action"])
                assert (r["action"], r["seen"], r["differs_naive"], r["mech_cell"]) == (
                    a, it["seen"], it["differs_naive"], it["mech_cell"])
                assert it["seen"] == (it["readout"][16 + a] != 0)
            n["items"] += 1
        for ep in w["t4"]:
            r = text[(w["wid"], "T4", ep["q"])]
            assert (r["binding"], r["opt"]) == (ep["binding"], ep["opt_len"])
            assert BT.replay_t4(w, ep, ep["gold_plan"])[0]
            n["gold_plan_ok"] += 1
            ok = b1_t4(w, ep)
            assert ok == r["b1_ok"]  # condition 5's T4 records carry B1's outcome on both splits
            n["b1_t4_vs_text_record"] += 1
            if b1:
                assert b1[(w["wid"], "T4", ep["q"])]["ok"] == ok
                n["b1_t4"] += 1
            n["t4"] += 1
    assert n["items"] == sum(1 for k in text if k[1] != "T4") and n["t4"] == sum(
        1 for k in text if k[1] == "T4")
    return n


def b1_t4(world: dict, ep: dict) -> bool:
    """B1 on T4: always take the readout's first-max Q move (code/e5/eval.py computer_t4)."""
    e = BT.T4Episode(world, ep)
    while not e.done:
        q = e.readout()[:4]
        e.step(BT.MOVES[max(range(4), key=lambda a: (q[a], -a))])
    return e.ok


# ---------------------------------------------------------------- baselines

def baseline_rows(name: str, split: str, worlds: list[dict]) -> list[dict]:
    p = BASELINES[name](split)
    if p is None:
        return []
    recs = load_recs(p)
    rows = []
    for w in worlds:
        for it in w["items"] + w["t4"]:
            r = recs.get((w["wid"], it["kind"], str(it["q"])))
            if r is None or r.get("ok") is None:  # B1 has no T2; B3 has no T4
                continue
            row = {"id": it["id"], "ok": bool(r["ok"])}
            if "pick" in r:
                row["pick"] = r["pick"]
            rows.append(row)
    return rows


def write_gz(p: Path, rows: list[dict]) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    with open(p, "wb") as f:  # mtime=0 so identical content gives identical bytes
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as g:
            g.write(raw)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    manifest: dict = {"source": "results/e5/splits (frozen), first 300 worlds per split",
                      "budget": BUDGET, "seed": SEED, "files": {}, "checks": {}}
    built = {}
    for split in BT.SPLITS:
        worlds = [world_record(split, w) for w in D.load_split(split)[:N_WORLDS]]
        built[split] = worlds
        manifest["files"][f"data/{split}.jsonl.gz"] = write_gz(HERE / "data" / f"{split}.jsonl.gz", worlds)
        manifest["checks"][split] = check_split(split, worlds)
        print(split, manifest["checks"][split], flush=True)
    for name in BASELINES:
        rows = [r for s in BT.SPLITS for r in baseline_rows(name, s, built[s])]
        manifest["files"][f"baselines/{name}.jsonl.gz"] = write_gz(HERE / "baselines" / f"{name}.jsonl.gz", rows)
    (HERE / "data" / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("all checks passed")


if __name__ == "__main__":
    main()
