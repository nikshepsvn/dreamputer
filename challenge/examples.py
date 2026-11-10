"""Write two example predictions files, to check a setup end to end on CPU.

  gold : the answer key (T1/T2 gold, T4 the oracle plan). Must score 1.0 everywhere.
  b1   : baseline B1, the computer alone: on T1 and T4 take the readout's highest-Q move (first
         max on ties, as code/e5/eval.py does). It reads only the 32 values, never the question,
         so it has no T2 answers.

  python3 -I challenge/examples.py OUTDIR
  python3 -I challenge/score.py OUTDIR/b1.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import beattext as BT  # noqa: E402


def greedy(values: list[int]) -> int:
    return max(range(4), key=lambda a: (values[a], -a))


def gold_rows(w: dict) -> list[dict]:
    rows = [{"id": it["id"], "pick": it["gold"][0]} for it in w["items"]]
    return rows + [{"id": ep["id"], "moves": ep["gold_plan"]} for ep in w["t4"]]


def b1_rows(w: dict) -> list[dict]:
    rows = [{"id": it["id"], "pick": greedy(it["readout"])} for it in w["items"] if it["kind"] == "T1"]
    for ep in w["t4"]:
        e = BT.T4Episode(w, ep)
        while not e.done:  # closed loop: the readout follows the agent
            e.step(BT.MOVES[greedy(e.readout())])
        rows.append({"id": ep["id"], "moves": e.moves})
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("gold", gold_rows), ("b1", b1_rows)):
        rows = [r for s in BT.SPLITS for w in BT.load_worlds(s) for r in fn(w)]
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{out / name}.jsonl: {len(rows)} predictions")


if __name__ == "__main__":
    main()
