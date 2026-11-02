"""CPU check for the null condition (review E5-20): the null table is a valid empty skill, and
the text_null bundle asks exactly the same questions as the plain and text bundles.

  python -I code/e5/null_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402


def main() -> None:
    for w in D.load_split("A-dev")[:3]:
        plain = D.world_bundle(w, "high", 0)
        tn = D.world_bundle(w, "high", 0, text_null=True)
        nt = D.null_table(plain["table"])
        assert nt.shape == plain["table"].shape
        assert (nt[:, 28] == D.ONE).all() and not np.delete(nt, 28, axis=1).any()
        q_plain = [(i.kind, i.cands, i.correct) for i in plain["qa"][1]]
        q_null = [(i.kind, i.cands, i.correct) for i in tn["qa"][1]]
        assert q_plain == q_null, "text_null changed the questions"
        assert plain["t4"] == tn["t4"]
        line = D.render_readout(w, nt[w.start])
        assert "unseen" in line and line.count("q+0.00") == 4, line
        print(w.wid, "ok:", len(q_plain), "items;", line)


if __name__ == "__main__":
    main()
