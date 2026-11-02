"""Measure, on real A-dev worlds, what each stage-1 channel costs in context tokens.

For each world: E5's learner (pinned bit-exact mirror, high budget), then
  * rows: reachable (cell, has-key) states = skill tokens for arms X / C;
  * full-table text (the equal-information text control): one line per row, both in E5's
    2-decimal condition-5 format and in a lossless Q12-integer format;
  * condition 5 line (E5's current-state text readout), for scale;
  * B2's raw practice log.
Token counts use Qwen3.5-0.8B's tokenizer from the local HF cache (no download, no model).

  vendor/QwenPU/.venv/bin/python -I code/stage1/text_budget.py --n 50 --json results/stage1/text_budget.json
"""
from __future__ import annotations

import argparse
import json
import statistics as stx
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "e5"))
import data as D  # noqa: E402  (E5's frozen splits, learner mirror and readout)


def render_lossless(w, v) -> str:
    """Every value of the row, exact (Q12 integers), so text carries the same information as the
    skill tokens. E5's render_readout rounds Q to 2 decimals and drops the step reward."""
    if v[28] == 0:
        return "[skill: none]"
    parts = []
    for a, m in enumerate(D.WL.MOVES):
        if not v[16 + a]:
            parts.append(f"{m} q{v[a]} unseen")
        elif v[20 + a]:
            parts.append(f"{m} q{v[a]} " + ("goal" if v[12 + a] > 0 else "death"))
        else:
            parts.append(f"{m} q{v[a]} dx{v[4 + a] // 512:+d} dy{v[8 + a] // 512:+d} "
                         f"r{v[12 + a]} n{v[24 + a]}")
    return "[" + "; ".join(parts) + "]"


def table_text(w, table, states: list[int], lossless: bool = False) -> str:
    """The whole skill as text: one line per reachable state."""
    render = render_lossless if lossless else D.render_readout
    lines = []
    for s in states:
        held = "k" if s >= w.ns else ""
        lines.append(f"{D.xy(w, s)}{held} {render(w, table[s])}")
    return "Skill table:\n" + "\n".join(lines) + "\n"


def summarise(xs: list[int]) -> dict:
    return {"median": stx.median(xs), "min": min(xs), "max": max(xs), "mean": round(stx.mean(xs), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--split", default="A-dev")
    ap.add_argument("--json")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    worlds = D.load_split(a.split)[:a.n]
    rows, rows_seen, full, full_ll, cond5, b2, header = [], [], [], [], [], [], []
    for w in worlds:
        sk, route, ok, log = D.practice_log(w, D.BUDGETS["high"])
        table = D.readout_table(w, sk)
        states = D.reachable(w)
        seen = [s for s in states if table[s][16:20].any()]
        rows.append(len(states))
        rows_seen.append(len(seen))
        n = lambda t: len(tok.encode(t, add_special_tokens=False))  # noqa: E731
        full.append(n(table_text(w, table, states)))
        full_ll.append(n(table_text(w, table, states, lossless=True)))
        cond5.append(n(" " + D.render_readout(w, table[w.start])))
        b2.append(n(D.b2_piece(w, log).text))
        header.append(n(D.header(w)))
    rec = {"split": a.split, "n_worlds": len(worlds), "budget": "high",
           "skill_rows_reachable": summarise(rows), "skill_rows_with_any_seen_action": summarise(rows_seen),
           "tokens_full_table_text_e5_format_2dp": summarise(full),
           "tokens_full_table_text_lossless_q12": summarise(full_ll), "tokens_cond5_one_line": summarise(cond5),
           "tokens_b2_practice_log": summarise(b2), "tokens_map_header": summarise(header)}
    print(json.dumps(rec, indent=1))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
