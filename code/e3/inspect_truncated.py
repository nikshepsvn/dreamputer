"""Characterize truncated turns (descriptive, post-hoc; asked for by @dp-review on 45d28dc).

For each episode of a condition that ended with error == "truncated", take the last assistant turn
before the explanation question (the one that hit max_new_tokens with no tool call) and report:
length in words, unique-word ratio, the fraction of lines that repeat an earlier line, and the
longest repeated 12-word span count. Prints head/tail excerpts of a fixed sample for reading.

usage: python3 -I code/e3/inspect_truncated.py COND JOB_DIR... [--sample N] [--seed S]
"""
import argparse
import collections
import json
import random
from pathlib import Path


def truncated_turn(e):
    # explanation turns come after the episode ends; the truncated turn is the last assistant
    # message whose content has no tool call, before the explain prompt
    msgs = e["transcript"]
    cut = len(msgs)
    for i, m in enumerate(msgs):
        if m["role"] == "user" and "hidden rules" in m["content"] and i > 0:
            cut = i
            break
    for m in reversed(msgs[:cut]):
        if m["role"] == "assistant" and "<function=" not in m["content"]:
            return m["content"]
    return None


def stats(text):
    words = text.split()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    seen, rep = set(), 0
    for l in lines:
        rep += l in seen
        seen.add(l)
    grams = collections.Counter(tuple(words[i:i + 12]) for i in range(max(0, len(words) - 11)))
    return {"words": len(words), "unique_word_ratio": round(len(set(words)) / max(1, len(words)), 3),
            "repeated_line_frac": round(rep / max(1, len(lines)), 3),
            "max_12gram_repeats": max(grams.values()) if grams else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cond")
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--excerpt", type=int, default=700)
    a = ap.parse_args()
    rows = []
    for d in a.jobs:
        for line in open(Path(d) / "episodes.jsonl"):
            e = json.loads(line)
            if e["condition"] == a.cond and e.get("error") == "truncated":
                t = truncated_turn(e)
                rows.append({"world": e["world"], "attempts": e["attempts"], **(stats(t) if t else {"missing": True}), "_t": t})
    rows.sort(key=lambda r: r["world"])
    out = {"command": "code/e3/inspect_truncated.py " + " ".join([a.cond, *a.jobs]) + f" --sample {a.sample} --seed {a.seed}",
           "n": len(rows), "rows": [{k: v for k, v in r.items() if k != "_t"} for r in rows]}
    sample = random.Random(a.seed).sample(rows, min(a.sample, len(rows)))
    out["sample_worlds"] = sorted(r["world"] for r in sample)
    out["excerpts"] = {r["world"]: {"head": (r["_t"] or "")[:a.excerpt], "tail": (r["_t"] or "")[-a.excerpt:]} for r in sorted(sample, key=lambda r: r["world"])}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
