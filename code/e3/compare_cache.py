"""Does vLLM's prefix caching (align mode) restore Qwen3.5's state well enough? Compare the
cache-ON and cache-OFF runs of the same worlds turn by turn (review: agreement of at least the
first ~20 greedy tokens per turn; small numeric drift is fine, systematic divergence after cache
hits is not).

  python3 -I code/e3/compare_cache.py results/e3/stageB_vllm_cache_on results/e3/stageB_vllm_cache_off

Per (world, condition): the first assistant turn where the two transcripts differ, and whether
the first 20 whitespace tokens of that turn agree. Greedy decoding with identical prompts
diverges only through numerics, and after a divergence the conversations differ, so later turns
aren't comparable. Reported: episodes identical end to end, turns matched before the first
difference, and outcome agreement (success).
"""
import json
import sys
from pathlib import Path


def load(d: str) -> dict:
    return {(e["world"], e["condition"]): e for e in
            (json.loads(l) for l in (Path(d) / "episodes.jsonl").open() if l.strip())}


def main() -> None:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    rows, keys = [], sorted(set(a) & set(b))
    for k in keys:
        ta = [m["content"] for m in a[k]["transcript"] if m["role"] == "assistant"]
        tb = [m["content"] for m in b[k]["transcript"] if m["role"] == "assistant"]
        first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
        if first is None and len(ta) != len(tb):
            first = min(len(ta), len(tb))
        head20 = None
        if first is not None and first < min(len(ta), len(tb)):
            head20 = ta[first].split()[:20] == tb[first].split()[:20]
        rows.append({"world": k[0], "condition": k[1], "turns_on": len(ta), "turns_off": len(tb),
                     "identical": first is None, "first_diff_turn": first,
                     "first20_tokens_agree_at_diff": head20,
                     "success_on": a[k]["success_any"], "success_off": b[k]["success_any"]})
    s = {"episodes": len(rows), "identical": sum(r["identical"] for r in rows),
         "matched_turns_before_first_diff": sum((r["first_diff_turn"] if r["first_diff_turn"] is not None
                                                 else r["turns_on"]) for r in rows),
         "total_turns_on": sum(r["turns_on"] for r in rows),
         "first20_agree_at_first_diff": sum(1 for r in rows if r["first20_tokens_agree_at_diff"]),
         "diverged": sum(1 for r in rows if not r["identical"]),
         "success_agree": sum(r["success_on"] == r["success_off"] for r in rows)}
    on_layout = json.loads((Path(sys.argv[1]) / "summary.json").read_text())["batch_layout"]["model"]
    s["prefix_cache_hit_rate_on"] = on_layout.get("prefix_cache_hit_rate")
    print(json.dumps(s, indent=1))
    for r in rows:
        if not r["identical"]:
            print(json.dumps(r))
    out = Path(sys.argv[1]).parent / "vllm_cache_compare.json"
    out.write_text(json.dumps({"summary": s, "episodes": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
