"""E4 skill persistence on ref.py: learn a user's preferences, copy the labeled skill block
(RAM 0x5000: header + counts, 544 bytes) into a fresh recall-only program, and act with no
learning on that user's current (post-drift) table. Controls: an empty block, another user's
block (refused by the header check), and another user's block with the check compiled out
(NOCHECK=1: what a silent mismatch costs).

  vendor/QwenPU/.venv/bin/python -I code/e4/persist_e4.py [--seeds 1-20] [--learner ts]
Writes results/e4/persist_<learner>.json.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import refrun_e4  # noqa: E402
from run_e4 import CONFIGS  # noqa: E402

BLOCK, WORDS = 0x5000 >> 2, 8 + 2 * 64


def accepted(out: str) -> tuple[int, int]:
    line = out.split("\n")[0]
    return sum((ord(c) - 97) >> 1 & 1 for c in line), sum((ord(c) - 97) & 1 for c in line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--learner", default="ts")
    args = ap.parse_args()
    lo, hi = map(int, args.seeds.split("-"))
    flags = CONFIGS[args.learner]
    algo = [f for f in flags if f.startswith("-DALGO")]
    sh = str(HERE / "build.sh")
    subprocess.run([sh, f"p_{args.learner}", *flags], check=True)  # own name: no race with run_e4
    subprocess.run([sh, f"recall_{args.learner}", *algo, "-DMODE=1"], check=True)
    subprocess.run([sh, f"recall_nocheck_{args.learner}", *algo, "-DMODE=1", "-DNOCHECK=1"], check=True)
    learn_elf = str(HERE / "bin" / f"p_{args.learner}.elf")
    rec = str(HERE / "bin" / f"recall_{args.learner}.elf")
    rec_nc = str(HERE / "bin" / f"recall_nocheck_{args.learner}.elf")
    rows = []
    for seed in range(lo, hi + 1):
        other = seed + 1000  # a different user
        r = refrun_e4.run(learn_elf, seed)
        blk = {BLOCK + i: r["machine"].ram[BLOCK + i] for i in range(WORDS)}
        own = refrun_e4.run(rec, seed, blk)
        empty = refrun_e4.run(rec, seed)
        wrong = refrun_e4.run(rec, other, blk)
        wrong_nc = refrun_e4.run(rec_nc, other, blk)
        row = {"seed": seed, "learn_accepted_correct": accepted(r["out"]),
               "restored_accepted_correct": accepted(own["out"]),
               "restored_tokens": own["tokens"],
               "restored_tokens_per_decision": own["tokens"] / 1000,
               "empty": empty["out"].strip()[-60:], "empty_exit": empty["exit"],
               "wrong_user": wrong["out"].strip()[-60:], "wrong_user_exit": wrong["exit"],
               "wrong_user_nocheck_accepted_correct": accepted(wrong_nc["out"])}
        rows.append(row)
        print(json.dumps(row), flush=True)
    meta = {"learner": args.learner, "flags": flags, "seeds": [lo, hi], "n_recall": 1000,
            "command": "vendor/QwenPU/.venv/bin/python -I code/e4/persist_e4.py "
                       + " ".join(sys.argv[1:])}
    (ROOT / "results" / "e4" / f"persist_{args.learner}.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
