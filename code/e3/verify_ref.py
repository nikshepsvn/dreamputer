"""Verify the E3 firmware on QwenPU's reference machine (chipformer.rv.ref) against the Python
spec (worlds.py + mirror.py), byte for byte, and test skill persistence and refusals.

  vendor/QwenPU/.venv/bin/python -I code/e3/verify_ref.py [--worlds all|N] [--budget 400]
        [--dreams 10] [--seed 1] [--jobs 8] [--out results/e3/verify_ref.json]

Per world (a full scripted session on one parked machine, every response compared):
  act before start, unknown tool, malformed call, practice(log=1) (the log is every real move,
  so equal logs = the same experience), explain_skill, start + act(skill) to the end, start + 12
  seeded manual moves, save_skill; the skill block bytes after save. Also: Q12 min/max seen.
Persistence (a few worlds): fresh machine, stage the saved file, load_skill, act(skill) to the
end; controls: empty slot, wrong name, wrong world, corrupted byte, other build, and each
host-side refusal.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror as M  # noqa: E402
import refbridge as RB  # noqa: E402
import skillfile as SF  # noqa: E402
import worlds as WL  # noqa: E402

ROOT = HERE.parents[1]
WORLDS = ROOT / "results" / "e3" / "worlds"


SUFFIX = ".random_glyphs"  # or "": which drawing of the splits the bank was built from
BUILD = HERE / "build"


def bank() -> list[WL.World]:
    return [w for sp in ("test", "testb", "dev") for w in WL.load_split(WORLDS / f"{sp}{SUFFIX}.jsonl")]


def pair(build: dict):
    fw = M.Firmware(bank(), int(build["build_id"], 16), int(build["bank_hash"], 16))
    return RB.RefFirmware(BUILD), fw


class Session:
    """The same calls to the ref machine and the mirror; records the first difference."""

    def __init__(self, ref, fw) -> None:
        self.ref, self.fw = ref, fw
        self.calls = 0
        self.diff: dict | None = None
        self.tokens: dict[str, list[int]] = {}

    def call(self, fn: str, **p) -> str:
        t = M.tool_call_text(fn, **p)
        return self.raw(t, fn)

    def raw(self, t: str, label: str) -> str:
        r = RB.body_of(self.ref.call(t))
        m = self.fw.call(t)
        self.calls += 1
        self.tokens.setdefault(label, []).append(self.ref.last_stats["tokens"])
        if r != m and self.diff is None:
            self.diff = {"call": t, "ref": r, "mirror": m}
        return r


def one_world(args) -> dict:
    global SUFFIX, BUILD
    wid, budget, dreams, seed, build, SUFFIX, BUILD = args
    ref, fw = pair(build)
    s = Session(ref, fw)
    w = fw.bank[wid]
    t0 = time.time()
    s.call("act", move="up")  # before start
    s.raw("\n<function=dance>\n</function>\n", "unknown")
    s.raw("garbage without a function", "malformed")
    big = s.raw(M.tool_call_text("practice", world_id=wid, budget=70000),  # > uint16 header
                "practice_oversized")
    refused_big = big.startswith("error: budget")
    log_text = s.call("practice", world_id=wid, budget=budget, dreams=dreams, seed=seed, log=1)
    moves = "".join("URDL"[a] for (_, a, _, _) in fw.log)
    log_moves = "".join(ch for ch in log_text.split("practiced")[0] if ch in "URDL")
    block_after_practice = ref.skill_bytes() == fw.A.to_bytes()
    summary = log_text[log_text.index("practiced"):]
    s.call("explain_skill")
    s.call("start", world_id=wid)
    skill_out, n = "", 0
    while fw.at_running and n < 60:
        skill_out = s.call("act", move="skill")
        n += 1
    s.call("start", world_id=wid)
    rng = random.Random(f"verify-{wid}")
    for _ in range(12):
        if not fw.at_running:
            break
        s.call("act", move=rng.choice(WL.MOVES))
    s.call("save_skill", name=f"w{wid}")
    block_after_save = ref.skill_bytes() == fw.A.to_bytes()
    return {"world": wid, "mechanics": w.mechanics, "opt_len": w.meta["opt_len"],
            "calls": s.calls, "all_match": s.diff is None, "oversized_budget_refused": refused_big, "first_diff": s.diff,
            "log_equals_mirror_moves": log_moves == moves and len(moves) == budget,
            "block_match_after_practice": block_after_practice,
            "block_match_after_save": block_after_save,
            "practice_summary": summary.strip(), "skill_success": "SUCCESS" in skill_out,
            "skill_moves": n, "practice_tokens": s.tokens["practice"][0],
            "q_min": fw.qminmax[0], "q_max": fw.qminmax[1],
            "tokens_by_tool": {k: v for k, v in s.tokens.items()},
            "seconds": round(time.time() - t0, 1)}


def persistence(wid: int, other: int, budget: int, build: dict, tmp: Path) -> dict:
    """Learn on one machine, save; restore on fresh machines; the controls must refuse."""
    out: dict = {"world": wid, "other_world": other}
    ref, fw = pair(build)
    s = Session(ref, fw)
    s.call("practice", world_id=wid, budget=budget)
    s.call("save_skill", name="maze")
    W = fw.bank[wid]
    path = tmp / f"w{wid}.skill"
    hdr = SF.save(path, ref.skill_bytes(), "maze", W, build)
    out["header"] = hdr

    def fresh(stage: bytes | None):
        r, f = pair(build)
        if stage is not None:
            r.stage(stage)
            f.B = M.Skill.from_bytes(stage)
        return Session(r, f)

    # the restored skill acts with no practice
    block = SF.load(path, "maze", W, build)
    t = fresh(block)
    out["load"] = t.call("load_skill", name="maze", world_id=wid)
    t.call("start", world_id=wid)
    last, n = "", 0
    while t.fw.at_running and n < 60:
        last = t.call("act", move="skill")
        n += 1
    out["restored_success"] = "SUCCESS" in last
    out["restored_moves"] = n
    out["restored_tokens_total"] = t.ref.trace_tokens
    # firmware-side refusals (blocks staged without the host check)
    bad = bytearray(block)
    bad[100] ^= 1
    other_build = M.Skill.from_bytes(block)
    other_build.build_id ^= 1
    other_build.checksum = other_build.checksum_now()
    fw_cases = {"empty_slot": (None, "maze", wid), "wrong_name": (block, "lava", wid),
                "wrong_world": (block, "maze", other), "corrupted": (bytes(bad), "maze", wid),
                "other_build": (other_build.to_bytes(), "maze", wid)}
    out["firmware_refusals"] = {}
    for k, (blk, nm, w2) in fw_cases.items():
        t = fresh(blk)
        r = t.call("load_skill", name=nm, world_id=w2)
        t.call("start", world_id=w2)
        after = t.call("act", move="skill")
        out["firmware_refusals"][k] = {"response": r, "refused": r.startswith("refused"),
                                       "act_skill_after": after, "match": t.diff is None}
    # host-side refusals
    other_W = fw.bank[other]
    hb = dict(build, build_id="0x00000000")
    corrupt = tmp / "corrupt.skill"
    raw = path.read_bytes()
    corrupt.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    host_cases = {"wrong_name": (path, "lava", W, build), "wrong_world": (path, "maze", other_W, build),
                  "other_build": (path, "maze", W, hb), "corrupted": (corrupt, "maze", W, build)}
    out["host_refusals"] = {}
    for k, (p, nm, ww, bb) in host_cases.items():
        try:
            SF.load(p, nm, ww, bb)
            out["host_refusals"][k] = "ACCEPTED (bad)"
        except SF.SkillMismatch as e:
            out["host_refusals"][k] = f"refused: {e}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="all")
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--build", default=str(HERE / "build"))
    ap.add_argument("--suffix", default=".random_glyphs",
                    help='"" for the bank built from the conventional symbols (build_plain)')
    ap.add_argument("--no-persistence", action="store_true")
    ap.add_argument("--dreams", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "verify_ref.json"))
    args = ap.parse_args()
    global SUFFIX, BUILD
    SUFFIX, BUILD = args.suffix, Path(args.build)
    build = json.loads((BUILD / "e3_bridge.json").read_text())
    ids = [w.wid for w in bank()]
    if args.worlds != "all":
        ids = ids[: int(args.worlds)]
    t0 = time.time()
    with Pool(args.jobs) as pool:
        rows = pool.map(one_world, [(i, args.budget, args.dreams, args.seed, build, SUFFIX,
                                     BUILD) for i in ids])
    with tempfile.TemporaryDirectory() as td:
        pers = [] if args.no_persistence else [
            persistence(a, b, args.budget, build, Path(td))
            for a, b in ((1003, 1004), (1010, 2000), (2005, 1003), (1105, 1140))]
    toks = sorted(r["practice_tokens"] for r in rows)
    summary = {
        "command": " ".join(sys.argv), "build": build, "budget": args.budget,
        "dreams": args.dreams, "seed": args.seed, "worlds": len(rows),
        "all_responses_match": sum(r["all_match"] for r in rows),
        "logs_match": sum(r["log_equals_mirror_moves"] for r in rows),
        "blocks_match": sum(r["block_match_after_practice"] and r["block_match_after_save"]
                            for r in rows),
        "calls_compared": sum(r["calls"] for r in rows),
        "oversized_budget_refused": sum(r["oversized_budget_refused"] for r in rows),
        "learned_route_succeeds": sum(r["skill_success"] for r in rows),
        "practice_tokens_median": toks[len(toks) // 2], "practice_tokens_min": toks[0],
        "practice_tokens_max": toks[-1],
        "q_min": min(r["q_min"] for r in rows), "q_max": max(r["q_max"] for r in rows),
        "persistence_restored_success": [p["restored_success"] for p in pers],
        "persistence_cases": len(pers),
        "firmware_refusals_all_refused": bool(pers) and all(v["refused"] and v["match"] for p in pers
                                             for v in p["firmware_refusals"].values()),
        "host_refusals_all_refused": bool(pers) and all(v.startswith("refused") for p in pers
                                         for v in p["host_refusals"].values()),
        "seconds": round(time.time() - t0, 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "persistence": pers, "worlds": rows},
                                         indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    bad = [r["world"] for r in rows if not (r["all_match"] and r["log_equals_mirror_moves"]
                                            and r["block_match_after_practice"]
                                            and r["block_match_after_save"])]
    if bad:
        print("MISMATCH in worlds", bad)
        for r in rows:
            if r["first_diff"]:
                print(json.dumps(r["first_diff"], indent=1))
                break
        sys.exit(1)


if __name__ == "__main__":
    main()
