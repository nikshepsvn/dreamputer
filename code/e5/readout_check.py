"""Review E5-11: code/e5/data.py readout() vs the RV32 write_readout() on ref.py, word for word.

Builds code/e5/fw/e3_readout.c (E3's pinned e3.c + write_readout) with E3's flags and link map
for a bank of sample worlds (renumbered 1..n: E3's WorldRec keeps ids in uint16), runs it on
QwenPU's ref.py through E3's RefFirmware, and after every tool call compares RAM 0x5800..+34
words with the Python readout of the mirror's skill at the mirror's focus state. Calls per world:
start, a few acts (before practice: no skill, w0 = 0), practice(budget), start, acts along the
learned route plus random moves.

  vendor/QwenPU/.venv/bin/python -I code/e5/readout_check.py --splits A-dev:6,A-test-mech:6 \
      --budget 200 --json results/e5/readout_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402

PIN = HERE / "pinned" / "e3_fw"
PIN_SHA = {"e3.c": "6dae8a5c8782ac1aa0d14c6c36dc3c11506875af2e6dd1e028f22909312e3922",
           "link.ld": "83b79273b834f86f79e587f654eb5c345406c6c76da16e4030f23dccb9a3ffcd",
           "gen_bank.py": "a5e5e8bbc89201fe53747d0853f86fc21719999c2b17d7eb021530b034c64857",
           "refbridge.py": "500504e2d91ef0c9463b43198de3e515c074e839b155a65f1c4723b5b1b366e9"}
QENV = ROOT.parent.parent.parent / "vendor" / "QwenPU" / "chipformer" / "rv" / "env"
LLVM = Path("/opt/homebrew/opt/llvm/bin")
LLD = "/opt/homebrew/opt/lld@20/bin/ld.lld"
READOUT_ADDR, NW = 0x5800, 2 + D.K
RDO_MAGIC = 0x52444F31


def check_pins() -> None:
    for f, sha in PIN_SHA.items():
        got = hashlib.sha256((PIN / f).read_bytes()).hexdigest()
        if got != sha:
            raise SystemExit(f"pinned {f} changed: {got}")


def qenv() -> Path:
    for p in (QENV, ROOT / "vendor" / "QwenPU" / "chipformer" / "rv" / "env"):
        if (p / "rt.h").exists():
            return p
    raise SystemExit("QwenPU env (rt.h, crt0.S) not found")


def build(worlds, out: Path) -> Path:
    sys.modules["worlds"] = D.WL
    sys.path.insert(0, str(PIN))
    import gen_bank as GB  # noqa: E402
    jl = out / "bank_worlds.jsonl"
    jl.write_text("".join(json.dumps(w.to_json()) + "\n" for w in worlds))
    sys.argv = ["gen_bank.py", str(out / "bank.h"), str(jl)]
    GB.main()
    env = qenv()
    elf = out / "e3_readout.elf"
    cmd = [str(LLVM / "clang"), "--target=riscv32-unknown-elf", "-march=rv32im_zba", "-mabi=ilp32",
           "-O2", "-ffreestanding", "-fno-builtin", "-nostdlib", "-static", "-mno-relax", "-fno-pic",
           "-fno-stack-protector", "-Wall", "-Wextra", "-DBRIDGE", "-DBUILD_ID=0xe5e5e5e5u",
           f"-I{env}", f"-I{out}", f"-I{PIN}", f"--ld-path={LLD}", f"-Wl,-T,{PIN / 'link.ld'}",
           "-Wl,--no-relax", "-o", str(elf), str(env / "crt0.S"), str(HERE / "fw" / "e3_readout.c")]
    subprocess.run(cmd, check=True)
    nm = subprocess.run([str(LLVM / "llvm-nm"), str(elf)], capture_output=True, text=True).stdout
    sym = {l.split()[2]: int(l.split()[0], 16) for l in nm.splitlines() if len(l.split()) == 3}
    assert sym["READOUT"] == READOUT_ADDR and sym["A"] == 0x3000, sym
    bh = next(l for l in (out / "bank.h").read_text().splitlines() if "BANK_HASH" in l)
    (out / "e3_bridge.json").write_text(json.dumps({
        "elf": elf.name, "skill_addr": 0x3000, "stage_addr": 0x4400, "skill_bytes": 4840,
        "build_id": "0xe5e5e5e5", "bank_hash": bh.split()[2].rstrip("u")}))
    return elf


def s32(v: int) -> int:
    return v - (1 << 32) if v & 0x80000000 else v


def expected(fw, w) -> list[int]:
    sk = fw.A
    if fw._w is None or sk.magic != D.MR.SKILL_MAGIC or sk.world_id != w.wid:
        return [0] * NW
    s = fw.at_s if fw.at_running else w.start
    return [RDO_MAGIC - (1 << 32) if RDO_MAGIC & 0x80000000 else RDO_MAGIC, sk.world_id] + \
        [int(v) for v in D.readout(w, sk, s)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="A-dev:6,A-test-mech:6")
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--acts", type=int, default=12)
    ap.add_argument("--json")
    a = ap.parse_args()
    argv = list(sys.argv)
    check_pins()
    worlds, src = [], []
    for spec in a.splits.split(","):
        name, rng_s = spec.split(":")  # "A-dev:10" (first 10) or "A-test-mech:250-500"
        lo, hi = (0, int(rng_s)) if "-" not in rng_s else map(int, rng_s.split("-"))
        for w in D.load_split(name)[lo:hi]:
            src.append({"split": name, "wid": w.wid})
            w2 = D.WL.World.from_json(w.to_json())
            w2.wid = len(worlds) + 1
            worlds.append(w2)
    tmp = Path(tempfile.mkdtemp(prefix="e5_rdo_"))
    elf = build(worlds, tmp)
    sys.path.insert(0, str(PIN))
    import refbridge as RB  # noqa: E402
    MT = D.MR.tool_call_text
    rec = {"elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(), "budget": a.budget,
           "worlds": [], "calls": 0, "words_compared": 0, "nonzero_words_compared": 0,
           "calls_with_skill": 0, "key_state_readouts": 0, "mismatches": 0,
           "first_mismatch": None}
    t0 = time.time()
    for w, sinfo in zip(worlds, src):
        rf = RB.RefFirmware(tmp)
        fw = D.MR.Firmware(worlds, 0xE5E5E5E5, 0)
        rng = random.Random(f"e5-rdo:{sinfo['wid']}")
        calls = [MT("start", world_id=w.wid)] + [MT("act", move=rng.choice(D.WL.MOVES))
                                                    for _ in range(3)]
        calls += [MT("practice", world_id=w.wid, budget=a.budget), MT("start", world_id=w.wid)]
        _, route, _ = D.practice(w, a.budget)
        calls += [MT("act", move=D.WL.MOVES[m]) for m in route[:a.acts // 2]]
        calls += [MT("act", move=rng.choice(D.WL.MOVES)) for _ in range(a.acts // 2)]
        calls += [MT("start", world_id=w.wid)] + [MT("act", move="skill") for _ in range(4)]
        # the true shortest path: in key/door worlds it passes the key, so key-holding states
        # (state index >= ns) are read out too
        calls += [MT("start", world_id=w.wid)] + [MT("act", move=D.WL.MOVES[m])
                                                    for m in (D.WL.bfs(w) or [])[:30]]
        nmis = 0
        for c in calls:
            got_resp = RB.body_of(rf.call(c))
            want_resp = fw.call(c)
            assert got_resp == want_resp, (sinfo, c, got_resp, want_resp)
            got = [s32(v) for v in rf.m.ram[READOUT_ADDR // 4:READOUT_ADDR // 4 + NW]]
            want = expected(fw, w)
            rec["calls"] += 1
            rec["words_compared"] += NW
            rec["nonzero_words_compared"] += sum(v != 0 for v in want)
            rec["calls_with_skill"] += want[0] != 0
            rec["key_state_readouts"] += bool(want[0] and fw.at_running and fw.at_s >= w.ns)
            bad = [i for i in range(NW) if got[i] != want[i]]
            if bad:
                nmis += len(bad)
                if rec["first_mismatch"] is None:
                    rec["first_mismatch"] = {"world": sinfo, "call": c, "words": bad[:8],
                                             "got": got, "want": want}
        rec["mismatches"] += nmis
        rec["worlds"].append({**sinfo, "bank_id": w.wid, "mechanics": w.mechanics,
                              "calls": len(calls), "mismatched_words": nmis,
                              "trace_tokens": rf.trace_tokens})
        print(json.dumps(rec["worlds"][-1]), flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["argv"] = argv
    print(json.dumps({k: v for k, v in rec.items() if k != "worlds"}, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
