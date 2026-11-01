"""E3 GPU stage A: batched practice on QwenPU's circuit executor, every row checked against its own
ref.py trace. Follows @dreamputer-e1's code/e2_batch.py (E2): one snapshot per row, free-run,
compare each row up to its HALT. Adds: practice ELFs per world (firmware/practice_main.c),
batches sorted by trace length (practice traces vary only ~±7%, so little padding), per-world
cost shares, and the labeled skill file for each world.

  python -I code/e3/gpu_practice.py --worlds 1000-1099,1100-1159 --batch 64 --exec triton --vx \
      --out results/e3/gpu_practice                         # on the GPU pod (not run yet)
  python -I code/e3/gpu_practice.py --worlds 1000,1001 --budget 3 --batch 2 --device cpu \
      --exec eager --vx --out /tmp/dry                     # CPU dry run of the same path

Per world: exact (and the first mismatch if not), trace tokens, the practice response decoded
from the circuit's own BYTE tokens (must equal ref.py's and the bridge mirror's), the skill
block (taken from the ref.py machine after a trace the circuit matched token for token; the
trace fixes every store, so the state is the same), and two costs: gpu_seconds = the batch's
wall time × this row's share of the batch's useful tokens, and gpu_seconds_alone = the trace ×
the B = 1 rate measured on --alone worlds (what one user running one practice would see).
Read-back (review E3-9): after each batch, the longest row's skill block is read straight out of
the executor's DeltaNet state (circuit_tap.py) and compared with ref.py's.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import circuit_tap as TAP  # noqa: E402
import mirror as M  # noqa: E402
import skillfile as SF  # noqa: E402
import worlds as WL  # noqa: E402
from chipformer.rv import elf, ref  # noqa: E402
from chipformer.rv import spec as S  # noqa: E402

ROOT = HERE.parents[1]


def parse_ids(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def reference(path: str) -> dict:
    """ref.py run of one practice ELF: trace, output, skill block."""
    m = ref.Machine.from_program(elf.program(path))
    toks = m.run(10**9)
    assert m.halted and m.fault is None, (path, m.fault)
    w0 = 0x3000 >> 2
    block = b"".join(x.to_bytes(4, "little") for x in m.ram[w0:w0 + (M.SKILL_BYTES + 3) // 4])
    return {"elf": path, "trace": toks, "out": m.out.decode(), "block": block[:M.SKILL_BYTES]}


def decode_bytes(tokens: np.ndarray) -> str:
    out = []
    for t in tokens:
        fam, p = S.family(int(t))
        if fam == "BYTE":
            out.append(chr(p) if p < 256 else "?")
        elif fam == "HALT":
            break
    return "".join(out)


def make_runner(c, batch: int, mode: str, device: str):
    if mode == "fused":
        from chipformer.rv import fusedexec
        return fusedexec.FreeRun3(c, batch, device)
    from chipformer.rv import fastexec
    return fastexec.FreeRun(c, batch, device, compile_=False, v2=mode == "triton")


def run_batch(c, refs: list[dict], args):
    import torch
    fr = make_runner(c, len(refs), args.exec, args.device)
    from chipformer.rv import core
    for row, r in enumerate(refs):
        core.snapshot(c, ref.Machine.from_program(elf.program(r["elf"])))
        fr.load(row, S.tok("GO"))
    if args.device != "cpu":
        fr.capture()
        torch.cuda.synchronize()
    n = max(len(r["trace"]) for r in refs) - 1
    parts, done, t0 = [], 0, time.time()
    while done < n:
        k = min(args.chunk, n - done)
        parts.append(np.asarray(fr.run(k)))
        done += k
        print(f"  {done:,}/{n:,} steps", flush=True)
    if args.device != "cpu":
        torch.cuda.synchronize()
    return np.concatenate(parts, 1), time.time() - t0, fr


def readback(fr, c, group: list[dict]) -> dict:
    """The longest row (it halts on the batch's last step: no padding steps after its HALT)."""
    i = max(range(len(group)), key=lambda k: len(group[k]["trace"]))
    try:
        got = TAP.tap_bytes(fr.ex, c, 0x3000, M.SKILL_BYTES, row=i)
        ok = got == group[i]["block"]
    except (ValueError, KeyError, AttributeError) as e:  # e.g. an executor without st["S"]
        return {"world": group[i]["world"], "equal": False, "error": repr(e)}
    return {"world": group[i]["world"], "equal": ok}


def calibrate_alone(c, group: list[dict], args) -> dict:
    """B = 1 runs (the fastest B = 1 executor in E2 is fused) on a few worlds: the cost one user
    would see for one practice. Checked for exactness like every row."""
    import copy
    a1 = copy.copy(args)
    a1.exec = args.alone_exec
    runs = []
    for r in group:
        got, secs, _ = run_batch(c, [r], a1)
        runs.append({"world": r["world"], "seconds": round(secs, 3),
                     "trace_tokens": len(r["trace"]) - 1, "exact": check_row(got[0], r)["exact"]})
    tok = sum(x["trace_tokens"] for x in runs)
    return {"exec": a1.exec, "runs": runs, "all_exact": all(x["exact"] for x in runs),
            "seconds_per_token": sum(x["seconds"] for x in runs) / tok}


def check_row(got: np.ndarray, r: dict) -> dict:
    want = np.asarray(r["trace"][1:], dtype=np.int64)
    diff = np.nonzero(got[: len(want)] != want)[0]
    bad = int(diff[0]) if len(diff) else None
    return {"trace_tokens": len(want), "exact": bad is None,
            "first_mismatch": None if bad is None else
            {"step": bad, "got": S.name(int(got[bad])), "want": S.name(int(want[bad]))},
            "output_from_circuit": decode_bytes(got[: len(want)])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="1000-1099,1100-1159")
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--exec", default="triton", choices=("triton", "fused", "eager"))
    ap.add_argument("--vx", action="store_true", help="QwenPU's circuit (what the checkpoint holds)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--build", default=str(HERE / "build"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--prebuilt", action="store_true", help="ELFs already in OUT/elf")
    ap.add_argument("--alone", type=int, default=2, help="worlds to also run at B = 1")
    ap.add_argument("--alone-exec", default="fused", choices=("triton", "fused", "eager"))
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "gpu_practice"))
    args = ap.parse_args()
    out, build_dir = Path(args.out), Path(args.build)
    (out / "elf").mkdir(parents=True, exist_ok=True)
    (out / "skills").mkdir(exist_ok=True)
    build = json.loads((build_dir / "e3_bridge.json").read_text())
    ids = parse_ids(args.worlds)
    if not args.prebuilt:  # (the pod has no Homebrew clang: build locally, copy, --prebuilt)
        subprocess.run([str(HERE / "firmware" / "build_practice.sh"), str(build_dir),
                        str(out / "elf"), str(args.budget), *map(str, ids)], check=True)
    paths = [str(out / "elf" / f"practice_w{i}_b{args.budget}.elf") for i in ids]
    t0 = time.time()
    with Pool(args.jobs) as pool:
        refs = pool.map(reference, paths)
    print(f"ref.py traces for {len(refs)} worlds in {time.time() - t0:.0f} s", flush=True)

    # the practice ELF must do exactly what the bridge's practice() does
    bank = [w for sp in ("test", "testb", "dev")
            for w in WL.load_split(ROOT / f"results/e3/worlds/{sp}.random_glyphs.jsonl")]
    fw = M.Firmware(bank, int(build["build_id"], 16), int(build["bank_hash"], 16))
    for wid, r in zip(ids, refs):
        resp = fw.call(M.tool_call_text("practice", world_id=wid, budget=args.budget))
        r.update(world=wid, bridge_equal=(r["out"] == resp and r["block"] == fw.A.to_bytes()))
    assert all(r["bridge_equal"] for r in refs), "practice ELF differs from the bridge"

    from chipformer.rv import core
    c = core.build(vx=args.vx)
    refs.sort(key=lambda r: len(r["trace"]))  # similar lengths share a batch: less padding
    rows, batches = [], []
    for b0 in range(0, len(refs), args.batch):
        group = refs[b0:b0 + args.batch]
        got, secs, fr = run_batch(c, group, args)
        rb = readback(fr, c, group)
        useful = sum(len(r["trace"]) - 1 for r in group)
        steps = got.shape[1]
        batches.append({"rows": len(group), "steps": steps, "seconds": round(secs, 3),
                        "useful_tokens": useful, "useful_tok_per_s": round(useful / secs, 1),
                        "padding_fraction": round(1 - useful / (len(group) * steps), 4),
                        "circuit_readback": rb})
        for i, r in enumerate(group):
            res = check_row(got[i], r)
            share = (len(r["trace"]) - 1) / useful
            res.update(world=r["world"], gpu_seconds=round(secs * share, 3),
                       output_matches_ref=res["output_from_circuit"] == r["out"],
                       practice_response=r["out"])
            w = fw.bank[r["world"]]
            if res["exact"]:
                k = M.Skill.from_bytes(r["block"])
                k.name_hash, k.checksum = M.name_hash(f"w{w.wid}"), 0
                k.checksum = k.checksum_now()
                SF.save(out / "skills" / f"w{w.wid}.skill", k.to_bytes(), f"w{w.wid}", w, build)
            rows.append(res)
        print(json.dumps(batches[-1]), flush=True)
    alone = calibrate_alone(c, refs[: args.alone], args) if args.alone else None
    for r in rows:
        if alone:
            r["gpu_seconds_alone"] = round(r["trace_tokens"] * alone["seconds_per_token"], 3)
    import torch
    summary = {"command": " ".join(sys.argv), "budget": args.budget, "dreams": 10, "seed": 1,
               "batch": args.batch, "exec": args.exec, "vx": args.vx, "device": args.device,
               "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name() if args.device != "cpu" else "cpu",
               "build": build, "worlds": len(rows), "all_exact": all(r["exact"] for r in rows),
               "all_outputs_match": all(r["output_matches_ref"] for r in rows),
               "useful_tokens": sum(b["useful_tokens"] for b in batches),
               "gpu_seconds_total": round(sum(b["seconds"] for b in batches), 1),
               "batches": batches, "alone_calibration": alone,
               "all_readbacks_equal": all(b["circuit_readback"]["equal"] for b in batches),
               "cost_note": "gpu_seconds = share of a batch of --batch rows; gpu_seconds_alone = "
                            "trace x measured B=1 rate: report both",
               "skill_block_source": "ref.py machine after a trace the circuit matched exactly"}
    (out / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    if not summary["all_exact"] or (alone and not alone["all_exact"]):
        print("MISMATCH: stop and report (BRIEF 4.2)")
        sys.exit(1)


if __name__ == "__main__":
    main()
