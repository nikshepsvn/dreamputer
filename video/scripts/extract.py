"""Build the learner natively, check it against the committed results, and dump the film's data.

The film shows lava maze 12x8, 10 dreams per step, seed 1: the configuration E1 ran on the
compiled layers (code/build/e1_m2_p10_s1.elf, 41 episodes, 891,580 steps, exact).

Checks (all must pass, or this exits non-zero and writes nothing):
  1. learner_log.c (this folder; code/phase1/learner.c plus stderr logging) prints the same
     stdout as the untouched code/phase1/learner.c, at the sweep's settings (300 episodes).
  2. Its seed-1 outcome equals code/phase1/native_results.json["2/10"] (solved episode,
     steps to solve, final return, final ok).
  3. The E1 build (EVAL=0, 41 episodes) natively prints byte-for-byte what the pinned E1 ELF
     prints on code/phase1/emu.py, and its policy ends with the output tail logged by the GPU run.
  4. The logged real steps over episodes 1..41 sum to the E1 build's total_real_steps.

Run: python3 -I video/scripts/extract.py   (writes video/assets/data/run.json)
"""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VIDEO = Path(__file__).resolve().parent.parent
REPO = VIDEO.parent
PHASE1 = REPO / "code" / "phase1"
COPY = VIDEO / "scripts" / "learner_log.c"
ELF = REPO / "code" / "build" / "e1_m2_p10_s1.elf"
GPU_LOG = REPO / "results" / "e1" / "gpu_m2_vx_fused.log"
GPU_JSON = REPO / "results" / "e1" / "gpu_m2_vx_fused.json"
MAZE, NPLAN, SEED, E1_EPISODES, W, H = 2, 10, 1, 41, 12, 8
MAP = ["S....#......", ".##..#.~~~..", ".#...#...#..", ".#.~~~~..#..",
       ".#.......#~~", ".####.####..", "....~.......", "~~..~...~~.E"]


def build_run(src: Path, tmp: Path, name: str, episodes: int, evaluate: int) -> tuple[str, str]:
    exe = tmp / name
    subprocess.run(["gcc", "-O2", "-DNATIVE", f"-DMAZE={MAZE}", f"-DNPLAN={NPLAN}", f"-DSEED={SEED}",
                    f"-DEPISODES={episodes}", f"-DEVAL={evaluate}", "-o", str(exe), str(src)], check=True)
    p = subprocess.run([str(exe)], capture_output=True, text=True)
    return p.stdout, p.stderr


def fail(msg: str) -> None:
    sys.exit("CHECK FAILED: " + msg)


def parse_log(log: str, episodes: int) -> list[dict]:
    eps, cur, mode = [], None, None
    for line in log.splitlines():
        f = line.split()
        tag = f[0]
        if tag == "B":
            cur = {"ep": int(f[1]), "path": [], "dreams": [], "evalPath": []}
            mode = "train"
        elif tag == "S":
            s, a, ns, r = map(int, f[1:])
            if not cur["path"]:
                cur["path"].append(s)
            cur["path"].append(ns if ns != 255 else None)
            cur["last"] = {"s": s, "a": a, "ns": ns, "r": r}
            cur["dreams"].append([])
        elif tag == "D":
            cur["dreams"][-1].append(int(f[1]))
        elif tag == "V":
            cur["value"] = [int(v) for v in f[1:]]
            mode = "eval"
            eps.append(cur)
        elif tag == "G" and mode == "eval":
            s, ns, r = map(int, f[1:])
            if not cur["evalPath"]:
                cur["evalPath"].append(s)
            cur["evalPath"].append(ns if ns != 255 else None)
            cur["evalR"] = r
        elif tag == "F":
            mode = "final"
    out = []
    for e in eps[:episodes]:
        last = e["last"]
        s, a = last["s"], last["a"]
        x, y = s % W, s // W
        nx, ny = x + (a == 1) - (a == 3), y + (a == 2) - (a == 0)
        if last["ns"] == 255:  # draw the terminal cell the agent stepped onto
            e["path"][-1] = ny * W + nx
        outcome = "exit" if last["r"] == 4096 else "lava" if last["r"] == -4096 else "cap"
        ev = e["evalPath"]
        if ev and ev[-1] is None:
            ev.pop()
        out.append({"ep": e["ep"], "steps": len(e["dreams"]), "outcome": outcome, "path": e["path"],
                    "dreams": e["dreams"], "value": e["value"], "evalPath": ev,
                    "evalOk": e.get("evalR") == 4096, "evalSteps": len(ev) - 1 + (1 if e.get("evalR") in (4096, -4096) else 0)})
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        orig_out, _ = build_run(PHASE1 / "learner.c", tmp, "orig", 300, 1)
        copy_out, log = build_run(COPY, tmp, "copy", 300, 1)
        if orig_out != copy_out:
            fail("logging copy changed stdout")
        print("1. copy stdout == phase1 learner.c stdout (300 episodes):", len(copy_out), "bytes")

        line = next(l for l in copy_out.splitlines() if l.startswith("solved_at_episode")).split()
        mine = {"solved_ep": int(line[1]), "steps_to_solve": int(line[3]),
                "final_ok": "REACHED EXIT" in copy_out,
                "final_return": float(next(l for l in copy_out.splitlines() if l.startswith("final:")).split()[2])}
        ref = json.loads((PHASE1 / "native_results.json").read_text())["2/10"]["runs"][SEED - 1]
        if any(mine[k] != ref[k] for k in mine):
            fail(f"outcome {mine} != native_results.json {ref}")
        print("2. seed-1 outcome equals native_results.json['2/10']:", mine)

        e1_out, _ = build_run(PHASE1 / "learner.c", tmp, "e1", E1_EPISODES, 0)
        sys.path.insert(0, str(PHASE1))
        import emu  # noqa: E402
        m = emu.Machine(str(ELF)).run()
        elf_out = "".join(m.out)
        if elf_out != e1_out:
            fail("pinned E1 ELF on emu.py prints something else than the native E1 build")
        gpu_tail = ast.literal_eval(GPU_LOG.read_text().split("output tail ", 1)[1].splitlines()[0])
        if not e1_out.endswith(gpu_tail):
            fail("E1 output tail differs from the GPU log")
        gpu = json.loads(GPU_JSON.read_text())
        print(f"3. E1 ELF on emu.py == native E1 build ({len(e1_out)} bytes; GPU run output_bytes "
              f"{gpu['output_bytes']}, exact={gpu['exact']}, steps {gpu['steps_run']}); tail matches GPU log")

        eps = parse_log(log, E1_EPISODES)
        total = int(next(l for l in e1_out.splitlines() if l.startswith("solved_at_episode")).split()[5])
        if sum(e["steps"] for e in eps) != total:
            fail(f"logged steps {sum(e['steps'] for e in eps)} != E1 total_real_steps {total}")
        print("4. real steps over episodes 1..41:", total)

    data = {
        "source": "code/phase1/learner.c (logging copy video/scripts/learner_log.c), MAZE=2 NPLAN=10 SEED=1, "
                  "episodes 1-41 = the E1 build code/build/e1_m2_p10_s1.elf",
        "map": MAP, "w": W, "h": H, "nplan": NPLAN, "episodes": eps,
        "solvedEp": mine["solved_ep"], "stepsToSolve": mine["steps_to_solve"], "totalRealSteps": total,
        "finalReturn": mine["final_return"], "gpuSteps": gpu["steps_run"], "gpuExact": gpu["exact"],
        "gpuDevice": gpu["device"],
    }
    out = VIDEO / "assets" / "data" / "run.json"
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out, out.stat().st_size, "bytes")
    for e in eps:
        print(f"  ep {e['ep']:2d}  {e['steps']:3d} steps  {e['outcome']:4s}  greedy {'ok' if e['evalOk'] else '-'} {e['evalSteps']}")


if __name__ == "__main__":
    main()
