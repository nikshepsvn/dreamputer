"""Skill persistence: learn in one machine, save the learned-state block, load it into a fresh
machine running a program that cannot learn (MODE 1), and check the skill still works.
Runs on my emulator and on the QwenPU reference machine.

Controls: the fresh program with nothing restored must report no skill; with a block from a
DIFFERENT world (cliff skill restored into the lava maze) it must not reach the exit.
"""
import subprocess
import sys
from pathlib import Path

import emu

HERE = Path(__file__).parent
REPO = sys.argv[1] if len(sys.argv) > 1 else None
BASE, SIZE = 0x5000, 0x2000


def build(name, **kw):
    elf = HERE / "bin" / f"{name}.elf"
    subprocess.run([str(HERE / "build_rv.sh"), str(elf)] + [f"-D{k}={v}" for k, v in kw.items()],
                   check=True, stderr=subprocess.DEVNULL)
    return str(elf)


def run_mine(elf, block=None):
    m = emu.Machine(elf, ram_init={BASE: block} if block else None).run()
    return m, "".join(m.out)


def run_ref(elf, block=None):
    sys.path.insert(0, REPO)
    from chipformer.rv import elf as E, ref
    m = ref.Machine.from_program(E.program(elf))
    if block:
        for i in range(0, len(block), 4):
            m.ram[(BASE >> 2) + i // 4] = int.from_bytes(block[i:i + 4], "little")
    toks = m.run(max_records=10**9)
    return m, bytes(m.out).decode(), ref.trace_stats(toks)


learn = build("p_learn", MAZE=2, NPLAN=10, SEED=7, EPISODES=60, EVAL=0)
recall = build("p_recall", MAZE=2, MODE=1)
learn_cliff = build("p_learn_cliff", MAZE=0, NPLAN=10, SEED=7, EPISODES=60, EVAL=0)

m, out = run_mine(learn)
block = bytes(m.mem[BASE:BASE + SIZE])
print("== learned (my emulator) ==\n" + out.split("final:")[1].split("\n")[0])
m_c, _ = run_mine(learn_cliff)
cliff_block = bytes(m_c.mem[BASE:BASE + SIZE])

for label, blk in [("restored lava skill", block), ("nothing restored", None),
                   ("wrong skill (cliff) restored", cliff_block)]:
    m2, out2 = run_mine(recall, blk)
    print(f"\n== fresh machine, {label} (my emulator): exit {m2.exit_code}, {m2.count} instructions ==")
    print(out2.rstrip())

if REPO:
    _, out_r, st = run_ref(recall, block)
    print(f"\n== fresh machine, restored lava skill (QwenPU reference machine): "
          f"{st['tokens']} trace tokens ==")
    print(out_r.splitlines()[0])
    _, out_r0, _ = run_ref(recall, None)
    print("== nothing restored (reference machine): " + out_r0.splitlines()[0])
