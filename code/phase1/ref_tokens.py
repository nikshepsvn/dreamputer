"""Run an ELF on the QwenPU repo's reference RV32 machine and report its exact trace tokens."""
import sys, time
repo, elf_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from chipformer.rv import elf, ref
t = time.time()
m = ref.Machine.from_program(elf.program(elf_path))
toks = m.run(max_records=10**9)
st = ref.trace_stats(toks)
print(bytes(m.out).decode()[-400:])
print("exit", m.exit_code, "fault", m.fault, "stats", st, "secs", round(time.time() - t, 1))
