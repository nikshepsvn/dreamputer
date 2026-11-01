"""Teacher-forced check of an ELF on a QwenPU checkpoint's own chip layers (HF modules), like
QwenPU's chipformer/rv/vxcheck.py check(), but it records the first mismatch's raw prediction and
the output-code dims there instead of crashing on a non-rv id.

--echo (default on): the merged checkpoint has the P3 text bridge, so every putchar is a BYTE
record followed by its echo, the Qwen token of that byte, which the circuit predicts
(chipformer/rv/bridge.py, Session.run). The expected stream is built the same way: the raw
reference trace with each BYTE's echo inserted after it. The final HALT echo (a newline) is
Qwen's to predict, so it is not checked. --no-echo reproduces vxcheck's raw-trace check.

  python -I code/ckpt_check.py MODEL ELF [--steps N] [--start-report N] [--json OUT]
"""
import argparse
import json
import time

import torch

from chipformer.rv import core, elf, hf, ref
from chipformer.rv import spec as S
from chipformer.rv.chat import RvChat


def name_or_raw(chat: RvChat, model_id: int | None) -> str:
    if model_id is None:
        return "None (Qwen position)"
    if model_id < chat.v0:
        return f"Qwen id {model_id} {chat.tok.decode([model_id])!r}"
    try:
        return S.name(model_id - chat.v0)
    except ValueError:
        return f"non-rv model id {model_id}"


def expected_stream(chat: RvChat, trace: list[int], echo: bool) -> list[int]:
    """Model ids of the stream from GO: chip tokens (v0 + t) with each putchar's echo (a Qwen
    id) after its BYTE token, as bridge.Session.run pushes them; the final HALT echo is left out."""
    out = []
    for t in trace:
        out.append(chat.v0 + t)
        fam, p = S.family(t)
        if echo and fam == "BYTE":
            out.append(chat.T.printable[p] if p < len(chat.T.printable) else chat.T.NL)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("elf")
    ap.add_argument("--steps", type=int, default=10**9)
    ap.add_argument("--json")
    ap.add_argument("--no-echo", action="store_true")
    args = ap.parse_args()
    chat = RvChat(args.model, chip_only=True)
    prog = elf.program(args.elf)
    trace = ref.Machine.from_program(prog).run(10**9)[: args.steps + 1]
    want = expected_stream(chat, trace, echo=not args.no_echo)
    ids = chat.prompt_ids([{"role": "user", "content": "Hi"}])
    ccache = chat._chip_cache()
    h = chat.cm.embed_tokens(torch.tensor([ids], device=chat.dev))
    with torch.no_grad():
        for L in range(chat.n_chip):
            h = chat.cm.layers[L](h, position_embeddings=None, attention_mask=None,
                                  position_ids=None, past_key_values=ccache)
    core.snapshot(chat.c, ref.Machine.from_program(prog))
    hf.inject(chat.c, ccache)
    if chat.graph is None:
        chat._capture()
    g, bad, t0 = len(ids), None, time.time()
    for i in range(len(want) - 1):
        hc = chat._chip_step(want[i], g, ccache)
        g += 1
        got = chat.circuit_token(hc)
        if got != want[i + 1]:
            code = hc[chat.code_dims].float().cpu().tolist()
            bad = {"step": i, "want": name_or_raw(chat, want[i + 1]),
                   "got": name_or_raw(chat, got),
                   "prev_tokens": [name_or_raw(chat, t) for t in want[max(0, i - 8): i + 1]],
                   "code_dims": code}
            break
        if i % 20000 == 0:
            print(f"  step {i:,} ok ({time.time() - t0:.0f} s)", flush=True)
    rec = {"elf": args.elf, "echo": not args.no_echo, "steps_checked": i + 1 if bad is None else bad["step"],
           "trace_len": len(want) - 1, "mismatch": bad, "seconds": round(time.time() - t0, 1),
           "prompt_len": len(ids)}
    print(json.dumps(rec, indent=1), flush=True)
    if args.json:
        json.dump(rec, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
