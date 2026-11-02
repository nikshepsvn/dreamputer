"""Diagnose the S2 KL result: what does the trained model predict on ordinary text?
Prints greedy continuations (r = 0) and the top next tokens at a few prompt positions.

  python -I code/e5/probe_collapse.py --ckpt runs/s2_full/final.pt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import inject as I  # noqa: E402
import kl_check as KC  # noqa: E402
import train as TR  # noqa: E402


def main() -> None:
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TR.MODEL)
    st = torch.load(a.ckpt, map_location="cpu")
    model, lora, proj = TR.build_model(st["mode"], "cuda", torch.bfloat16)
    TR.load_trained(st["trained"], lora, proj)
    model.eval()
    inj = I.attach(model, proj) if proj is not None else None
    for kind, text in KC.PROMPTS[:4]:
        ids = KC.encode(tok, kind, text)
        if inj is not None:
            inj.readout = None
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
            top = [tok.decode(int(t)) for t in lg.argmax(-1)[:12]]
            g = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=16, do_sample=False)
        print(repr(text[:40]), "| argmax at first 12 positions:", top)
        print("   greedy:", repr(tok.decode(g[0, len(ids):])))
    for on in (False,):
        I.set_lora(lora, on)
        ids = KC.encode(tok, *KC.PROMPTS[0])
        with torch.no_grad():
            g = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=16, do_sample=False)
        print("LoRA off, r=None:", repr(tok.decode(g[0, len(ids):])))


if __name__ == "__main__":
    main()
