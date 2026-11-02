"""H5 text fidelity (docs/e5/DESIGN.md §7), following QwenPU's rv/textcheck.py (Divyansh
Agrawal, MIT): on q35/report.PROMPTS (16 chat and raw prompts, copied below), base Qwen's greedy
32-token continuations, then teacher-forced next-token distributions on prompt + continuation;
mean KL(base || model) over positions. Noise floor: KL(base sdpa || base eager attention).

  (a) the trained model with no skill loaded (r = 0)
  (b) the trained model with a real readout on every token: prompt i gets dev world i's skill
      at a random reachable state (seeded), so 16 different worlds and states

The noise floor only changes the full-attention layers (1 in 4; DeltaNet layers are the same
kernels either way), so it is a loose floor.

Bar (a): mean KL <= 0.02 nats and top-1 agreement >= 0.97. (b) is reported.

  python -I code/e5/kl_check.py --ckpt runs/s2/final.pt --out results/e5/gpu/kl_s2.json
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import inject as I  # noqa: E402
import train as TR  # noqa: E402

N_NEW = 32
PROMPTS = [  # chipformer/q35/report.py PROMPTS (QwenPU @ 5af1fc0)
    ("chat", "Explain why the sky is blue in two sentences."),
    ("raw", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'),
    ("chat", "What is 37 * 43? Think step by step."),
    ("chat", "Traduis en français : The weather is lovely today and I want to go for a walk."),
    ("chat", "写一首关于秋天的短诗。"),
    ("chat", "List three differences between TCP and UDP."),
    ("raw", "The CHIP-8 is a virtual machine from the 1970s that"),
    ("raw", "Q: If a train leaves at 3pm travelling 60 km/h, how far has it gone by 5:30pm?\nA:"),
    ("chat", "Write a haiku about a lighthouse."),
    ("chat", "Give me a Python one-liner that reverses the words in a sentence."),
    ("chat", "What causes the seasons on Earth?"),
    ("raw", "In 1969, Apollo 11"),
    ("chat", "Summarise the plot of Romeo and Juliet in three sentences."),
    ("chat", "Solve for x: 3x + 7 = 22."),
    ("raw", "SELECT name, COUNT(*) FROM orders"),
    ("chat", "¿Cuál es la capital de Australia y por qué no es Sídney?"),
]


def encode(tok, kind: str, text: str) -> list[int]:
    if kind == "chat":
        return tok.apply_chat_template([{"role": "user", "content": text}],
                                       add_generation_prompt=True, return_tensors="pt",
                                       enable_thinking=False)["input_ids"][0].tolist()
    return tok(text).input_ids


@torch.no_grad()
def logprobs(model, seqs, dev, inj=None, rs=None) -> list[torch.Tensor]:
    """rs: one readout vector per sequence (applied at every token), or None."""
    out = []
    for i, g in enumerate(seqs):
        if inj is not None:
            inj.readout = None if rs is None else rs[i].expand(1, len(g), D.K).to(dev)
        lg = model(input_ids=torch.tensor([g], device=dev)).logits[0].float()
        out.append(torch.log_softmax(lg, -1).cpu())
    if inj is not None:
        inj.readout = None
    return out


def kl(a, b) -> list[float]:
    return [float((p.exp() * (p - q)).sum(-1).mean()) for p, q in zip(a, b)]


def top1(a, b) -> list[float]:
    return [float((p.argmax(-1) == q.argmax(-1)).float().mean()) for p, q in zip(a, b)]


@torch.no_grad()
def select_kl(ckpt: str, select: str, dev: str = "cuda") -> dict:
    """KL on generic_text.py's 'select' set (the set the KD weight is chosen on; never the H5
    prompts): (a) r = 0 and (b) a dev-world readout at a random reachable state per sequence.
    Streams one sequence at a time (full-vocab logprobs for the whole set would not fit)."""
    from transformers import AutoModelForCausalLM
    seqs = torch.load(select)["select"]
    base = AutoModelForCausalLM.from_pretrained(TR.MODEL, dtype=torch.bfloat16).to(dev).eval()
    st = torch.load(ckpt, map_location="cpu")
    model, lora, proj = TR.build_model(st["mode"], dev, torch.bfloat16)
    TR.load_trained(st["trained"], lora, proj)
    model.eval()
    inj = I.attach(model, proj) if proj is not None else None
    rng = random.Random("e5-kl-select")
    worlds = D.load_split("A-dev")
    ka, ta, kb, tb = [], [], [], []
    for i, g in enumerate(seqs):
        x = torch.tensor([g], device=dev)
        lb = torch.log_softmax(base(input_ids=x).logits[0].float(), -1)
        w = worlds[i % len(worlds)]
        bd = D.world_bundle(w, "high", 0)
        r = torch.from_numpy(bd["table"][rng.choice(bd["states"])].astype(np.float32) / D.ONE)
        for rr, kk, tt in ((torch.zeros(D.K), ka, ta), (r, kb, tb)):
            if inj is not None:
                inj.readout = rr.expand(1, len(g), D.K).to(dev)
            lm = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
            kk.append(float((lb.exp() * (lb - lm)).sum(-1).mean()))
            tt.append(float((lb.argmax(-1) == lm.argmax(-1)).float().mean()))
        if inj is not None:
            inj.readout = None
    return {"ckpt": ckpt, "select": select, "n": len(seqs),
            "a_kl_mean": float(np.mean(ka)), "a_top1_mean": float(np.mean(ta)),
            "b_kl_mean": float(np.mean(kb)), "b_top1_mean": float(np.mean(tb))}


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", help="generic_text.py output: KL on its select set instead")
    a = ap.parse_args()
    dev = "cuda"
    if a.select:
        res = select_kl(a.ckpt, a.select, dev)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return
    tok = AutoTokenizer.from_pretrained(TR.MODEL)
    prompts = [encode(tok, k, t) for k, t in PROMPTS]
    base = AutoModelForCausalLM.from_pretrained(TR.MODEL, dtype=torch.bfloat16).to(dev).eval()
    with torch.no_grad():
        seqs = [base.generate(torch.tensor([p], device=dev), max_new_tokens=N_NEW,
                              do_sample=False)[0].tolist() for p in prompts]
    lb = logprobs(base, seqs, dev)
    del base
    gc.collect()
    torch.cuda.empty_cache()
    eager = AutoModelForCausalLM.from_pretrained(TR.MODEL, dtype=torch.bfloat16,
                                                 attn_implementation="eager").to(dev).eval()
    le = logprobs(eager, seqs, dev)
    del eager
    gc.collect()
    torch.cuda.empty_cache()
    st = torch.load(a.ckpt, map_location="cpu")
    model, lora, proj = TR.build_model(st["mode"], dev, torch.bfloat16)
    TR.load_trained(st["trained"], lora, proj)
    model.eval()
    inj = I.attach(model, proj) if proj is not None else None
    la = logprobs(model, seqs, dev, inj, [torch.zeros(D.K)] * len(seqs))
    rng = random.Random("e5-kl")
    rs, src = [], []
    for w in D.load_split("A-dev")[:len(seqs)]:
        b = D.world_bundle(w, "high", 0)
        s = rng.choice(b["states"])
        rs.append(torch.from_numpy(b["table"][s].astype(np.float32) / D.ONE))
        src.append([w.wid, s])
    lr = logprobs(model, seqs, dev, inj, rs) if inj is not None else la
    res = {"ckpt": a.ckpt, "mode": st["mode"], "n_prompts": len(seqs), "n_new": N_NEW,
           "kl_noise_floor_mean": float(np.mean(kl(lb, le))),
           "a_kl_no_skill_mean": float(np.mean(kl(lb, la))),
           "a_top1_no_skill_mean": float(np.mean(top1(lb, la))),
           "a_bitwise_identical": all(torch.equal(p, q) for p, q in zip(lb, la)),
           "b_kl_readout_every_token_mean": float(np.mean(kl(lb, lr))),
           "b_top1_readout_every_token_mean": float(np.mean(top1(lb, lr))),
           "b_readout_world_state": src,
           "noise_floor_note": "loose: sdpa vs eager changes only the full-attention layers",
           "kl_noise_floor": kl(lb, le), "a_kl": kl(lb, la), "b_kl": kl(lb, lr)}
    res["a_pass"] = res["a_kl_no_skill_mean"] <= 0.02 and res["a_top1_no_skill_mean"] >= 0.97
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
