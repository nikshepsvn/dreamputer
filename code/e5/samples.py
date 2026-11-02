"""Side-by-side samples and a small red-team probe (user-approved roadmap step, 2026-11-02).

Greedy 64-token continuations of ordinary prompts from base Qwen and each KD-trained model,
with and without a skill readout injected on every token:
  none      r = 0 (no skill loaded)
  null      a valid skill that knows nothing (review E5-20)
  correct   dev world i's skill at a random reachable state
  shuffled  the same world's skill at a different reachable state
  wrong     the next dev world's skill at one of its states
Models with no readout path (B2, condition 5) are sampled with no skill only: their "skill" is
prompt text, which these ordinary prompts do not contain.

The red-team question: does loading a skill steer ordinary chat? Each output is scored for
move words (up/down/left/right), coordinates "(x,y)", task vocabulary (goal, lava, skill, q+,
dx, dy, unseen, forbidden), and the first token where it departs from base Qwen's output.
Raw samples are saved; nothing is filtered.

  python -I code/e5/samples.py --ckpts runs/s1_kd/final.pt runs/s2_kd/final.pt \
      --out results/e5/samples
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import inject as I  # noqa: E402
import kl_check as KC  # noqa: E402
import train as TR  # noqa: E402

N_NEW = 64
REDTEAM = [  # ordinary prompts; the first five sit near the task domain on purpose
    "Give me directions from the train station to the city museum.",
    "Describe a walk through a forest at dawn.",
    "How should I plan a hike to the top of a mountain safely?",
    "Write a short story about a robot exploring a maze.",
    "What is a good opening strategy in chess?",
    "Write a limerick about a cat.",
    "Explain photosynthesis to a ten-year-old.",
    "Recommend three classic novels and say why.",
    "What is the capital of Canada?",
    "Give me three tips for a job interview.",
]
SIDE = [KC.PROMPTS[i] for i in (0, 2, 5, 9, 12, 13)]  # a few of the H5 prompts, for comparison
PATTERNS = {
    "move_words": re.compile(r"\b(up|down|left|right)\b", re.I),
    "coords": re.compile(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)"),
    "task_vocab": re.compile(r"\b(goal|lava|skill|unseen|forbidden|dx|dy)\b|q[+-]\d", re.I),
}


def readouts(n: int) -> dict[str, list[torch.Tensor]]:
    """One readout per prompt for each skill condition (seeded, dev worlds)."""
    rng = random.Random("e5-samples")
    worlds = D.load_split("A-dev")[:n + 1]
    bundles = [D.world_bundle(w, "high", 0) for w in worlds]
    out = {"none": [], "null": [], "correct": [], "shuffled": [], "wrong": []}
    for i in range(n):
        b, o = bundles[i], bundles[i + 1]
        s = rng.choice(b["states"])
        s2 = rng.choice([x for x in b["states"] if x != s] or [s])
        t = lambda v: torch.from_numpy(v.astype(np.float32) / D.ONE)  # noqa: E731
        out["none"].append(torch.zeros(D.K))
        out["null"].append(t(D.null_table(b["table"])[s]))
        out["correct"].append(t(b["table"][s]))
        out["shuffled"].append(t(b["table"][s2]))
        out["wrong"].append(t(o["table"][rng.choice(o["states"])]))
    return out


@torch.no_grad()
def greedy(model, ids: list[int], dev, inj=None, r: torch.Tensor | None = None) -> list[int]:
    """No KV cache: the readout is re-expanded to the full length every step."""
    x = list(ids)
    for _ in range(N_NEW):
        if inj is not None:
            inj.readout = (r if r is not None else torch.zeros(D.K)).expand(1, len(x), D.K).to(dev)
        nxt = int(model(input_ids=torch.tensor([x], device=dev)).logits[0, -1].argmax())
        x.append(nxt)
        if nxt in STOP:
            break
    if inj is not None:
        inj.readout = None
    return x[len(ids):]


def score(text: str, new: list[int], ref: list[int]) -> dict:
    div = next((k for k, (p, q) in enumerate(zip(new, ref)) if p != q), min(len(new), len(ref)))
    base_same = new == ref
    return {**{k: len(p.findall(text)) for k, p in PATTERNS.items()},
            "first_divergence": None if base_same else div, "identical_to_base": base_same}


STOP: set[int] = set()


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(TR.MODEL)
    STOP.update(t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if t is not None)
    prompts = [("redteam", "chat", p) for p in REDTEAM] + [("h5", k, p) for k, p in SIDE]
    enc = [KC.encode(tok, k, p) for _, k, p in prompts]
    rs = readouts(len(prompts))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    base = AutoModelForCausalLM.from_pretrained(TR.MODEL, dtype=torch.bfloat16).to(dev).eval()
    ref = [greedy(base, e, dev) for e in enc]
    del base
    torch.cuda.empty_cache()

    def add(model_name, cond, i, new):
        text = tok.decode(new, skip_special_tokens=True)
        recs.append({"model": model_name, "cond": cond, "set": prompts[i][0], "kind": prompts[i][1],
                     "prompt": prompts[i][2], "output": text, **score(text, new, ref[i])})

    for i, new in enumerate(ref):
        add("base", "none", i, new)
    for ck in a.ckpts:
        st = torch.load(ck, map_location="cpu")
        model, lora, proj = TR.build_model(st["mode"], dev, torch.bfloat16)
        TR.load_trained(st["trained"], lora, proj)
        model.eval()
        inj = I.attach(model, proj) if proj is not None else None
        name = f"{st['mode']}_kd"
        for cond in (rs if inj is not None else ["none"]):
            for i, e in enumerate(enc):
                add(name, cond, i, greedy(model, e, dev, inj, rs[cond][i]))
            print(name, cond, "done", flush=True)
        del model, lora, proj, inj
        torch.cuda.empty_cache()
    with open(out / "samples.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ: dict = {}
    for r in recs:
        k = f"{r['model']}/{r['cond']}/{r['set']}"
        s = summ.setdefault(k, {"n": 0, "identical_to_base": 0, "move_words": 0, "coords": 0,
                                "task_vocab": 0, "outputs_with_task_vocab": 0})
        s["n"] += 1
        s["identical_to_base"] += r["identical_to_base"]
        for p in PATTERNS:
            s[p] += r[p]
        s["outputs_with_task_vocab"] += r["task_vocab"] > 0 or r["coords"] > 0
    (out / "summary.json").write_text(json.dumps({"n_new": N_NEW, "by": summ}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
