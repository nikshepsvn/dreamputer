"""Generic text for the KD term (docs/e5/DESIGN.md §3, KD deviation; review conditions).

Two disjoint sets, tokenised for Qwen3.5:
  pool    KD training mix: 3,000 WikiText-103 train chunks (<= 256 tokens) + 3,000 Alpaca
          examples (rows 0..9,999) in Qwen's chat template
  select  the set the KD weight is chosen on: 64 WikiText-103 validation chunks + 64 Alpaca
          examples (rows 40,000+), never the H5 prompts
Neither may contain the 16 H5 textcheck prompts or base Qwen's greedy continuations of them:
any sample sharing an 8-token window with an H5 prompt's text or its continuation (template
tokens excluded, review E5-18), or containing either as a string, is dropped; the result is
asserted, and so is that >= 90% of each requested half survives.

  python -I code/e5/generic_text.py --out runs/generic.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kl_check as KC  # noqa: E402
import train as TR  # noqa: E402

NGRAM = 8


def h5_content(tok) -> tuple[list[list[int]], list[str]]:
    """The H5 prompts' own text tokens and base Qwen's continuation tokens, WITHOUT the chat
    template (review E5-18: template-only 8-grams would match every chat sample)."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(TR.MODEL, dtype=torch.bfloat16).to("cuda").eval()
    seqs, texts = [], []
    with torch.no_grad():
        for k, t in KC.PROMPTS:
            ids = KC.encode(tok, k, t)
            g = m.generate(torch.tensor([ids], device="cuda"), max_new_tokens=KC.N_NEW,
                           do_sample=False)[0].tolist()
            cont = g[len(ids):]
            seqs += [tok(t, add_special_tokens=False).input_ids, cont]
            texts += [t, tok.decode(cont, skip_special_tokens=True).strip()]
    del m
    torch.cuda.empty_cache()
    return seqs, [x for x in texts if len(x) >= 12]


def grams(ids: list[int]) -> set[tuple]:
    return {tuple(ids[i:i + NGRAM]) for i in range(len(ids) - NGRAM + 1)}


def wiki_chunks(split: str, tok, n: int, rng) -> list[list[int]]:
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    paras = [x["text"] for x in ds if len(x["text"]) > 400 and not x["text"].startswith(" =")]
    rng.shuffle(paras)
    return [tok(p).input_ids[:256] for p in paras[:n * 2]]


def alpaca(rows: range, tok, n: int, rng) -> list[list[int]]:
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    idx = [i for i in rows if i < len(ds)]
    rng.shuffle(idx)
    out = []
    for i in idx[:n * 2]:
        x = ds[i]
        user = x["instruction"] + (("\n\n" + x["input"]) if x["input"] else "")
        ids = tok.apply_chat_template([{"role": "user", "content": user},
                                       {"role": "assistant", "content": x["output"]}],
                                      return_tensors="pt", enable_thinking=False)["input_ids"]
        ids = ids[0].tolist()
        out.append(ids[:384])
    return out


def clean(samples, banned_grams, banned_texts, tok, n) -> tuple[list[list[int]], int]:
    keep, dropped = [], 0
    for s in samples:
        txt = tok.decode(s)
        if grams(s) & banned_grams or any(b in txt for b in banned_texts):
            dropped += 1
            continue
        keep.append(s)
        if len(keep) == n:
            break
    return keep, dropped


def main() -> None:
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TR.MODEL)
    rng = random.Random("e5-generic")
    h5, texts = h5_content(tok)
    banned = set().union(*(grams(s) for s in h5))
    sets, stats = {}, {}
    for name, raw, chat, n in (("pool", wiki_chunks("train", tok, 3000, rng),
                                alpaca(range(0, 10000), tok, 3000, rng), 3000),
                               ("select", wiki_chunks("validation", tok, 64, rng),
                                alpaca(range(40000, 60000), tok, 64, rng), 64)):
        r, d1 = clean(raw, banned, texts, tok, n)
        c, d2 = clean(chat, banned, texts, tok, n)
        sets[name] = r + c
        stats[name] = {"raw": len(r), "chat": len(c), "dropped_for_h5_overlap": d1 + d2,
                       "tokens": sum(len(s) for s in r + c)}
        # the filter must not silently empty either half (review E5-18)
        assert len(r) >= 0.9 * n and len(c) >= 0.9 * n, (name, len(r), len(c), n)
    pool_grams = set().union(*(grams(s) for s in sets["pool"]))
    sel_keys = {tuple(s) for s in sets["select"]}
    assert not any(tuple(s) in sel_keys for s in sets["pool"]), "pool and select overlap"
    for s in h5:  # the review's condition: H5 prompt text and continuations are not KD data
        assert not (grams(s) & pool_grams), "H5 text in the KD pool"
        assert not (grams(s) & set().union(*(grams(x) for x in sets["select"]))), "H5 in select"
    torch.save({"pool": sets["pool"], "select": sets["select"], "stats": stats,
                "h5_ngram": NGRAM}, a.out)
    print(stats)


if __name__ == "__main__":
    main()
