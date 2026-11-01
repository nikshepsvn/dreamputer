"""E5 training (docs/e5/DESIGN.md §3). One run = one stage:

  s1    readout projection P only, Qwen frozen
  s2    P + LoRA (r16, a32, all 150 linear maps), 20% of sequences get r = 0 (readout dropout)
  text  condition 5: LoRA only, the same 32 values rendered as text in the prompt, no injection

Loss: next-token cross-entropy on answer tokens only. Batches are length-bucketed, not packed
(packing would leak DeltaNet state across sequences). Checkpoints hold only trained params.

  python -I code/e5/train.py --mode s2 --train A-train --out runs/s2 [--timing 100]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import inject as I  # noqa: E402

MODEL = "Qwen/Qwen3.5-0.8B"
INJECT_LAYERS = [0, 8, 16]
MAXS = 2 * 10 * 10


# ---------------------------------------------------------------- dataset

def build_examples(split: str, tok, variant: str, limit: int | None, budgets=("high", "low")):
    """Sequences (qa + T4) for every (world, budget). tables[i] is (MAXS, K) int16 Q12.
    variant: inj (readout injected), text (condition 5), b2 (practice log in the prompt)."""
    worlds = D.load_split(split)[:limit]
    exs, tables, metas = [], [], []
    text = variant == "text"
    for w in worlds:
        for b in budgets:
            bd = D.world_bundle(w, b, 0, text=text, b2=variant == "b2")
            wb = len(tables)
            tab = np.zeros((MAXS, D.K), dtype=np.int16)
            tab[:len(bd["table"])] = bd["table"]
            tables.append(tab)
            metas.append({"wid": w.wid, "budget": b, "route_ok": bd["route_ok"]})
            tt = bd["table"] if text else None
            pieces, _ = bd["qa"]
            seqs = [pieces] + [D.t4_sequence(w, c, tt, bd["prefix"]) for c in bd["t4"]]
            for p in seqs:
                ids, focus, ans, _ = D.tokenize(tok, p)
                exs.append((np.array(ids, np.int32), np.array(focus, np.int16),
                            np.array(ans, np.bool_), wb))
    return exs, np.stack(tables), metas


def cached_examples(split: str, tok, variant: str, limit: int | None):
    """build_examples, cached under runs/cache (keyed by split, variant, limit, data.py's hash)."""
    import hashlib
    import pickle
    tag = Path(D.__file__).read_bytes() + f"{split}:{variant}:{limit}".encode()
    key = hashlib.sha256(tag).hexdigest()[:16]
    p = Path("runs/cache") / f"{split}_{variant}_{limit}_{key}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    res = build_examples(split, tok, variant, limit)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(res))
    return res


def batches(exs, tokens_per_batch: int, rng: random.Random, shuffle=True):
    order = sorted(range(len(exs)), key=lambda i: len(exs[i][0]))
    groups, cur, cur_max = [], [], 0
    for i in order:
        n = len(exs[i][0])
        if cur and max(cur_max, n) * (len(cur) + 1) > tokens_per_batch:
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    return groups


def collate(exs, idx, tables_t: torch.Tensor, device, drop: float, rng: random.Random):
    T = max(len(exs[i][0]) for i in idx)
    B = len(idx)
    ids = torch.zeros(B, T, dtype=torch.long)
    att = torch.zeros(B, T, dtype=torch.long)
    lab = torch.full((B, T), -100, dtype=torch.long)
    r = torch.zeros(B, T, D.K)
    for j, i in enumerate(idx):
        x, f, a, wb = exs[i]
        n = len(x)
        ids[j, :n] = torch.from_numpy(x.astype(np.int64))
        att[j, :n] = 1
        y = torch.from_numpy(x.astype(np.int64))
        lab[j, :n] = torch.where(torch.from_numpy(a), y, torch.tensor(-100))
        if rng.random() >= drop:
            r[j, :n] = tables_t[wb][torch.from_numpy(f.astype(np.int64))].float() / D.ONE
    return ids.to(device), att.to(device), lab.to(device), r.to(device)


# ---------------------------------------------------------------- model

def kernel_guard() -> list[str]:
    """Collect HF's 'falling back to its reference PyTorch implementation' warnings."""
    seen: list[str] = []

    class H(logging.Handler):
        def emit(self, rec):
            if "falling back" in rec.getMessage():
                seen.append(rec.getMessage())

    logging.getLogger("transformers").addHandler(H())
    return seen


def build_model(mode: str, device, dtype, rank=16, alpha=32):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device)
    lora = I.add_lora(model, rank, alpha) if mode in ("s2", "text", "b2") else []
    for l in lora:
        l.a.data = l.a.data.float().to(device)
        l.b.data = l.b.data.float().to(device)
    I.freeze_base(model)
    proj = None
    if mode in ("s1", "s2"):
        d = model.config.hidden_size
        proj = I.ReadoutProjection(D.K, d, 256, INJECT_LAYERS).to(device)
    return model, lora, proj


def answer_loss(model, ids, att, lab) -> torch.Tensor:
    """CE on answer tokens only; lm_head runs only where a label exists (vocab ~248k, so full
    logits for a 16k-token batch would need ~16 GB)."""
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    y = lab[:, 1:]
    sel = y != -100
    logits = model.lm_head(h[:, :-1][sel])
    return nn.functional.cross_entropy(logits.float(), y[sel])


def trained_state(lora, proj) -> dict:
    sd = {}
    for i, l in enumerate(lora):
        sd[f"lora.{i}.a"], sd[f"lora.{i}.b"] = l.a.detach().cpu(), l.b.detach().cpu()
    if proj is not None:
        sd.update({f"proj.{k}": v.detach().cpu() for k, v in proj.state_dict().items()})
    return sd


def load_trained(sd: dict, lora, proj) -> None:
    for i, l in enumerate(lora):
        l.a.data.copy_(sd[f"lora.{i}.a"])
        l.b.data.copy_(sd[f"lora.{i}.b"])
    if proj is not None:
        proj.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("proj.")})


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("s1", "s2", "text", "b2"), required=True)
    ap.add_argument("--train", default="A-train")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-proj", type=float, default=1e-3)
    ap.add_argument("--tokens-per-batch", type=int, default=16384)
    ap.add_argument("--drop", type=float, default=None, help="readout dropout (s2 default 0.2)")
    ap.add_argument("--timing", type=int, help="stop after N steps; report throughput")
    ap.add_argument("--max-hours", type=float, default=3.5, help="checkpoint and stop (job < 4 GPU-h)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-fallback", action="store_true",
                    help="allow HF's slow torch DeltaNet path (CPU smoke tests only)")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if "test" in a.train:
        raise SystemExit("refused: never train on a test split")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = "cpu" if a.cpu else "cuda"
    dtype = torch.float32 if a.cpu else torch.bfloat16
    drop = a.drop if a.drop is not None else (0.2 if a.mode == "s2" else 0.0)
    fallbacks = kernel_guard()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    t0 = time.time()
    variant = a.mode if a.mode in ("text", "b2") else "inj"
    exs, tables, metas = cached_examples(a.train, tok, variant, a.limit)
    tables_t = torch.from_numpy(tables)
    n_tok = sum(len(e[0]) for e in exs)
    n_ans = int(sum(e[2].sum() for e in exs))
    print(f"data: {len(exs)} sequences, {n_tok} tokens, {n_ans} answer tokens, "
          f"{time.time() - t0:.0f}s", flush=True)

    model, lora, proj = build_model(a.mode, device, dtype)
    if not a.cpu:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    inj = I.attach(model, proj) if proj is not None else None
    groups = []
    for ep in range(math.ceil(a.epochs)):
        g = batches(exs, a.tokens_per_batch, rng)
        groups += g if ep + 1 <= a.epochs else g[:int(len(g) * (a.epochs - ep))]
    total = len(groups) if not a.timing else min(a.timing, len(groups))
    params = [{"params": [p for l in lora for p in (l.a, l.b)], "lr": a.lr_lora}]
    if proj is not None:
        params.append({"params": list(proj.parameters()), "lr": a.lr_proj})
    params = [p for p in params if p["params"]]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    base_lrs = [p["lr"] for p in opt.param_groups]
    start = 0
    ck = out / "ckpt.pt"
    if a.resume and ck.exists():
        st = torch.load(ck, map_location="cpu")
        load_trained(st["trained"], lora, proj)
        opt.load_state_dict(st["opt"])
        start, rng = st["step"], random.Random(st["rng"])
        print(f"resumed at step {start}", flush=True)
    model.train()
    log = open(out / "log.jsonl", "a")
    t_start, tok_seen = time.time(), 0
    step = start
    for step in range(start, total):
        frac = step / max(total, 1)
        for pg, lr0 in zip(opt.param_groups, base_lrs):
            warm = min(1.0, (step + 1) / 50)
            pg["lr"] = lr0 * warm * 0.5 * (1 + math.cos(math.pi * frac))
        ids, att, lab, r = collate(exs, groups[step], tables_t, device, drop, rng)
        if inj is not None:
            inj.readout = r
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=not a.cpu):
            loss = answer_loss(model, ids, att, lab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
        opt.step()
        if not a.allow_fallback and fallbacks:
            raise SystemExit("kernel fallback: " + " | ".join(fallbacks))
        tok_seen += int(att.sum())
        if step % 20 == 0 or step == total - 1:
            el = time.time() - t_start
            rec = {"step": step, "of": total, "loss": round(loss.item(), 4),
                   "tok_s": round(tok_seen / el, 1), "elapsed_s": round(el, 1),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if not a.cpu else 0}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if (time.time() - t_start) / 3600 > a.max_hours:
            torch.save({"trained": trained_state(lora, proj), "opt": opt.state_dict(),
                        "step": step + 1, "rng": rng.random()}, ck)
            print("time limit: checkpointed; rerun with --resume", flush=True)
            return
    el = time.time() - t_start
    summary = {"mode": a.mode, "train": a.train, "limit": a.limit, "sequences": len(exs),
               "tokens_per_epoch": n_tok, "answer_tokens_per_epoch": n_ans, "steps": total,
               "steps_run": total - start, "tokens_run": tok_seen, "seconds": round(el, 1),
               "tok_s": round(tok_seen / el, 1), "kernel_fallbacks": fallbacks,
               "lr_lora": a.lr_lora, "lr_proj": a.lr_proj, "drop": drop, "seed": a.seed,
               "epochs": a.epochs, "tokens_per_batch": a.tokens_per_batch,
               "projected_full_run_h": round(sum(len(exs[i][0]) for g in groups for i in g)
                                             / max(tok_seen / el, 1e-9) / 3600, 3),
               "argv": sys.argv}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    if not a.timing:
        torch.save({"trained": trained_state(lora, proj), "mode": a.mode,
                    "inject_layers": INJECT_LAYERS}, out / "final.pt")


if __name__ == "__main__":
    main()
