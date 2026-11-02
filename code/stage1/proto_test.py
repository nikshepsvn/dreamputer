"""Stage-1 CPU prototype on a TINY RANDOM Qwen3.5 (4 layers, d = 64; E5's plumbing model).

Plumbing only. It shows shapes, gating exactness and gradient flow; the toy accuracies say
nothing about real Qwen.

  S. shapes of every tensor on the path, plus trainable-parameter counts on the real 0.8B / 2B
     configs (meta device, no weights);
  E. exactness: (E1) arm X at init, gate forced open, skill loaded == base; (E2) no skill ==
     base for X, X+L and C; (E3) after training, chat prompts with a skill loaded: every prompt
     whose gate stays closed is bitwise base; (E4) the same prompts with the gate forced open,
     and arm C with the skill in context, are NOT base (measured KL);
  G. gradient flow: every trainable group gets a non-zero gradient through the frozen model,
     and no base weight gets one;
  T. a toy addressed-and-constrained lookup: the question names a state that is NOT the
     agent's current one, plus a forbidden action given in text; the answer is
     argmax_{a != c} Q(asked state, a). E5's current-state readout cannot see the asked state;
     the whole-table channels (X, C, flat injection) can.

  vendor/QwenPU/.venv/bin/python -I code/stage1/proto_test.py [--steps N] [--seed N] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e5"))
import skilltok as ST  # noqa: E402
import inject as I  # noqa: E402  (E5's projection, LoRA, hooks)
from plumbing_test import tiny_model  # noqa: E402  (E5's tiny random Qwen3.5)

W, H = 4, 4
S = W * H * 2                                     # (cell, has-key) rows
FILL, COORD0, KEY0, AT, ASK, NOT, QUERY, ACT0, CHAT0 = 100, 120, 130, 140, 141, 142, 200, 300, 400
D, XLAYERS, LORA_RE = 64, [1, 2, 3], re.compile(r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|"
                                                  r"in_proj_z|out_proj|gate_proj|up_proj|down_proj)$")


# ----------------------------------------------------------------------------- toy data

def coords_grid(n: int) -> torch.Tensor:
    s = torch.arange(S)
    c = torch.stack([s % W, (s // W) % H, s // (W * H)], -1)
    return c[None].expand(n, S, 3).clone()


def task_batch(n: int, g: torch.Generator) -> dict:
    """Asked state j != agent focus f; forbidden action c from text; target argmax_{a!=c} Q(j,a)."""
    table = torch.randn(n, S, ST.K, generator=g)
    j = torch.randint(0, S, (n,), generator=g)
    f = (j + torch.randint(1, S, (n,), generator=g)) % S
    c = torch.randint(0, 4, (n,), generator=g)
    q = table[torch.arange(n), j, :4].clone()
    q[torch.arange(n), c] = -1e9
    ids = torch.cat([torch.randint(0, FILL, (n, 12), generator=g),
                     torch.stack([torch.full_like(f, AT), COORD0 + f % W, COORD0 + (f // W) % H,
                                  KEY0 + f // (W * H), torch.full_like(f, ASK), COORD0 + j % W,
                                  COORD0 + (j // W) % H, KEY0 + j // (W * H),
                                  torch.full_like(f, NOT), ACT0 + c,
                                  torch.full_like(f, QUERY)], 1)], 1)
    return {"ids": ids, "table": table, "coords": coords_grid(n), "mask": torch.ones(n, S, dtype=torch.bool),
            "focus": f, "target": q.argmax(-1)}


def chat_batch(n: int, g: torch.Generator, t: int = 23) -> dict:
    """Unrelated text with a skill loaded: gate label 0, keep the base distribution."""
    return {"ids": torch.randint(CHAT0, 512, (n, t), generator=g),
            "table": torch.randn(n, S, ST.K, generator=g), "coords": coords_grid(n),
            "mask": torch.ones(n, S, dtype=torch.bool)}


def kl(base_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    lp, lq = base_logits.float().log_softmax(-1), new_logits.float().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1).mean()


# ----------------------------------------------------------------------------- arms

def build_x(seed: int, lora: bool, mixer_layers: int = 1):
    torch.manual_seed(seed)
    model = tiny_model(seed)
    for p in model.parameters():
        p.requires_grad = False
    emb = model.get_input_embeddings()
    enc = ST.SkillEncoder(d_s=64, n_layers=mixer_layers, n_heads=4, coord_emb=emb,
                          coord_ids=[COORD0 + i for i in range(ST.MAX_XY)])
    sx = ST.SkillXModel(D, XLAYERS, enc, d_s=64, n_heads=4, head_dim=16)
    st = ST.attach_x(model, sx)
    loras = ST.add_gated_lora(model, st, XLAYERS[0], 4, 8, LORA_RE) if lora else []
    params = list(sx.parameters()) + [p for w in loras for p in (w.a, w.b)]
    return model, sx, st, loras, params


def run_x(model, sx, st, batch, cond: str = "correct", g=None, other=None, gate_mode="learned"):
    st.clear()
    st.gate_mode = gate_mode
    ct = None if cond == "none" else ST.condition_table(cond, batch["table"], batch["coords"],
                                                       batch["mask"], other, g)
    if ct is not None:
        ST.load_skill(st, sx, *ct)
    out = model(input_ids=batch["ids"]).logits
    gate, logit = st.gate, st.gate_logit
    st.clear()
    return out, gate, logit


def build_c(seed: int):
    torch.manual_seed(seed)
    model = tiny_model(seed)
    for p in model.parameters():
        p.requires_grad = False
    emb = model.get_input_embeddings()
    rms = float(emb.weight.pow(2).mean().sqrt())
    enc = ST.SkillEncoder(d_s=64, n_layers=1, n_heads=4, coord_emb=emb,
                          coord_ids=[COORD0 + i for i in range(ST.MAX_XY)])
    ad = ST.SoftTokenAdapter(enc, D, rms)
    return model, ad, list(ad.parameters())


def run_c(model, ad, batch, cond="correct", g=None, other=None):
    ct = None if cond == "none" else ST.condition_table(cond, batch["table"], batch["coords"],
                                                       batch["mask"], other, g)
    soft = None if ct is None else ad(*ct)
    out = model(inputs_embeds=ST.soft_inputs(model, batch["ids"], soft)).logits
    return out if soft is None else out[:, soft.shape[1]:]   # text positions only


def build_flat(seed: int):
    torch.manual_seed(seed)
    model = tiny_model(seed)
    for p in model.parameters():
        p.requires_grad = False
    proj = I.ReadoutProjection(S * ST.K, D, hidden=64, layers=XLAYERS)
    return model, proj, I.attach(model, proj), list(proj.parameters())


def build_ienc(seed: int):
    """ST-1 control: arm X's encoder (mixer included) feeding E5's nudge."""
    torch.manual_seed(seed)
    model = tiny_model(seed)
    for p in model.parameters():
        p.requires_grad = False
    enc = ST.SkillEncoder(d_s=64, n_layers=1, n_heads=4, coord_emb=model.get_input_embeddings(),
                          coord_ids=[COORD0 + i for i in range(ST.MAX_XY)])
    ef = ST.EncodedFlat(enc, S)
    proj = I.ReadoutProjection(S * ST.K, D, hidden=64, layers=XLAYERS)
    inj = I.attach(model, proj)
    inj.encoder = ef
    return model, proj, inj, list(proj.parameters()) + list(ef.parameters())


def build_focus(seed: int):
    """E5's channel as built: the 32-value readout of the agent's current state at every token."""
    torch.manual_seed(seed)
    model = tiny_model(seed)
    for p in model.parameters():
        p.requires_grad = False
    proj = I.ReadoutProjection(ST.K, D, hidden=64, layers=XLAYERS)
    return model, proj, I.attach(model, proj), list(proj.parameters())


def run_inj(model, inj, batch, kind: str, cond="correct", g=None, other=None):
    t = batch["ids"].shape[1]
    ct = None if cond == "none" else ST.condition_table(cond, batch["table"], batch["coords"],
                                                       batch["mask"], other, g)
    if ct is None:
        inj.readout = None
    elif kind == "flat":
        inj.readout = ST.flat_readout(ct[0], ct[2], S, t)
    elif kind == "enc":
        inj.readout = inj.encoder(*ct, t)
    else:  # focus: row of the agent's current state (rows are in state order, coords permute only)
        rows = ct[0][torch.arange(len(batch["focus"])), batch["focus"]]
        inj.readout = rows[:, None].expand(-1, t, -1)
    out = model(input_ids=batch["ids"]).logits
    inj.readout = None
    return out


# ----------------------------------------------------------------------------- checks

def check_shapes(rec: dict, seed: int) -> None:
    model, sx, st, _, _ = build_x(seed, lora=False)
    b = task_batch(2, torch.Generator().manual_seed(seed))
    tok = sx.enc(b["table"], b["coords"], b["mask"])
    with torch.no_grad():
        emb = model.get_input_embeddings()(b["ids"])
        _, att = sx.xattn[str(XLAYERS[0])](emb, tok, b["mask"], return_attn=True)
    mc, ad, _ = build_c(seed)
    soft = ad(b["table"], b["coords"], b["mask"])
    rec["S_shapes"] = {
        "ids": list(b["ids"].shape), "table": list(b["table"].shape), "coords": list(b["coords"].shape),
        "mask": list(b["mask"].shape), "skill_tokens_X": list(tok.shape), "xattn_probs_BHTS": list(att.shape),
        "soft_tokens_C (S + begin/end)": list(soft.shape),
        "inputs_embeds_C": list(ST.soft_inputs(mc, b["ids"], soft).shape),
        "flat_readout_Ifull": list(ST.flat_readout(b["table"], b["mask"], S, b["ids"].shape[1]).shape)}


def check_init_and_none(rec: dict, seed: int) -> None:
    base = tiny_model(seed)
    b = task_batch(8, torch.Generator().manual_seed(seed + 1))
    with torch.no_grad():
        lb = base(input_ids=b["ids"]).logits
        for lora in (False, True):
            model, sx, st, _, _ = build_x(seed, lora)
            sx.eval()
            tag = "XL" if lora else "X"
            rec[f"E1_{tag}_init_open_gate_skill_loaded_eq_base"] = bool(
                torch.equal(lb, run_x(model, sx, st, b, "correct", gate_mode="open")[0]))
            rec[f"E2_{tag}_no_skill_eq_base"] = bool(torch.equal(lb, run_x(model, sx, st, b, "none")[0]))
        mc, ad, _ = build_c(seed)
        rec["E2_C_no_skill_eq_base"] = bool(torch.equal(lb, run_c(mc, ad, b, "none")))


def grad_groups(named: dict) -> dict:
    groups: dict[str, float] = {}
    for n, p in named.items():
        key = re.sub(r"\.(weight|bias)$", "", n)
        key = re.sub(r"\.layers\.\d+\.", ".layers.*.", key)
        g = 0.0 if p.grad is None else float(p.grad.norm())
        groups[key] = max(groups.get(key, 0.0), g)
    return groups


def x_grads(model, sx, st, loras, b) -> dict:
    """One backward of task loss + gate BCE; returns max grad norm per parameter group."""
    for p in list(sx.parameters()) + [q for w in loras for q in (w.a, w.b)]:
        p.grad = None
    out, _, logit = run_x(model, sx, st, b)  # the gate's gradient uses the straight-through path
    loss = F.cross_entropy(out[:, -1], ACT0 + b["target"]) \
        + F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
    loss.backward()
    named = {f"sx.{n}": p for n, p in sx.named_parameters()}
    named.update({f"lora.layers.{i}.{n}": p for i, w in enumerate(loras) for n, p in (("a", w.a), ("b", w.b))})
    return grad_groups(named)


def check_grads(rec: dict, seed: int) -> None:
    """Step 0: by design only tanh(alpha), the gate (BCE) and LoRA B get a gradient (every other
    path is multiplied by tanh(0) = 0 or by B = 0, as in Flamingo). After 5 AdamW steps every
    group must have a non-zero gradient, flowing through the frozen model; no base weight may."""
    b = task_batch(16, torch.Generator().manual_seed(seed + 2))
    model, sx, st, loras, params = build_x(seed, lora=True)
    sx.train()
    g0 = x_grads(model, sx, st, loras, b)
    rec["G_X+L_step0_nonzero_groups"] = sorted(k for k, v in g0.items() if v > 0)
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    for _ in range(5):
        x_grads(model, sx, st, loras, b)
        opt.step()
    g5 = x_grads(model, sx, st, loras, b)
    rec["G_X+L_step5_grad_norm_by_group"] = {k: float(f"{v:.3g}") for k, v in sorted(g5.items())}
    rec["G_X+L_step5_all_groups_nonzero"] = all(v > 0 for v in g5.values())
    rec["G_X+L_base_params_with_grad"] = [n for n, p in model.named_parameters()
                                          if p.grad is not None and not n.endswith((".a", ".b"))]
    rec["G_X_encoder_has_no_qwen_params"] = not any(p is q for p in sx.enc.parameters()
                                                    for q in model.parameters())

    mc, ad, _ = build_c(seed)
    F.cross_entropy(run_c(mc, ad, b)[:, -1], ACT0 + b["target"]).backward()
    gc = grad_groups({f"ad.{n}": p for n, p in ad.named_parameters()})
    rec["G_C_step0_grad_norm_by_group"] = {k: float(f"{v:.3g}") for k, v in sorted(gc.items())}
    rec["G_C_step0_all_groups_nonzero"] = all(v > 0 for v in gc.values())
    rec["G_C_base_params_with_grad"] = [n for n, p in mc.named_parameters() if p.grad is not None]


# ----------------------------------------------------------------------------- toy training

def train_arm(arm: str, seed: int, steps: int) -> dict:
    gtr = torch.Generator().manual_seed(seed + 100)
    base = tiny_model(seed)
    if arm in ("X", "XL", "Xnomix"):
        model, sx, st, loras, params = build_x(seed, lora=arm == "XL",
                                               mixer_layers=0 if arm == "Xnomix" else 1)
        sx.train()
        for w in loras:
            w.train()
    elif arm == "C":
        model, ad, params = build_c(seed)
    else:
        model, proj, inj, params = {"Iflat": build_flat, "Ienc": build_ienc,
                                    "focus": build_focus}[arm](seed)
    kind = {"Iflat": "flat", "Ienc": "enc", "focus": "focus"}.get(arm)
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    t0, losses = time.time(), []
    for step in range(steps):
        tb, cb = task_batch(32, gtr), chat_batch(16, gtr)
        if arm in ("X", "XL", "Xnomix"):
            # gate labels: task tokens 1, chat tokens 0 (read from the base residual, layer 1 input)
            out, _, lg_task = run_x(model, sx, st, tb)
            out_c, _, lg_chat = run_x(model, sx, st, cb)
            loss = F.cross_entropy(out[:, -1], ACT0 + tb["target"])
            with torch.no_grad():
                base_c = base(input_ids=cb["ids"]).logits
            loss = loss + F.binary_cross_entropy_with_logits(lg_task, torch.ones_like(lg_task)) \
                + F.binary_cross_entropy_with_logits(lg_chat, torch.zeros_like(lg_chat)) \
                + kl(base_c, out_c)
        elif arm == "C":
            loss = F.cross_entropy(run_c(model, ad, tb)[:, -1], ACT0 + tb["target"])
            with torch.no_grad():
                base_c = base(input_ids=cb["ids"]).logits
            loss = loss + kl(base_c, run_c(model, ad, cb))
        else:
            loss = F.cross_entropy(run_inj(model, inj, tb, kind)[:, -1], ACT0 + tb["target"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    res = {"train_s": round(time.time() - t0, 1),
           "loss_first_last20": [round(losses[0], 3), round(sum(losses[-20:]) / len(losses[-20:]), 3)]}

    # evaluation on fresh batches
    g = torch.Generator().manual_seed(seed + 999)
    tb = task_batch(1000, g)
    other = tb["table"].roll(1, 0)
    conds = ("none", "null", "correct", "wrong", "shuffled_rows", "scrambled_addr")
    acc = {}
    with torch.no_grad():
        if arm in ("X", "XL", "Xnomix"):
            sx.eval()
            for w in loras:
                w.eval()
            for c in conds:
                out, gate, _ = run_x(model, sx, st, tb, c, torch.Generator().manual_seed(seed + 5), other)
                acc[c] = float((out[:, -1, ACT0:ACT0 + 4].argmax(-1) == tb["target"]).float().mean())
                if c == "correct":
                    res["gate_open_frac_task_query_token"] = float(gate[:, -1].mean())
                    res["gate_open_frac_task_all_tokens"] = float(gate.float().mean())
            res.update(gate_exactness(model, base, sx, st, seed))
            if loras:
                res.update(nan_safety(model, base, sx, st, loras, seed))
        elif arm == "C":
            for c in conds:
                out = run_c(model, ad, tb, c, torch.Generator().manual_seed(seed + 5), other)
                acc[c] = float((out[:, -1, ACT0:ACT0 + 4].argmax(-1) == tb["target"]).float().mean())
            cb = chat_batch(200, torch.Generator().manual_seed(seed + 7))
            lb = base(input_ids=cb["ids"]).logits
            lc = run_c(model, ad, cb)
            res["E4_C_chat_skill_in_context_KL"] = float(kl(lb, lc))
            res["E4_C_chat_bitwise_eq_base_frac"] = float(
                sum(torch.equal(lb[i], lc[i]) for i in range(200)) / 200)
        else:
            for c in conds:
                out = run_inj(model, inj, tb, kind, c, torch.Generator().manual_seed(seed + 5), other)
                acc[c] = float((out[:, -1, ACT0:ACT0 + 4].argmax(-1) == tb["target"]).float().mean())
    res["toy_acc"] = acc
    res["trainable_params"] = sum(p.numel() for p in params)
    return res


def nan_safety(model, base, sx, st, loras, seed: int) -> dict:
    """Poison every injected branch with NaN; a closed gate must still give base exactly,
    because closed branches are skipped or selected away, never multiplied by 0."""
    cb = chat_batch(50, torch.Generator().manual_seed(seed + 8))
    saved = [(w.b.data.clone()) for w in loras] + [x.o.weight.data.clone() for x in sx.xattn.values()]
    for w in loras:
        w.b.data.fill_(float("nan"))
    for x in sx.xattn.values():
        x.o.weight.data.fill_(float("nan"))
    lb = base(input_ids=cb["ids"]).logits
    lx, gate, _ = run_x(model, sx, st, cb)          # learned gate
    lc, _, _ = run_x(model, sx, st, cb, gate_mode="closed")
    closed = ~gate.bool().any(-1)
    for w, v in zip(loras, saved):
        w.b.data.copy_(v)
    for x, v in zip(sx.xattn.values(), saved[len(loras):]):
        x.o.weight.data.copy_(v)
    return {"E5_nan_branches_forced_closed_eq_base": bool(torch.equal(lb, lc)),
            "E5_nan_branches_learned_gate_closed_prompts_eq_base": bool(
                all(torch.equal(lb[i], lx[i]) for i in range(50) if closed[i])),
            "E5_nan_branches_learned_gate_closed_prompts": int(closed.sum())}


def gate_exactness(model, base, sx, st, seed: int) -> dict:
    """E3/E4: 200 chat prompts with a skill loaded."""
    cb = chat_batch(200, torch.Generator().manual_seed(seed + 7))
    lb = base(input_ids=cb["ids"]).logits
    lx, gate, _ = run_x(model, sx, st, cb)
    closed = ~gate.bool().any(-1)
    eq = torch.tensor([torch.equal(lb[i], lx[i]) for i in range(200)])
    lo, _, _ = run_x(model, sx, st, cb, gate_mode="open")
    return {"E3_chat_gate_closed_all_tokens_frac": float(closed.float().mean()),
            "E3_chat_bitwise_eq_base_frac": float(eq.float().mean()),
            "E3_closed_implies_bitwise_eq": bool(eq[closed].all()),
            "E3_chat_gate_open_token_frac": float(gate.float().mean()),
            "E4_chat_forced_open_KL": float(kl(lb, lo)),
            "E4_chat_forced_open_bitwise_eq_frac": float(
                sum(torch.equal(lb[i], lo[i]) for i in range(200)) / 200)}


# ----------------------------------------------------------------------------- real configs

def count_real(name: str) -> dict:
    """Trainable parameters of the proposed real modules (meta device, no weights) and the
    per-token FLOP overhead of arm X relative to the model's forward."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = json.loads((HERE.parent / "e5" / "configs" / f"{name}.json").read_text())["text_config"]
    keep = {k: v for k, v in cfg.items() if k not in ("architectures", "model_type")}
    with torch.device("meta"):
        m = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**keep))
        d, n_base = cfg["hidden_size"], sum(p.numel() for p in m.parameters())
        layers = [6, 12, 18]
        enc = ST.SkillEncoder(d_s=256, n_layers=2, n_heads=4, coord_emb=m.get_input_embeddings(),
                              coord_ids=list(range(ST.MAX_XY)))
        sx = ST.SkillXModel(d, layers, enc, d_s=256, n_heads=8, head_dim=64)
        ad = ST.SoftTokenAdapter(ST.SkillEncoder(d_s=256, n_layers=2, n_heads=4), d, 1.0)
        flat = I.ReadoutProjection(128 * ST.K, d, hidden=256, layers=layers)
    n_enc = sum(p.numel() for n, p in enc.named_parameters() if not n.startswith("coord_emb"))
    n_x = sum(p.numel() for n, p in sx.named_parameters() if not n.startswith("enc.coord_emb"))
    s_rows = 128
    xattn_flops_tok = len(layers) * 2 * (d * 512 + 512 * d + 2 * s_rows * 512)  # q, o, QK^T and AV
    return {"model": name, "base_params": n_base, "inject_layers_X": layers,
            "encoder_params": n_enc, "armX_params_total (enc+xattn+gate)": n_x,
            "armC_params_total": sum(p.numel() for p in ad.parameters()),
            "Iflat_params (E5 projection on 128x32 table)": sum(p.numel() for p in flat.parameters()),
            "armX_fwd_flops_per_text_token": xattn_flops_tok,
            "armX_fwd_flops_overhead_vs_2N": round(xattn_flops_tok / (2 * n_base), 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--json")
    ap.add_argument("--arms", default="X,Xnomix,XL,C,Iflat,Ienc,focus")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rec: dict = {"seed": a.seed, "steps": a.steps, "torch": torch.__version__,
                 "note": "tiny random Qwen3.5 (4 layers, d=64): plumbing only, not evidence about Qwen"}
    check_shapes(rec, a.seed)
    check_init_and_none(rec, a.seed)
    check_grads(rec, a.seed)
    rec["T_toy"] = {arm: train_arm(arm, a.seed, a.steps) for arm in a.arms.split(",")}
    rec["T_chance"] = "0.25 for a uniform pick over 4 moves; 1/3 if the model only avoids the forbidden move"
    rec["param_counts"] = [count_real(n) for n in ("Qwen3.5-0.8B", "Qwen3.5-2B")]
    print(json.dumps(rec, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
