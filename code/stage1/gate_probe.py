"""Diagnostic for the toy gate: can ANY probe on the tiny model's layer-1 input separate task
tokens from chat tokens? The gate in proto_test.py is a linear probe there; if a linear probe
can't separate them even when fitted alone, the toy gate's failure is a capacity property of
the d = 64 random model, not of the gate's training. Also fits a 1-hidden-layer MLP probe.

  vendor/QwenPU/.venv/bin/python -I code/stage1/gate_probe.py --json results/stage1/gate_probe_seed0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e5"))
import skilltok as ST  # noqa: E402
from plumbing_test import tiny_model  # noqa: E402
from proto_test import XLAYERS, chat_batch, task_batch  # noqa: E402


def layer_inputs(model, ids: torch.Tensor, layer: int) -> torch.Tensor:
    got = {}

    def hook(module, args, kwargs):
        got["h"] = (kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]).detach()
    h = model.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(input_ids=ids)
    h.remove()
    return got["h"]


def fit(probe: nn.Module, x, y, steps: int = 3000) -> None:
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(probe(x).squeeze(-1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()


def evaluate(probe, xt, xc) -> dict:
    with torch.no_grad():
        pt, pc = probe(xt).squeeze(-1) > 0, probe(xc).squeeze(-1) > 0
    return {"task_token_open": float(pt.float().mean()), "chat_token_open": float(pc.float().mean()),
            "chat_prompt_fully_closed": float((~pc.any(-1)).float().mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()
    model = tiny_model(a.seed)
    g = torch.Generator().manual_seed(a.seed + 1)
    tr_t, tr_c = task_batch(512, g)["ids"], chat_batch(512, g)["ids"]
    te_t, te_c = task_batch(200, g)["ids"], chat_batch(200, g)["ids"]
    L = XLAYERS[0]
    ht, hc = layer_inputs(model, tr_t, L), layer_inputs(model, tr_c, L)
    x = torch.cat([ht.reshape(-1, ht.shape[-1]), hc.reshape(-1, hc.shape[-1])])
    y = torch.cat([torch.ones(ht.shape[0] * ht.shape[1]), torch.zeros(hc.shape[0] * hc.shape[1])])
    d = x.shape[-1]
    rec = {"seed": a.seed, "layer": L, "d": d, "note": "tiny random Qwen3.5; diagnostic only"}
    torch.manual_seed(a.seed)
    probes = {"linear (as the gate)": nn.Sequential(ST.RMSNorm(d), nn.Linear(d, 1)),
              "mlp_256": nn.Sequential(ST.RMSNorm(d), nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 1))}
    xt, xc = layer_inputs(model, te_t, L), layer_inputs(model, te_c, L)
    for name, p in probes.items():
        fit(p, x, y)
        rec[name] = {"train": evaluate(p, ht, hc), "test": evaluate(p, xt, xc)}
    print(json.dumps(rec, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
