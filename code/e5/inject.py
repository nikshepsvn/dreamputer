"""E5 model side: inject the computer's K-dim skill readout into a Qwen3.5 text model.

The only trained parameters are
  * the readout projection P: K -> h -> d (two bias-free linear maps with a SiLU between them; one
    output map per injection layer, zero-initialised), and
  * optional LoRA adapters on Qwen's linear maps (B zero-initialised).
Both are bias-free / zero-initialised so that at initialisation, and whenever the readout is all
zero with LoRA switched off, the model is exactly base Qwen.

Injection: at each chosen decoder layer l, hidden[t] += P_l(r[t]) for every token t, where r[t]
is the readout the computer holds when token t is processed (one vector per token, from the tap
in tap_check.py; zero where no skill is loaded). Nothing here ever turns the readout into text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import nn

K = 32
Q12 = 4096.0
LORA_TARGETS = re.compile(r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|"
                          r"gate_proj|up_proj|down_proj)$")


def decode_readout(words: list[int]) -> torch.Tensor:
    """The fixed (untrained) decode of a readout block: w2..w33 as Q12 -> float."""
    return torch.tensor(words[2:2 + K], dtype=torch.float32) / Q12


class ReadoutProjection(nn.Module):
    """P_l(r) = W_out[l] silu(W_in r): bias-free, so P(0) = 0 exactly."""

    def __init__(self, k: int, d: int, hidden: int, layers: list[int]) -> None:
        super().__init__()
        self.layers = list(layers)
        self.w_in = nn.Linear(k, hidden, bias=False)
        self.w_out = nn.ModuleDict({str(l): nn.Linear(hidden, d, bias=False) for l in layers})
        for m in self.w_out.values():
            nn.init.zeros_(m.weight)

    def forward(self, r: torch.Tensor, layer: int) -> torch.Tensor:
        return self.w_out[str(layer)](nn.functional.silu(self.w_in(r)))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank**0.5)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + (x @ self.a.t().to(x.dtype)) @ self.b.t().to(x.dtype) * self.scale


def add_lora(model: nn.Module, rank: int, alpha: float,
             target: re.Pattern = LORA_TARGETS) -> list[LoRALinear]:
    """Wrap every matching nn.Linear in place; returns the wrappers."""
    wrapped = []
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and target.search(f"{name}.{cname}"):
                lora = LoRALinear(child, rank, alpha)
                setattr(mod, cname, lora)
                wrapped.append(lora)
    return wrapped


def set_lora(wrapped: list[LoRALinear], on: bool) -> None:
    for w in wrapped:
        w.enabled = on


@dataclass
class Injector:
    """Holds the per-token readout for the next forward pass and the hooks that add it."""
    proj: ReadoutProjection
    readout: torch.Tensor | None = None  # (B, T, K)
    handles: list = field(default_factory=list)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def attach(model: nn.Module, proj: ReadoutProjection) -> Injector:
    """Forward pre-hooks on the chosen decoder layers: hidden += P_l(readout)."""
    inj = Injector(proj)
    layers = model.model.layers

    def make_hook(l: int) -> Callable:
        def hook(module, args, kwargs):
            if inj.readout is None:
                return None
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            r = inj.readout[:, -hs.shape[1]:].to(hs.device)  # decoding: only the new tokens
            add = proj(r.to(proj.w_in.weight.dtype), l).to(hs.dtype)
            if "hidden_states" in kwargs:
                kwargs["hidden_states"] = hs + add
                return args, kwargs
            return (hs + add, *args[1:]), kwargs
        return hook

    for l in proj.layers:
        inj.handles.append(layers[l].register_forward_pre_hook(make_hook(l), with_kwargs=True))
    return inj


def freeze_base(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = name.endswith((".a", ".b"))  # LoRA factors only


def trainable(model: nn.Module, proj: ReadoutProjection) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad] + list(proj.parameters())


@torch.no_grad()
def text_kl(base_logits: list[torch.Tensor], new_logits: list[torch.Tensor]) -> list[float]:
    """Mean per-position KL(base || new) over the vocabulary, as QwenPU's rv/textcheck.py."""
    out = []
    for p, q in zip(base_logits, new_logits):
        lp, lq = torch.log_softmax(p.float(), -1), torch.log_softmax(q.float(), -1)
        out.append(float((lp.exp() * (lp - lq)).sum(-1).mean()))
    return out


# --- the five test conditions: what readout each token gets ----------------------------------

def condition_readout(cond: str, table: torch.Tensor, focus: torch.Tensor,
                      other_table: torch.Tensor | None = None,
                      perm: torch.Tensor | None = None) -> torch.Tensor | None:
    """table: (S, K) the world's readout per state; focus: (B, T) focus state per token.
    none -> zeros; correct -> table[focus]; wrong -> other world's table[focus];
    shuffled -> table[perm[focus]] (right values, wrong states); text -> None (the readout is
    rendered as text in the prompt instead, and the injection is off)."""
    if cond == "none":
        return torch.zeros(*focus.shape, table.shape[1])
    if cond == "correct":
        return table[focus]
    if cond == "wrong":
        assert other_table is not None
        return other_table[focus]
    if cond == "shuffled":
        assert perm is not None
        return table[perm[focus]]
    if cond == "text":
        return None
    raise ValueError(cond)


def derangement(n: int, g: torch.Generator) -> torch.Tensor:
    """A random permutation with no fixed point (for the shuffled control)."""
    while True:
        p = torch.randperm(n, generator=g)
        if n < 2 or bool((p != torch.arange(n)).all()):
            return p
