"""Stage 1: queryable skill tokens for a Qwen3.5 text model (docs/stage1/DESIGN.md).

E5 adds P(r_t) to the residual at fixed layers, where r_t is the 32-value readout of the agent's
*current* state. Here the whole learned table becomes a set of addressable skill tokens, and Qwen
reads them by attention, the way a LLaVA/Flamingo-style VLM reads image patches.

  table (B, S, 32)  one row per (cell, has-key) state, exactly E5's verified readout() per state
  coords (B, S, 3)  x, y, key of each row
  mask (B, S)       which rows exist (reachable states; padding is False)

Two placements, sharing one encoder:
  * arm X, gated cross-attention side input (primary). At chosen layers,
        h_t <- h_t + m_t * tanh(alpha_l) * XAttn_l(norm(h_t), skill tokens)
    m_t is a per-token relevance gate read from the residual *before* the first injection layer,
    so it is a function of base Qwen alone. Closed gate (or no skill) -> the layer is skipped, so
    a prompt whose gate stays closed on every token is bit-identical to base Qwen.
  * arm C, soft tokens in context (LLaVA-faithful). Skill tokens are projected to Qwen's embedding
    width and placed in the input sequence. Exact only when no skill is loaded.

The equal-information injection control (E5's channel given the whole table) is E5's own
ReadoutProjection applied to the flattened table at every token; see `flat_readout`.
Built on Divyansh Agrawal's QwenPU/Qwenputer (MIT); the tiny test model is random, not Qwen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import nn

K = 32
MAX_XY = 16  # grids are at most 8x8 today; headroom for larger worlds


# ----------------------------------------------------------------------------- encoder

class SkillEncoder(nn.Module):
    """Rows of the skill table -> skill tokens (B, S, d_s).

    value path: MLP on the 32 Q12-decoded values.
    address path: learned x / y / key embeddings, plus (optionally) a learned map of Qwen's own
    frozen embeddings of the coordinate tokens, so a text address "(3,2)" and a skill row (3,2)
    start out in a shared code ("grounded" addresses).
    mixer: a small Transformer over the rows. It never sees the prompt, so it cannot solve a
    text constraint on its own; any composition with the prompt has to happen inside Qwen.
    """

    def __init__(self, d_s: int = 256, n_layers: int = 2, n_heads: int = 4,
                 coord_emb: nn.Embedding | None = None, coord_ids: list[int] | None = None) -> None:
        super().__init__()
        self.value = nn.Sequential(nn.Linear(K, d_s), nn.SiLU(), nn.Linear(d_s, d_s))
        self.ex, self.ey = nn.Embedding(MAX_XY, d_s), nn.Embedding(MAX_XY, d_s)
        self.ekey = nn.Embedding(2, d_s)
        # Qwen's input embedding, used frozen. Kept in a tuple so it is NOT registered as a
        # submodule: its weight must never reach this module's parameters() or optimizer.
        self._coord_emb = (coord_emb,) if coord_emb is not None else ()
        self.register_buffer("coord_ids", torch.tensor(coord_ids or [], dtype=torch.long),
                             persistent=False)
        if coord_emb is not None:
            self.ground = nn.Linear(2 * coord_emb.embedding_dim, d_s, bias=False)
        self.mixer = None  # n_layers = 0: rows are encoded independently (the ST-1 ablation)
        if n_layers > 0:
            layer = nn.TransformerEncoderLayer(d_s, n_heads, 4 * d_s, dropout=0.0, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.mixer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_s)

    def address(self, coords: torch.Tensor) -> torch.Tensor:
        x, y, key = coords.unbind(-1)
        a = self.ex(x) + self.ey(y) + self.ekey(key)
        if self._coord_emb:
            emb = self._coord_emb[0]
            with torch.no_grad():
                g = torch.cat([emb(self.coord_ids[x]), emb(self.coord_ids[y])], -1)
            a = a + self.ground(g.to(a.dtype))
        return a

    def forward(self, table: torch.Tensor, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.value(table) + self.address(coords)
        if self.mixer is not None:
            z = self.mixer(z, src_key_padding_mask=~mask)
        return self.out_norm(z) * mask[..., None]


# ----------------------------------------------------------------------------- arm X

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


class SkillXAttn(nn.Module):
    """One gated cross-attention block: text queries, skill-token keys/values.
    tanh(alpha) starts at exactly 0 (alpha = 0), as in Flamingo, so the block is a no-op at init
    while alpha still receives a gradient."""

    def __init__(self, d: int, d_s: int, n_heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        self.h, self.hd = n_heads, head_dim
        self.norm = RMSNorm(d)
        self.q = nn.Linear(d, n_heads * head_dim, bias=False)
        self.kv = nn.Linear(d_s, 2 * n_heads * head_dim, bias=False)
        self.o = nn.Linear(n_heads * head_dim, d, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor, tok: torch.Tensor, mask: torch.Tensor,
                return_attn: bool = False):
        b, t, _ = h.shape
        q = self.q(self.norm(h)).view(b, t, self.h, self.hd).transpose(1, 2)
        k, v = self.kv(tok.to(h.dtype)).view(b, -1, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / self.hd**0.5            # (B, H, T, S)
        att = att.masked_fill(~mask[:, None, None, :], float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(b, t, self.h * self.hd)
        out = torch.tanh(self.alpha).to(h.dtype) * self.o(y)
        return (out, att) if return_attn else out


class RelevanceGate(nn.Module):
    """m_t = 1[f(norm(h_t)) > 0], f a small MLP (d -> hidden -> 1); hidden = 0 gives a linear
    probe. Straight-through in training, hard at eval. The CPU prototype found a linear probe
    too weak on the tiny model (results/stage1/gate_probe_seed0.json), hence the MLP default.
    The output bias starts POSITIVE (gate open). A closed gate at init together with
    tanh(alpha) = 0 is a dead start: d/d(alpha) carries a factor m = 0 and d/dm carries a factor
    tanh(alpha) = 0, so nothing trains (also found in the prototype). Exactness at init comes
    from alpha = 0."""

    def __init__(self, d: int, hidden: int = 256, bias0: float = 2.0) -> None:
        super().__init__()
        self.norm = RMSNorm(d)
        self.mlp = (nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, 1))
                    if hidden > 0 else nn.Sequential(nn.Linear(d, 1)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, bias0)

    def logit(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(h.float())).squeeze(-1)        # (B, T)


@dataclass
class SkillState:
    """What the hooks need for the next forward pass."""
    tokens: torch.Tensor | None = None     # (B, S, d_s)
    mask: torch.Tensor | None = None       # (B, S)
    gate_mode: str = "learned"             # learned | open | closed
    straight_through: bool = True          # training: hard forward, soft gradient
    gate_logit: torch.Tensor | None = None  # (B, T), filled by the first hook
    gate: torch.Tensor | None = None       # (B, T) in {0,1} at eval
    n_applied: int = 0                     # how many layer additions actually ran
    handles: list = field(default_factory=list)

    def clear(self) -> None:
        self.tokens = self.mask = self.gate_logit = self.gate = None
        self.n_applied = 0


class SkillXModel(nn.Module):
    """All trainable parts of arm X: encoder, one SkillXAttn per layer, the gate."""

    def __init__(self, d: int, layers: list[int], enc: SkillEncoder, d_s: int = 256,
                 n_heads: int = 8, head_dim: int = 64, gate_hidden: int = 256) -> None:
        super().__init__()
        self.layers = sorted(layers)
        self.enc = enc
        self.xattn = nn.ModuleDict({str(l): SkillXAttn(d, d_s, n_heads, head_dim) for l in self.layers})
        self.gate = RelevanceGate(d, gate_hidden)


def _gate_values(st: SkillState, logit: torch.Tensor, training: bool) -> torch.Tensor:
    if st.gate_mode == "open":
        return torch.ones_like(logit)
    if st.gate_mode == "closed":
        return torch.zeros_like(logit)
    hard = (logit > 0).to(logit.dtype)
    if not training:
        return hard
    soft = torch.sigmoid(logit)
    return hard + soft - soft.detach() if st.straight_through else soft


def attach_x(model: nn.Module, sx: SkillXModel) -> SkillState:
    """Pre-hooks on the chosen decoder layers. The first one also computes the gate from its
    incoming residual, before anything is added, so the gate is a function of base Qwen only."""
    st = SkillState()
    blocks = model.model.layers
    first = sx.layers[0]

    def make_hook(l: int) -> Callable:
        def hook(module, args, kwargs):
            if st.tokens is None:                                   # no skill loaded
                return None
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            if l == first:
                st.gate_logit = sx.gate.logit(hs)
                st.gate = _gate_values(st, st.gate_logit, sx.training)
            m = st.gate[:, -hs.shape[1]:]
            if not sx.training and not bool((m > 0).any()):         # gate closed everywhere
                return None
            add = sx.xattn[str(l)](hs, st.tokens, st.mask)
            if sx.training:                                         # straight-through product
                new = hs + m[..., None].to(hs.dtype) * add
            else:                                                   # select: closed tokens stay bitwise
                new = torch.where(m[..., None] > 0, hs + add, hs)
            st.n_applied += 1
            if "hidden_states" in kwargs:
                kwargs["hidden_states"] = new
                return args, kwargs
            return (new, *args[1:]), kwargs
        return hook

    for l in sx.layers:
        st.handles.append(blocks[l].register_forward_pre_hook(make_hook(l), with_kwargs=True))
    return st


def load_skill(st: SkillState, sx: SkillXModel, table, coords, mask) -> None:
    st.tokens, st.mask = sx.enc(table, coords, mask), mask


# ----------------------------------------------------------------------------- arm C

class SoftTokenAdapter(nn.Module):
    """Arm C: skill tokens -> Qwen embedding width, rescaled to the embedding norm, placed in
    context in front of the text. A learned 'begin skill' and 'end skill' token bracket them."""

    def __init__(self, enc: SkillEncoder, d: int, emb_rms: float) -> None:
        super().__init__()
        self.enc = enc
        self.proj = nn.Sequential(nn.Linear(enc.out_norm.normalized_shape[0], d), nn.SiLU(),
                                  nn.Linear(d, d))
        self.bos_eos = nn.Parameter(torch.randn(2, d) * emb_rms)
        self.scale = emb_rms

    def forward(self, table, coords, mask) -> torch.Tensor:
        z = self.proj(self.enc(table, coords, mask))
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6) * self.scale
        b = z.shape[0]
        return torch.cat([self.bos_eos[:1].expand(b, 1, -1), z, self.bos_eos[1:].expand(b, 1, -1)], 1)


def soft_inputs(model: nn.Module, ids: torch.Tensor, soft: torch.Tensor | None) -> torch.Tensor:
    """inputs_embeds = [skill tokens ; text]. With no skill this is exactly embed(ids)."""
    e = model.get_input_embeddings()(ids)
    return e if soft is None else torch.cat([soft.to(e.dtype), e], 1)


# ----------------------------------------------------------------------------- controls

def flat_readout(table: torch.Tensor, mask: torch.Tensor, s_max: int, t: int) -> torch.Tensor:
    """Equal-information injection control: the whole table, zero-padded to s_max rows and
    flattened, broadcast to every token (B, T, s_max*K) for E5's ReadoutProjection."""
    b, s, k = table.shape
    flat = torch.zeros(b, s_max, k, dtype=table.dtype)
    flat[:, :s] = table * mask[..., None]
    return flat.reshape(b, 1, s_max * k).expand(b, t, s_max * k)


class EncodedFlat(nn.Module):
    """I-enc: the ST-1 control. The SAME encoder as arm X (mixer included) feeds E5's nudge:
    each encoded row -> 32 dims, rows zero-padded to s_max and flattened, then E5's
    ReadoutProjection adds it at every token. The only difference from X is nudge vs query."""

    def __init__(self, enc: SkillEncoder, s_max: int) -> None:
        super().__init__()
        self.enc, self.s_max = enc, s_max
        self.down = nn.Linear(enc.out_norm.normalized_shape[0], K, bias=False)

    def forward(self, table, coords, mask, t: int) -> torch.Tensor:
        z = self.down(self.enc(table, coords, mask)) * mask[..., None]
        b, s, k = z.shape
        flat = torch.zeros(b, self.s_max, k, dtype=z.dtype)
        flat = torch.cat([z, flat[:, s:]], 1) if s < self.s_max else z
        return flat.reshape(b, 1, self.s_max * k).expand(b, t, self.s_max * k)


def condition_table(cond: str, table: torch.Tensor, coords: torch.Tensor, mask: torch.Tensor,
                    other: torch.Tensor | None = None, g: torch.Generator | None = None):
    """The stage-1 conditions as (table, coords, mask), or None for 'none' (no skill loaded).
      null             a header-valid table whose 32 values are all 0 except the present flag
                       (v28 = 1.0): the reference for frozen arms, whose 'none' is base Qwen
      correct          this world's table
      wrong            another world's table at this world's addresses (header check bypassed)
      shuffled_rows    right values, wrong addresses: the rows permuted among existing states
      scrambled_addr   right values and rows, but the address code permuted (same effect,
                       different path: tests that the model uses the address, not row order)
    """
    if cond == "none":
        return None
    if cond == "null":
        z = torch.zeros_like(table)
        z[..., 28] = 1.0
        return z, coords, mask
    if cond == "correct":
        return table, coords, mask
    if cond == "wrong":
        assert other is not None
        return other, coords, mask
    if cond in ("shuffled_rows", "scrambled_addr"):
        t2, c2 = table.clone(), coords.clone()
        for i in range(table.shape[0]):
            idx = mask[i].nonzero().squeeze(-1)
            p = idx[derangement(len(idx), g)]
            if cond == "shuffled_rows":
                t2[i, idx] = table[i, p]
            else:
                c2[i, idx] = coords[i, p]
        return t2, c2, mask
    raise ValueError(cond)


def derangement(n: int, g: torch.Generator | None) -> torch.Tensor:
    while True:
        p = torch.randperm(n, generator=g)
        if n < 2 or bool((p != torch.arange(n)).all()):
            return p


# ----------------------------------------------------------------------------- arm X+L

class GatedLoRALinear(nn.Module):
    """LoRA whose update is multiplied by the same per-token gate m_t (variant X+L). Wrapped only
    in layers at or after the first injection layer, so the gate is known before it runs and a
    closed gate leaves the layer bit-identical to base."""

    def __init__(self, base: nn.Linear, st: SkillState, rank: int, alpha: float) -> None:
        super().__init__()
        self.base, self.st = base, st
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank**0.5)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        st = self.st
        if st.tokens is None or st.gate is None:
            return y
        m = st.gate[:, -x.shape[1]:][..., None].to(y.dtype)
        if not self.training and not bool((m > 0).any()):
            return y                                # closed everywhere: branch skipped
        delta = ((x @ self.a.t().to(x.dtype)) @ self.b.t().to(x.dtype)) * self.scale
        if self.training:
            return y + m * delta                    # straight-through needs the product
        # eval: select, never add 0 * delta, so closed tokens are base even if delta is inf/NaN
        return torch.where(m > 0, y + delta, y)


def add_gated_lora(model: nn.Module, st: SkillState, from_layer: int, rank: int, alpha: float,
                   target) -> list[GatedLoRALinear]:
    out = []
    for li, block in enumerate(model.model.layers):
        if li < from_layer:
            continue
        for name, mod in list(block.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and target.search(f"{name}.{cname}"):
                    w = GatedLoRALinear(child, st, rank, alpha)
                    setattr(mod, cname, w)
                    out.append(w)
    return out
