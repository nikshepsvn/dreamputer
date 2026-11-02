"""CPU plumbing test for E5's injection path on a TINY RANDOM Qwen3.5 (not Qwen's weights).

This checks the machinery only; it says nothing about whether real Qwen can use a readout.
  1. zero-initialised P and LoRA: logits identical to the base model, for any readout;
  2. after training, readout zeroed and LoRA off: identical to base (P(0) = 0 exactly);
  3. only P and the LoRA factors receive gradients; base weights unchanged after training;
  4. a toy task (target = argmax of the Q part of the focus state's readout) under the four
     injected conditions none / correct / wrong / shuffled;
  5. the text-fidelity KL function, and trainable-parameter counts for the real 0.8B / 2B
     configs (built on the meta device, no weights downloaded).

  vendor/QwenPU/.venv/bin/python -I code/e5/plumbing_test.py [--json OUT] [--seed N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

sys.path.insert(0, str(Path(__file__).parent))
import inject as I  # noqa: E402

HERE = Path(__file__).parent
VOCAB, N_STATES, MAP_LEN = 512, 8, 24
STATE_TOK0, QUERY, ACT_TOK0 = 100, 200, 300  # token ids for s0..s7, "?", actions 0..3


def tiny_model(seed: int) -> Qwen3_5ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        hidden_size=64, num_hidden_layers=4, intermediate_size=128, vocab_size=VOCAB,
        layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16, tie_word_embeddings=True)
    return Qwen3_5ForCausalLM(cfg).float().eval()


def make_batch(n: int, g: torch.Generator):
    """n toy 'worlds': each has a readout table (S, K); the sequence is MAP_LEN random tokens,
    then a state token, then '?'; the answer is argmax of Q(s, .) = table[s, 0:4]."""
    tables = torch.randn(n, N_STATES, I.K, generator=g)
    s = torch.randint(0, N_STATES, (n,), generator=g)
    ids = torch.randint(0, 100, (n, MAP_LEN + 2), generator=g)
    ids[:, MAP_LEN] = STATE_TOK0 + s
    ids[:, MAP_LEN + 1] = QUERY
    focus = s[:, None].expand(n, MAP_LEN + 2)  # the focus state is fixed within a sequence here
    target = tables[torch.arange(n), s, :4].argmax(-1)
    return ids, tables, focus, target


def readouts(cond: str, tables, focus, g):
    n = tables.shape[0]
    out = []
    for i in range(n):
        other = tables[(i + 1) % n]  # a different world's table
        perm = I.derangement(N_STATES, g)
        r = I.condition_readout(cond, tables[i], focus[i:i + 1], other, perm)
        out.append(r)
    return torch.cat(out)


def logits_for(model, inj, ids, r):
    inj.readout = r
    out = model(input_ids=ids).logits
    inj.readout = None
    return out


def accuracy(model, inj, cond, n, seed) -> float:
    g = torch.Generator().manual_seed(seed)
    ids, tables, focus, target = make_batch(n, g)
    with torch.no_grad():
        lg = logits_for(model, inj, ids, readouts(cond, tables, focus, g))[:, -1, ACT_TOK0:ACT_TOK0 + 4]
    return float((lg.argmax(-1) == target).float().mean())


def count_real(name: str, rank: int, hidden: int, n_inject: int) -> dict:
    cfg = json.loads((HERE / "configs" / f"{name}.json").read_text())["text_config"]
    keep = {k: v for k, v in cfg.items() if k not in ("architectures", "model_type")}
    with torch.device("meta"):
        m = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**keep))
    base = sum(p.numel() for p in m.parameters())
    lora = I.add_lora(m, rank, 2 * rank)
    n_lora = sum(w.a.numel() + w.b.numel() for w in lora)
    d = cfg["hidden_size"]
    n_proj = I.K * hidden + n_inject * hidden * d
    return {"model": name, "base_params": base, "lora_rank": rank, "lora_modules": len(lora),
            "lora_params": n_lora, "proj_hidden": hidden, "inject_layers": n_inject,
            "proj_params": n_proj, "trainable_frac": (n_lora + n_proj) / base}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--json")
    a = ap.parse_args()
    rec: dict = {"seed": a.seed, "note": "tiny random Qwen3.5 (4 layers, d=64): plumbing only"}
    torch.manual_seed(a.seed)
    model = tiny_model(a.seed)
    base = tiny_model(a.seed)  # an untouched copy (same seed -> same weights)
    base_sd = {k: v.clone() for k, v in base.state_dict().items()}
    lora = I.add_lora(model, rank=8, alpha=16)
    proj = I.ReadoutProjection(I.K, 64, hidden=64, layers=[0, 2])
    inj = I.attach(model, proj)
    I.freeze_base(model)

    g = torch.Generator().manual_seed(a.seed + 1)
    ids, tables, focus, _ = make_batch(16, g)
    r = readouts("correct", tables, focus, g)
    with torch.no_grad():
        lb = base(input_ids=ids).logits
        rec["t1_init_identical_to_base"] = bool(torch.equal(lb, logits_for(model, inj, ids, r)))

    params = I.trainable(model, proj)
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    gtr = torch.Generator().manual_seed(a.seed + 2)
    t = time.time()
    losses = []
    for step in range(a.steps):
        ids, tables, focus, target = make_batch(64, gtr)
        lg = logits_for(model, inj, ids, readouts("correct", tables, focus, gtr))
        loss = torch.nn.functional.cross_entropy(lg[:, -1], ACT_TOK0 + target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    rec["train_s"] = round(time.time() - t, 1)
    rec["loss_first_last"] = [round(losses[0], 3), round(sum(losses[-20:]) / 20, 3)]

    named = dict(model.named_parameters())
    # LoRA wrapping renames x.weight -> x.base.weight; map back so every base weight is compared
    unwrapped = {k.replace(".base.", "."): v for k, v in named.items() if not k.endswith((".a", ".b"))}
    rec["t3_base_weights_compared"] = sum(k in unwrapped for k in base_sd)
    rec["t3_base_weights_total"] = len(base_sd)
    rec["t3_base_unchanged"] = all(torch.equal(unwrapped[k], v)
                                   for k, v in base_sd.items() if k in unwrapped)
    rec["t3_trainable_names_are_lora_only"] = all(n.endswith((".a", ".b"))
                                                  for n, p in named.items() if p.requires_grad)

    ids, tables, focus, _ = make_batch(16, g)
    with torch.no_grad():
        I.set_lora(lora, False)
        zero = torch.zeros(*focus.shape, I.K)
        rec["t2_zero_readout_lora_off_identical"] = bool(
            torch.equal(base(input_ids=ids).logits, logits_for(model, inj, ids, zero)))
        I.set_lora(lora, True)
        kl = I.text_kl([base(input_ids=ids).logits], [logits_for(model, inj, ids, zero)])
        rec["t5_kl_base_vs_lora_zero_readout"] = kl[0]

    rec["t4_toy_accuracy"] = {c: accuracy(model, inj, c, 1000, a.seed + 10)
                              for c in ("none", "correct", "wrong", "shuffled")}
    rec["t4_chance"] = 0.25
    rec["param_counts"] = [count_real(n, 16, 256, 3) for n in ("Qwen3.5-0.8B", "Qwen3.5-2B")]
    print(json.dumps(rec, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
