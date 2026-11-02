"""CPU check (review suggestion after the KD crash): with readout injection, P and LoRA gradients
must be identical with and without gradient checkpointing, for the training step's pattern of
two parts with different readouts (task batch, then a generic KD batch), each with its own
backward. Also shows that the old pattern (one backward after swapping the readout) differs or
fails. Tiny random Qwen3.5 (plumbing_test.tiny_model), not Qwen's weights.

  vendor/QwenPU/.venv/bin/python -I code/e5/ckpt_grad_test.py --json results/e5/ckpt_grad_test.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import inject as I  # noqa: E402
import plumbing_test as PT  # noqa: E402


def setup(seed: int, ckpt: bool):
    model = PT.tiny_model(seed)
    lora = I.add_lora(model, 4, 8)
    torch.manual_seed(seed + 1)
    for l in lora:
        torch.nn.init.normal_(l.b, std=0.02)  # non-zero B so LoRA A gets gradients too
    proj = I.ReadoutProjection(I.K, 64, 32, [0, 2])
    torch.manual_seed(seed + 2)
    for m in proj.w_out.values():
        torch.nn.init.normal_(m.weight, std=0.02)
    inj = I.attach(model, proj)
    I.freeze_base(model)
    model.train()
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, inj, I.trainable(model, proj)


def grads(seed: int, ckpt: bool, per_part: bool, same_shape: bool = False) -> list[torch.Tensor] | str:
    model, inj, params = setup(seed, ckpt)
    g = torch.Generator().manual_seed(seed + 3)
    s2 = (2, 12) if same_shape else (3, 9)
    ids1, ids2 = torch.randint(0, 500, (2, 12), generator=g), torch.randint(0, 500, s2, generator=g)
    r1, r2 = torch.randn(2, 12, I.K, generator=g), torch.randn(*s2, I.K, generator=g)
    try:
        inj.readout = r1
        l1 = model(input_ids=ids1).logits.float().pow(2).mean()
        if per_part:
            l1.backward()
        inj.readout = r2
        l2 = model(input_ids=ids2).logits.float().pow(2).mean()
        if per_part:
            l2.backward()
        else:
            (l1 + l2).backward()
    except RuntimeError as e:
        return f"RuntimeError: {str(e)[:120]}"
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ref = grads(a.seed, False, True)
    new = grads(a.seed, True, True)
    old = grads(a.seed, True, False)
    ref_s, old_s = grads(a.seed, False, True, True), grads(a.seed, True, False, True)
    rec = {"seed": a.seed, "n_params": len(ref),
           "per_part_ckpt_equals_no_ckpt": all(torch.allclose(x, y, rtol=1e-5, atol=1e-7)
                                                for x, y in zip(ref, new)),
           "max_abs_diff": max(float((x - y).abs().max()) for x, y in zip(ref, new)),
           "old_single_backward_with_ckpt": old if isinstance(old, str) else (
               "same" if all(torch.allclose(x, y, rtol=1e-5, atol=1e-7) for x, y in zip(ref, old))
               else "different gradients"),
           "old_single_backward_same_shapes": "same" if all(
               torch.allclose(x, y, rtol=1e-5, atol=1e-7) for x, y in zip(ref_s, old_s))
           else "different gradients (silent)"}
    print(json.dumps(rec, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1))
    assert rec["per_part_ckpt_equals_no_ckpt"]


if __name__ == "__main__":
    main()
