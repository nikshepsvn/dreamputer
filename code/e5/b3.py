"""B3 (docs/e5/DESIGN.md §5, H3): a readout-only MLP, no language model.

T2: score each of the 4 options from (readout at s, move one-hot, option features: dx, dy of
the option's end cell relative to s, stay / die / goal / key flags); softmax over the options.
T1: predict the move from the readout alone. Trained on A-train (both budgets), evaluated on
the same items eval.py scores (same seeds, so the same questions). Map-free by design: B3 sees
exactly what the readout holds plus the question's own geometry.

  python3 -I code/e5/b3.py --split A-dev --out results/e5/b3_A-dev.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402



def opt_feats(w, s: int, text: str) -> list[float]:
    pos = s % w.ns
    x, y = pos % w.w, pos // w.w
    m = re.search(r"\((\d+),(\d+)\)", text)
    dx = (int(m.group(1)) - x) / 4 if m else 0.0
    dy = (int(m.group(2)) - y) / 4 if m else 0.0
    return [dx, dy, float("stay" in text), float("die" in text), float("goal" in text),
            float("key" in text)]


def t2_examples(bundle, w):
    pieces, items = bundle["qa"]
    out = []
    for it in items:
        if it.kind != "T2":
            continue
        q = pieces[it.piece - 2].text  # question piece (then " A:", then the answer)
        opts = re.findall(r"[A-D]\) (.*?)(?= [A-D]\) |$)", q)
        s, a = it.meta["state"], it.meta["action"]
        r = bundle["table"][s].astype(np.float32) / D.ONE
        f = np.array([np.concatenate([r, np.eye(4)[a], opt_feats(w, s, o)]) for o in opts],
                     dtype=np.float32)
        out.append((f, it.correct[0], it.meta))
    return out


def t1_examples(bundle):
    _, items = bundle["qa"]
    return [(bundle["table"][it.meta["state"]].astype(np.float32) / D.ONE, it.correct, it.meta)
            for it in items if it.kind == "T1"]


def collect(split: str, n: int | None, budgets):
    t2, t1 = [], []
    for w in D.load_split(split)[:n]:
        for b in budgets:
            bd = D.world_bundle(w, b, 0)
            t2 += [(*e, w.wid) for e in t2_examples(bd, w)]
            t1 += [(*e, w.wid) for e in t1_examples(bd)]
    return t2, t1


def train_t2(ex, lr=1e-3, epochs=20, seed=0):
    torch.manual_seed(seed)
    dim = ex[0][0].shape[1]
    net = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                        nn.Linear(128, 1))
    X = torch.tensor(np.stack([e[0] for e in ex]))
    Y = torch.tensor([e[1] for e in ex])
    opt = torch.optim.AdamW(net.parameters(), lr)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]
            loss = nn.functional.cross_entropy(net(X[j]).squeeze(-1), Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def train_t1(ex, lr=1e-3, epochs=20, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(D.K, 128), nn.SiLU(), nn.Linear(128, 4))
    X = torch.tensor(np.stack([e[0] for e in ex]))
    Y = torch.tensor([e[1][0] for e in ex])
    opt = torch.optim.AdamW(net.parameters(), lr)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]
            loss = nn.functional.cross_entropy(net(X[j]), Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


LRS = (3e-4, 1e-3, 3e-3)


def acc2(net, ex) -> float:
    with torch.no_grad():
        return sum(int(net(torch.tensor(f)).squeeze(-1).argmax()) == y for f, y, _, _ in ex) / len(ex)


def acc1(net, ex) -> float:
    with torch.no_grad():
        return sum(int(net(torch.tensor(r)).argmax()) in ys for r, ys, _, _ in ex) / len(ex)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int)
    ap.add_argument("--train-n", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split.startswith(("A-test", "B-test")):  # same gate and log as eval.py
        import eval as EV
        if not EV.GATE.exists():
            raise SystemExit("refused: test evaluation before results/e5/power_gate.json (gate 3)")
        with open(EV.TEST_LOG, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "commit": EV.git_commit(), "ckpt_sha256": None, "model": "b3",
                                "split": a.split, "n": a.n, "cond": "b3"}) + "\n")
    t = time.time()
    tr2, tr1 = collect("A-train", a.train_n, ("high", "low"))
    # lr search, as for the language models: 3 learning rates, chosen on A-dev (high budget)
    dv2, dv1 = collect("A-dev", None, ("high",))
    sweep = {}
    for lr in LRS:
        n2, n1 = train_t2(tr2, lr), train_t1(tr1, lr)
        sweep[lr] = (acc2(n2, dv2), acc1(n1, dv1), n2, n1)
    lr2 = max(LRS, key=lambda lr: (sweep[lr][0], -lr))
    lr1 = max(LRS, key=lambda lr: (sweep[lr][1], -lr))
    net2, net1 = sweep[lr2][2], sweep[lr1][3]
    ev2, ev1 = collect(a.split, a.n, ("high",))
    recs = []
    with torch.no_grad():
        for f, y, meta, wid in ev2:
            pick = int(net2(torch.tensor(f)).squeeze(-1).argmax())
            recs.append({"wid": wid, "kind": "T2", "ok": pick == y, **meta})
        for r, ys, meta, wid in ev1:
            pick = int(net1(torch.tensor(r)).argmax())
            recs.append({"wid": wid, "kind": "T1", "ok": pick in ys, **meta})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o)) + "\n")
    summ = {}
    for k in ("T1", "T2"):
        r = [x for x in recs if x["kind"] == k]
        summ[k] = {"n": len(r), "acc": round(sum(x["ok"] for x in r) / len(r), 4)}
    h2 = [x for x in recs if x["kind"] == "T2" and x.get("seen") and x.get("differs_naive")]
    if h2:
        summ["T2_seen_differs"] = {"n": len(h2), "acc": round(sum(x["ok"] for x in h2) / len(h2), 4)}
    summ["lr_search"] = {"grid": list(LRS), "chosen_t2": lr2, "chosen_t1": lr1,
                         "dev_acc_t2": {str(k): round(v[0], 4) for k, v in sweep.items()},
                         "dev_acc_t1": {str(k): round(v[1], 4) for k, v in sweep.items()}}
    summ.update({"split": a.split, "train_items": [len(tr2), len(tr1)], "seconds": round(time.time() - t, 1),
                 "argv": sys.argv})
    out.write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
