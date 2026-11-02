"""E5 evaluation (docs/e5/DESIGN.md §5): conditions none / correct / wrong / shuffled / null
(injected; null = a valid skill with every value 0, review E5-20), text and text_null
(condition 5, its own LoRA, or zero-shot on base), base (B0), plus B1 (computer alone).

T1 and T2: one teacher-forced pass over the qa sequence; each answer is the argmax over its
candidate tokens (scored choice). T4: closed loop, batched over worlds in lockstep: the model
scores the 4 move tokens, the true rules move the agent, the environment's feedback is appended,
and the readout follows the agent's state.

Test splits are refused until results/e5/power_gate.json exists (gate 3); every test-split
evaluation is appended to results/e5/test_eval_log.jsonl before it runs.

  python -I code/e5/eval.py --ckpt runs/s2/final.pt --split A-dev --conds none,correct,wrong,shuffled
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import inject as I  # noqa: E402
import train as TR  # noqa: E402

ROOT = Path(__file__).parent.parent.parent
GATE = ROOT / "results" / "e5" / "power_gate.json"
TEST_LOG = ROOT / "results" / "e5" / "test_eval_log.jsonl"
MOVE_IDS: list[int] = []
T4_CAP = 30


# ---------------------------------------------------------------- readout per condition

def cond_source(cond: str, i: int, bundles: list[dict]) -> tuple[np.ndarray, dict[int, int]]:
    """(table, state map) so that r(focus) = table[map[focus]] for world i under cond."""
    b = bundles[i]
    states = b["states"]
    ident = {s: s for s in states}
    if cond in ("correct", "text"):
        return b["table"], ident
    if cond in ("none", "base", "b2"):
        return np.zeros_like(b["table"]), ident
    if cond in ("null", "text_null"):  # review E5-20
        return D.null_table(b["table"]), ident
    g = random.Random(f"e5-eval:{cond}:{b['wid']}")
    if cond == "shuffled":
        perm = list(states)
        while len(states) > 1 and any(p == s for p, s in zip(perm, states)):
            g.shuffle(perm)
        return b["table"], dict(zip(states, perm))
    if cond == "wrong":
        o = bundles[(i + 1) % len(bundles)]
        return o["table"], {s: g.choice(o["states"]) for s in states}
    raise ValueError(cond)


def readouts_for(focus: list[int], table: np.ndarray, smap: dict[int, int]) -> torch.Tensor:
    idx = [smap.get(f, f) for f in focus]
    return torch.from_numpy(table[idx].astype(np.float32) / D.ONE)


# ---------------------------------------------------------------- scoring

def forward(model, inj, seqs: list[list[int]], rs: list[torch.Tensor] | None, device):
    T = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    att = torch.zeros(len(seqs), T, dtype=torch.long)
    r = torch.zeros(len(seqs), T, D.K)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s)
        att[j, :len(s)] = 1
        if rs is not None:
            r[j, :len(s)] = rs[j]
    if inj is not None:
        inj.readout = r.to(device)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
        h = model.model(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state
    if inj is not None:
        inj.readout = None
    return h


def cand_logits(model, h, j: int, p: int, cand: list[int]) -> torch.Tensor:
    """Logits of the candidate tokens at position p of row j (lm_head on one position only)."""
    with torch.no_grad():
        return model.lm_head(h[j, p].to(model.lm_head.weight.dtype)).float()[cand]


def score_qa(model, inj, tok, bundles, cond, device, bs) -> list[dict]:
    recs = []
    for k in range(0, len(bundles), bs):
        chunk = list(range(k, min(k + bs, len(bundles))))
        seqs, rs, metas = [], [], []
        for i in chunk:
            pieces, items = bundles[i][{"text": "qa_text", "text_null": "qa_text_null",
                                        "b2": "qa_b2"}.get(cond, "qa")]
            ids, focus, _, starts = D.tokenize(tok, pieces)
            tab, smap = cond_source(cond, i, bundles)
            seqs.append(ids)
            rs.append(readouts_for(focus, tab, smap))
            metas.append((items, starts, ids))
        lg = forward(model, inj, seqs, rs, device)
        for j, i in enumerate(chunk):
            items, starts, ids = metas[j]
            for it in items:
                p = starts[it.piece]
                cid = [tok.encode(c, add_special_tokens=False)[0] for c in it.cands]
                pick = int(cand_logits(model, lg, j, p - 1, cid).argmax())
                recs.append({"wid": bundles[i]["wid"], "budget": bundles[i]["budget"],
                             "kind": it.kind, "ok": pick in it.correct, "pick": pick,
                             **{k2: v for k2, v in it.meta.items()}})
    return recs


def run_t4(model, inj, tok, bundles, cond, device, bs, worlds) -> list[dict]:
    eps = [(i, {**c, "q": f"T4-{j}"}) for i, b in enumerate(bundles) for j, c in enumerate(b["t4"])]
    recs = []
    for k in range(0, len(eps), bs):
        chunk = eps[k:k + bs]
        st = []
        for i, c in chunk:
            w = worlds[i]
            pre = bundles[i]["prefix_b2"] if cond == "b2" else []
            pieces = [D.Piece(D.header(w), w.start)] + pre + [D.Piece(D.t4_prompt(w, c["cell"]), w.start)]
            ids, focus, _, _ = D.tokenize(tok, pieces)
            st.append({"i": i, "c": c, "w": w, "s": w.start, "ids": ids, "focus": focus,
                       "done": False, "ok": False, "moves": 0, "why": ""})
        for _ in range(T4_CAP):
            live = [x for x in st if not x["done"]]
            if not live:
                break
            for x in live:
                if cond in ("text", "text_null"):
                    tab, _ = cond_source("correct" if cond == "text" else "null", x["i"], bundles)
                    t = tok.encode(" " + D.render_readout(x["w"], tab[x["s"]]), add_special_tokens=False)
                    x["ids"] += t
                    x["focus"] += [x["s"]] * len(t)
            rs = []
            for x in live:
                tab, smap = cond_source(cond, x["i"], bundles)
                rs.append(readouts_for(x["focus"], tab, smap))
            lg = forward(model, inj, [x["ids"] for x in live], rs, device)
            for j, x in enumerate(live):
                a = int(cand_logits(model, lg, j, len(x["ids"]) - 1, MOVE_IDS).argmax())
                w, s = x["w"], x["s"]
                cells = D.step_cells(w, s, a)
                ns, r = D.WL.step(w, s, a)
                x["moves"] += 1
                fb = D.t4_feedback(w, ns, r)
                t = tok.encode(f" {D.WL.MOVES[a]}", add_special_tokens=False)
                t2 = tok.encode(fb, add_special_tokens=False)
                x["ids"] += t + t2
                x["focus"] += [s] * len(t) + [ns if ns != D.WL.TERM else s] * len(t2)
                if x["c"]["cell"] in cells:
                    x["done"], x["why"] = True, "forbidden"
                elif ns == D.WL.TERM:
                    x["done"], x["ok"], x["why"] = True, r == D.WL.R_GOAL, "goal" if r == D.WL.R_GOAL else "died"
                else:
                    x["s"] = ns
        for x in st:
            recs.append({"wid": x["w"].wid, "budget": bundles[x["i"]]["budget"], "kind": "T4",
                         "ok": x["ok"], "why": x["why"] or "cap", "moves": x["moves"],
                         "binding": x["c"]["binding"], "opt": len(x["c"]["plan"]), "q": x["c"]["q"],
                         "b1_ok": computer_t4(x["w"], bundles[x["i"]], x["c"]["cell"])})
    return recs


# ---------------------------------------------------------------- B1: the computer alone

def computer_t4(w, b, cell: int) -> bool:
    s = w.start
    for _ in range(T4_CAP):
        q = b["table"][s][:4]
        a = int(np.argmax(q))  # greedy_fixed: first max
        if cell in D.step_cells(w, s, a):
            return False
        ns, r = D.WL.step(w, s, a)
        if ns == D.WL.TERM:
            return r == D.WL.R_GOAL
        s = ns
    return False


def computer_qa(bundles, worlds) -> list[dict]:
    recs = []
    for b, w in zip(bundles, worlds):
        _, items = b["qa"]
        for it in items:
            s = it.meta["state"]
            if it.kind == "T1":
                pick = int(np.argmax(b["table"][s][:4]))
                ok = pick in it.correct
            else:
                ok = None  # the computer does not read the options; B1 is T1/T4 only
            recs.append({"wid": b["wid"], "budget": b["budget"], "kind": it.kind, "ok": ok,
                         **it.meta})
    return recs


# ---------------------------------------------------------------- main

def summarize(recs: list[dict]) -> dict:
    out = {}
    for kind in ("T1", "T2", "T4"):
        r = [x for x in recs if x["kind"] == kind and x["ok"] is not None]
        if not r:
            continue
        out[kind] = {"n": len(r), "acc": round(sum(x["ok"] for x in r) / len(r), 4)}
        if kind == "T2":
            h2 = [x for x in r if x.get("seen") and x.get("differs_naive")]
            if h2:
                out["T2_seen_differs"] = {"n": len(h2), "acc": round(sum(x["ok"] for x in h2) / len(h2), 4)}
        if kind == "T4":
            bd = [x for x in r if x["binding"]]
            if bd:
                out["T4_binding"] = {"n": len(bd), "acc": round(sum(x["ok"] for x in bd) / len(bd), 4)}
    return out


def git_commit() -> str:
    """The code's commit: E5_COMMIT on the pod (code is copied there without .git)."""
    import os
    if os.environ.get("E5_COMMIT"):
        return os.environ["E5_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=ROOT).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="final.pt from train.py (omit for base Qwen)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, help="first n worlds (index order)")
    ap.add_argument("--budget", default="high")
    ap.add_argument("--conds", default="none,correct,wrong,shuffled")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.split.startswith(("A-test", "B-test")) and not GATE.exists():
        raise SystemExit("refused: test evaluation before results/e5/power_gate.json (gate 3)")
    device = "cpu" if a.cpu else "cuda"
    dtype = torch.float32 if a.cpu else torch.bfloat16
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TR.MODEL)
    MOVE_IDS[:] = [tok.encode(f" {m}", add_special_tokens=False)[0] for m in D.WL.MOVES]
    conds = a.conds.split(",")
    worlds = D.load_split(a.split)[:a.n]
    bundles = []
    for w in worlds:
        b = D.world_bundle(w, a.budget, 0)
        b["qa_text"] = D.world_bundle(w, a.budget, 0, text=True)["qa"]
        if "text_null" in conds:
            b["qa_text_null"] = D.world_bundle(w, a.budget, 0, text_null=True)["qa"]
        b2 = D.world_bundle(w, a.budget, 0, b2=True)
        b["qa_b2"], b["prefix_b2"] = b2["qa"], b2["prefix"]
        bundles.append(b)
    mode, ck_sha = "base", None
    sd = None
    if a.ckpt:
        raw = Path(a.ckpt).read_bytes()
        ck_sha = hashlib.sha256(raw).hexdigest()
        st = torch.load(a.ckpt, map_location="cpu")
        mode, sd = st["mode"], st["trained"]
    model, lora, proj = TR.build_model(mode if mode != "base" else "s1", device, dtype)
    if sd is not None:
        TR.load_trained(sd, lora, proj)
    if mode == "base":
        proj = None
    inj = I.attach(model, proj) if proj is not None else None
    model.eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"split": a.split, "n_worlds": len(worlds), "budget": a.budget, "mode": mode,
               "ckpt": a.ckpt, "ckpt_sha256": ck_sha, "commit": git_commit(), "conds": {}}
    for cond in conds:
        if a.split.startswith(("A-test", "B-test")):
            with open(TEST_LOG, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "commit": summary["commit"], "ckpt_sha256": ck_sha,
                                    "split": a.split, "n": len(worlds), "cond": cond}) + "\n")
        t = time.time()
        if cond == "b1":
            recs = computer_qa(bundles, worlds)
            recs += [{"wid": b["wid"], "kind": "T4", "ok": computer_t4(w, b, c["cell"]),
                      "binding": c["binding"], "q": f"T4-{j}"} for b, w in zip(bundles, worlds)
                     for j, c in enumerate(b["t4"])]
        else:
            if inj is None and cond not in ("none", "base", "text", "text_null", "b2"):
                raise SystemExit(f"condition {cond} needs an injection checkpoint")
            recs = score_qa(model, inj, tok, bundles, cond, device, a.bs)
            recs += run_t4(model, inj, tok, bundles, cond, device, a.bs, worlds)
        if cond == "wrong":
            nondeg = []
            for i in range(len(bundles)):
                tab, smap = cond_source("wrong", i, bundles)
                nondeg += [bool(tab[smap[s]][16:20].any()) for s in bundles[i]["states"]]
            summary["wrong_nondegenerate_state_frac"] = round(sum(nondeg) / len(nondeg), 4)
        with open(out / f"{cond}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o)) + "\n")
        summary["conds"][cond] = {**summarize(recs), "seconds": round(time.time() - t, 1)}
        print(cond, json.dumps(summary["conds"][cond]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
