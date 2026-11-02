"""Freeze E5's world splits (docs/e5/DESIGN.md §4, §6.1). Deterministic; run once, commit the output.

The generator is E3's `worlds.py` (owned by @dp-e3-worlds), pinned byte-for-byte in
code/e5/pinned/e3_worlds.py (from branch worktree-dp-e3-worlds @ 05c8857;
GEN_VERSION e3-worlds-v1). This script refuses to run if that file's sha256 changes.

Splits (fold A holds out teleport; fold B holds out ice):
  A-train 6,000  A-dev 200   mechanics drawn from {ice, oneway, lava, keydoor}
  A-test-world 1,000         same mechanics, unseen layouts
  A-test-mech 1,000          teleport + 0-2 of the others (every 5th world teleport only)
  B-train 6,000  B-dev 200   mechanics drawn from {oneway, teleport, lava, keydoor}
  B-test-mech 1,000          ice + 0-2 of the others (every 5th world ice only)
Test splits hold the MAXIMUM n the power gate may ask for. Evaluation uses them in index order
(first 300 by default), so no test world is ever created after a model exists.

Leakage asserts: every world's layout hash under all 8 grid symmetries (one-way arrows rotated,
teleporter labels canonicalised) is unique across every E5 split and every E3 split (test, dev,
testb, train: every split in its SPLITS); held-out mechanic absent from its fold's train/dev (checked on the cells, not the labels).

  python3 -I code/e5/make_splits.py --out results/e5/splits
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
PINNED = HERE / "pinned" / "e3_worlds.py"
PINNED_SHA = "297a12b93c1be636f857d199c69fcdd09226861685a8f59a9c67fbd8b4e7313f"


def load_generator():
    data = PINNED.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != PINNED_SHA:
        raise SystemExit(f"pinned E3 generator changed: {got}")
    spec = importlib.util.spec_from_file_location("e3_worlds", PINNED)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e3_worlds"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def sym_hash(G, w) -> str:
    """Min over the 8 dihedral transforms of sha256(W, H, start, cells), with one-way arrows
    turned with the grid and teleporter pair labels renumbered by first appearance."""
    W, H = w.w, w.h
    best = None
    for rot in range(4):
        for flip in (False, True):
            def tf(x, y, W=W, H=H, rot=rot, flip=flip):
                if flip:
                    x = W - 1 - x
                for _ in range(rot):  # 90 degrees clockwise: (x, y) -> (H-1-y, x); W, H swap
                    x, y, W, H = H - 1 - y, x, H, W
                return x, y, W, H

            def tdir(a, rot=rot, flip=flip):  # 0 up 1 right 2 down 3 left
                if flip and a in (1, 3):
                    a = 4 - a
                return (a + rot) % 4

            _, _, W2, H2 = tf(0, 0)
            cells = [0] * (W2 * H2)
            for y in range(H):
                for x in range(W):
                    c = w.cells[y * W + x]
                    if G.ONEWAY0 <= c < G.TELE0:
                        c = G.ONEWAY0 + tdir(c - G.ONEWAY0)
                    x2, y2, _, _ = tf(x, y)
                    cells[y2 * W2 + x2] = c
            relabel, nxt = {}, G.TELE0
            for i, c in enumerate(cells):
                if c >= G.TELE0:
                    if c not in relabel:
                        relabel[c], nxt = nxt, nxt + 1
                    cells[i] = relabel[c]
            sx, sy, _, _ = tf(w.start % W, w.start // W)
            h = hashlib.sha256(bytes([W2, H2, sy * W2 + sx]) + bytes(cells)).hexdigest()
            best = h if best is None or h < best else best
    return best


def mech_list(split: str, i: int, pool: list[str], held: str | None) -> list[str]:
    rng = random.Random(f"e5:{split}:{i}")
    if held is None:
        return sorted(rng.sample(pool, rng.choice((1, 2, 2, 3))))
    if i % 5 == 0:
        return [held]
    return sorted([held] + rng.sample(pool, rng.choice((1, 1, 2))))


SPLITS = [  # name, id base, n, pool of other mechanics, held-out mechanic in the split (or None)
    ("A-train", 100_000, 6000, ["ice", "oneway", "lava", "keydoor"], None),
    ("A-dev", 110_000, 200, ["ice", "oneway", "lava", "keydoor"], None),
    ("A-test-world", 120_000, 1000, ["ice", "oneway", "lava", "keydoor"], None),
    ("A-test-mech", 130_000, 1000, ["ice", "oneway", "lava", "keydoor"], "teleport"),
    ("B-train", 200_000, 6000, ["oneway", "teleport", "lava", "keydoor"], None),
    ("B-dev", 210_000, 200, ["oneway", "teleport", "lava", "keydoor"], None),
    ("B-test-mech", 230_000, 1000, ["oneway", "teleport", "lava", "keydoor"], "ice"),
]
HELD = {"A": ("teleport", "TELE"), "B": ("ice", "ICE")}


def has_mech_cells(G, w, mech: str) -> bool:
    if mech == "teleport":
        return any(c >= G.TELE0 for c in w.cells)
    if mech == "ice":
        return any(c == G.ICE for c in w.cells)
    raise ValueError(mech)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e5/splits")
    a = ap.parse_args()
    G = load_generator()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}  # symmetry hash -> owner
    e3_n = 0
    e3_splits = list(G.SPLITS)  # every E3 split, regenerated from the pinned file
    for name in e3_splits:
        for w in G.make_split(name):
            seen[sym_hash(G, w)] = f"E3-{name}:{w.wid}"
            e3_n += 1
    manifest = {"generator": {"file": str(PINNED.relative_to(HERE.parent.parent)),
                              "sha256": PINNED_SHA, "gen_version": G.GEN_VERSION,
                              "source": "worktree-dp-e3-worlds @ 05c8857"},
                "e3_worlds_checked": e3_n, "e3_splits_checked": e3_splits, "symmetries": 8, "splits": {}}
    for name, base, n, pool, held in SPLITS:
        fold = name[0]
        rows, skipped = [], []
        i = 0
        while len(rows) < n:
            seed = f"e5-{name}-{i}"
            mechs = mech_list(name, i, pool, held)
            try:
                w = G.generate(seed, base + i, mechs)
            except RuntimeError:
                skipped.append(i)
                i += 1
                continue
            h = sym_hash(G, w)
            if h in seen:
                skipped.append(i)  # a duplicate layout (any symmetry) is dropped, never shared
                i += 1
                continue
            hm = HELD[fold][0]
            if name.endswith(("train", "dev")):
                assert not has_mech_cells(G, w, hm), (name, w.wid)
            if held:
                assert has_mech_cells(G, w, held), (name, w.wid)
            seen[h] = f"{name}:{w.wid}"
            w.split = name
            d = G.random_glyphs(w, seed).to_json()
            d.update(seed=seed, glyph_seed=f"{G.GEN_VERSION}:glyphs:{seed}", sym_hash=h)
            rows.append(d)
            i += 1
        p = out / f"{name}.jsonl.gz"
        raw = ("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n").encode()
        with open(p, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as gz:
            gz.write(raw)
        mc = {}
        for r in rows:
            for m in r["mechanics"]:
                mc[m] = mc.get(m, 0) + 1
        manifest["splits"][name] = {
            "n": len(rows), "id_range": [rows[0]["id"], rows[-1]["id"]],
            "seeds_tried": i, "skipped": len(skipped), "mechanic_counts": mc,
            "held_only": sum(r["mechanics"] == [held] for r in rows) if held else None,
            "file": p.name, "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "content_sha256": hashlib.sha256(raw).hexdigest()}
        print(name, manifest["splits"][name], flush=True)
    manifest["unique_layouts_total"] = len(seen)
    manifest["eval_order"] = "test splits are used in index order; first 300 by default; the " \
                             "power gate (DESIGN.md §5) may extend up to the full 1,000"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
