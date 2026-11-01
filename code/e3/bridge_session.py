"""Token-level bridge check: drive the E3 firmware through QwenPU's own bridge.Session with the
real Qwen3.5 tokenizer, the capture path the compiled circuit implements (bridge.py: every
token between <tool_call> and </tool_call> into a 16-byte text-buffer row, GO at </tool_call>,
each putchar echoed as a Qwen token). Every echoed response must equal the mirror's.

  vendor/QwenPU/.venv/bin/python -I code/e3/bridge_session.py [--worlds 1003,1010,2005]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror as M  # noqa: E402
import worlds as WL  # noqa: E402
from chipformer.rv import bridge as BR  # noqa: E402
from chipformer.rv import elf, ref  # noqa: E402
from chipformer.rv import spec as S  # noqa: E402

ROOT = HERE.parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="1003,1010,1105,1140,2005")
    ap.add_argument("--budget", type=int, default=800)
    ap.add_argument("--out", default=str(ROOT / "results" / "e3" / "bridge_session.json"))
    args = ap.parse_args()
    tokjson = BR.default_tokenizer()
    T = BR.Text(tokjson)
    build = json.loads((HERE / "build" / "e3_bridge.json").read_text())
    bank = [w for sp in ("test", "testb", "dev")
            for w in WL.load_split(ROOT / f"results/e3/worlds/{sp}.random_glyphs.jsonl")]
    rows = []
    for wid in map(int, args.worlds.split(",")):
        m = ref.Machine.from_program(elf.program(HERE / "build" / build["elf"]))
        BR.park(m)
        sess = BR.Session(T, m)
        fw = M.Firmware(bank, int(build["build_id"], 16), int(build["bank_hash"], 16))
        calls = [("practice", {"world_id": wid, "budget": args.budget}), ("explain_skill", {}),
                 ("start", {"world_id": wid})] + [("act", {"move": "skill"})] * 3 + \
                [("act", {"move": "left"}), ("save_skill", {"name": f"w{wid}"}),
                 ("load_skill", {"name": "nope", "world_id": wid})]
        for fn, p in calls:
            body = M.tool_call_text(fn, **p)
            ids = T.encode("<tool_call>" + body + "</tool_call>")
            inner = [q for q in ids if q not in (T.TCO, T.TCC)]
            longest = max(len(T.bytes[q]) for q in inner)
            sess.qwen(ids)
            got = T.decode_bytes(sess.runs[-1]).decode()
            want = ("\n<tool_response>\n" + fw.call(body) + "</tool_response>\n<think>\n\n"
                    "</think>\n\n")
            rows.append({"world": wid, "tool": fn, "tokens_in_call": len(inner),
                         "cap_max": S.CAP_MAX, "longest_token_bytes": longest,
                         "match": got == want, **({} if got == want else {"got": got, "want": want})})
        print(wid, all(r["match"] for r in rows if r["world"] == wid))
    summary = {"command": " ".join(sys.argv), "tokenizer": str(tokjson),
               "calls": len(rows), "matches": sum(r["match"] for r in rows),
               "max_tokens_in_a_call": max(r["tokens_in_call"] for r in rows),
               "max_token_bytes": max(r["longest_token_bytes"] for r in rows)}
    Path(args.out).write_text(json.dumps({"summary": summary, "calls": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
