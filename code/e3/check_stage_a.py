"""Local check of GPU stage A's outputs (CPU): every skill file loads under the bridge build's
host check, its block equals a fresh mirror practice of the same world (stamped with the same
name), and the practice response the circuit printed equals the mirror's. Prints the cost
figures (batch share and B = 1) and exactness counts.

  python3 -I code/e3/check_stage_a.py [results/e3/gpu_practice]
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror as M  # noqa: E402
import skillfile as SF  # noqa: E402
import worlds as WL  # noqa: E402

ROOT = HERE.parents[1]


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/e3/gpu_practice")
    s = json.loads((d / "summary.json").read_text())
    summ, rows = s["summary"], s["rows"]
    build = json.loads((HERE / "build" / "e3_bridge.json").read_text())
    assert summ["build"]["build_id"] == build["build_id"]
    bank = [w for sp in ("test", "testb", "dev")
            for w in WL.load_split(ROOT / f"results/e3/worlds/{sp}.random_glyphs.jsonl")]
    fw = M.Firmware(bank, int(build["build_id"], 16), int(build["bank_hash"], 16))
    ok_file = ok_block = ok_resp = 0
    for r in rows:
        w = fw.bank[r["world"]]
        block = SF.load(d / "skills" / f"w{w.wid}.skill", f"w{w.wid}", w, build)
        ok_file += 1
        resp = fw.call(M.tool_call_text("practice", world_id=w.wid, budget=summ["budget"]))
        fw.call(M.tool_call_text("save_skill", name=f"w{w.wid}"))
        ok_block += block == fw.A.to_bytes()
        ok_resp += r["practice_response"] == resp and r["output_from_circuit"] == resp
    share = [r["gpu_seconds"] for r in rows]
    alone = [r["gpu_seconds_alone"] for r in rows if r.get("gpu_seconds_alone") is not None]
    out = {"worlds": len(rows), "exact_rows": sum(r["exact"] for r in rows),
           "skill_files_pass_host_check": ok_file, "blocks_equal_mirror": ok_block,
           "responses_equal_mirror": ok_resp,
           "readbacks": [b["circuit_readback"] for b in summ["batches"]],
           "batch_seconds": [b["seconds"] for b in summ["batches"]],
           "gpu_seconds_total": summ["gpu_seconds_total"],
           "useful_tok_per_s": [b["useful_tok_per_s"] for b in summ["batches"]],
           "per_world_gpu_seconds_batch_share_median": round(st.median(share), 1),
           "per_world_gpu_seconds_alone_median": round(st.median(alone), 1) if alone else None,
           "alone_calibration": summ["alone_calibration"]}
    print(json.dumps(out, indent=1))
    (d / "local_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
