"""E6: the savings table from results/e6/td_sweep.json (and the dream-share profile, if present).

  python3 -I code/e6/td_table.py      -> results/e6/savings.md, results/e6/savings.csv
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "results" / "e6"
TD_CORE, TD_TERM = 10, 6  # tokens of a TD op record (ref_td.py)


def med(xs: list[float]) -> float:
    return statistics.median(xs)


def main() -> None:
    runs = json.loads((RES / "td_sweep.json").read_text())["runs"]
    prof_path = RES / "dream_share.json"
    prof = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    cells: dict[tuple[str, int], list[dict]] = {}
    for r in runs:
        cells.setdefault((r["world"], r["dreams"]), []).append(r)
    rows = []
    for (world, d), rs in sorted(cells.items(), key=lambda kv: (kv[1][0]["maze"], kv[0][1])):
        u = [r["unfused"]["tokens"] for r in rs]
        q = [r["TDQI"] for r in rs]
        ratio = lambda f: [a / f(b) for a, b in zip(u, q)]  # noqa: E731
        core = ratio(lambda b: b["tokens"])
        lean = ratio(lambda b: b["tokens"] + b["lean_delta"])
        unit = ratio(lambda b: b["tokens"] + b["unit_delta"])
        free = ratio(lambda b: b["tokens"] - TD_CORE * (b["td_ops"] - b["td_terminal"])
                     - TD_TERM * b["td_terminal"])
        tdq = [a / r["TDQ"]["tokens"] for a, r in zip(u, rs)]
        ins = [r["unfused"]["instructions"] / r["TDQI"]["instructions"] for r in rs]
        ok = all(r[n]["identical_to_unfused"] and r[n]["emu_matches_ref"]
                 and r[n]["fault"] is None and r[n]["reached_exit"]
                 for r in rs for n in ("TDQ", "TDQI"))
        rows.append({
            "world": world, "dreams": d, "n": len(rs), "bit_identical": ok,
            "unfused_median_tokens": med(u),
            "TDQI_median_tokens": med([b["tokens"] for b in q]),
            "TDQI_core_x_median": med(core), "TDQI_core_x_min": min(core),
            "TDQI_core_x_max": max(core),
            "TDQI_lean_x_median": med(lean), "TDQI_unit_x_median": med(unit),
            "TDQ_core_x_median": med(tdq),
            "instr_x_median": med(ins),
            "bound_free_td_x_median": med(free),
            "dream_share_unfused_s1": prof.get(f"{world}/{d}"),
        })
    with open(RES / "savings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "| World | Dreams | n | bit-identical | Unfused median tok | TDQI median tok | "
        "TDQI × (core) median [min–max] | lean × | unit × | TDQ × | instr × | "
        "bound: TD op free × | dream() share (s1) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        share = r["dream_share_unfused_s1"]
        lines.append(
            f"| {r['world']} | {r['dreams']} | {r['n']} | {'yes' if r['bit_identical'] else 'NO'} "
            f"| {r['unfused_median_tokens']:,.0f} | {r['TDQI_median_tokens']:,.0f} "
            f"| {r['TDQI_core_x_median']:.3f} [{r['TDQI_core_x_min']:.3f}–"
            f"{r['TDQI_core_x_max']:.3f}] | {r['TDQI_lean_x_median']:.3f} "
            f"| {r['TDQI_unit_x_median']:.3f} | {r['TDQ_core_x_median']:.3f} "
            f"| {r['instr_x_median']:.3f} | {r['bound_free_td_x_median']:.3f} "
            f"| {'' if share is None else f'{100 * share:.0f}%'} |")
    (RES / "savings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
