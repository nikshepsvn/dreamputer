"""Summarize E4 CPU-stage runs (results/e4/runs/<config><tag>.json) into the results table.

  python3 -I code/e4/analyze_e4.py [--tag ""|_dev] [--n 1000]

Per interaction t the program logs: correct (the chosen style is the user's current preferred
style), accepted, and whether the situation is the drifting one. Because the simulator's
acceptance probability is known exactly (3482/4096 if correct, 819/4096 otherwise), we use the
expected acceptance p_t of the chosen style for the speed metrics (lower variance than the
0/1 accepts); accepted counts are reported too.

Metrics (definitions fixed before the primary run):
  t80        first t <= N/2 at which the mean p over the last 50 interactions >= 0.8 * oracle
             (oracle = 3482/4096). Per seed; censored if never reached before the drift.
  t80_pop    first t at which the across-seed mean p_t (trailing 20-interaction mean) >= 0.8 *
             oracle (one number per config).
  recovery   after the drift (t >= N/2), visits to the drifted situation until 8 of the last 10
             visits pick the new preferred style (8/10 is the smallest count whose expected
             acceptance, 0.72, clears 0.8 * oracle); also given as interactions since the drift.
             Censored if not reached by N.
  tokens     exact ref.py trace tokens per decision: learner (L_* functions: choose + update),
             user simulator (U_*), whole program.
"""
import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RUNS = ROOT / "results" / "e4" / "runs"
P_COR, P_OTH = 3482 / 4096, 819 / 4096
BAR = 0.8 * P_COR
ORDER = ["oracle", "ts", "ts_d95", "ucb", "ucb_d95", "ctxfree_ts", "fixed", "random",
         "ts_d90", "ts_d98", "ts_d99", "ucb_c050", "ucb_c025", "ucb_c025_d95", "ucb_c025_d98"]


def codes(run: dict, n: int) -> list[int]:
    line = run["out"].split("\n")[0]
    assert len(line) == n, (run["seed"], len(line))
    return [ord(ch) - ord("a") for ch in line]


def t80(ps: list[float], half: int, w: int = 50) -> int | None:
    s = sum(ps[:w])
    for t in range(w, half + 1):
        if s / w >= BAR:
            return t
        if t < len(ps):
            s += ps[t] - ps[t - w]
    return None


def recovery(cs: list[int], half: int) -> tuple[int | None, int | None]:
    hist = []
    for t in range(half, len(cs)):
        if cs[t] >> 2 & 1:
            hist.append(cs[t] & 1)
            if len(hist) >= 10 and sum(hist[-10:]) >= 8:
                return len(hist), t - half + 1
    return None, None


def q(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    qs = statistics.quantiles(xs, n=4) if len(xs) > 1 else [xs[0]] * 3
    return {"n": len(xs), "median": statistics.median(xs), "p25": qs[0], "p75": qs[2],
            "mean": statistics.fmean(xs), "min": xs[0], "max": xs[-1]}


def summarize(name: str, data: dict, n: int) -> tuple[dict, list[float]]:
    half = n // 2
    rows, curve = [], [0.0] * n
    for r in data["runs"]:
        cs = codes(r, n)
        ps = [P_COR if c & 1 else P_OTH for c in cs]
        for t, p in enumerate(ps):
            curve[t] += p / len(data["runs"])
        rv, ri = recovery(cs, half)
        rows.append({
            "seed": r["seed"],
            "acc_all": sum(c >> 1 & 1 for c in cs) / n,
            "acc_pre": sum(c >> 1 & 1 for c in cs[:half]) / half,
            "acc_post": sum(c >> 1 & 1 for c in cs[half:]) / (n - half),
            "exp_pre": sum(ps[:half]) / half, "exp_post": sum(ps[half:]) / (n - half),
            "exp_last200": sum(ps[-200:]) / 200,
            "t80": t80(ps, half), "rec_visits": rv, "rec_inter": ri,
            "drift_visits_post": sum(c >> 2 & 1 for c in cs[half:]),
            "tok_learner": r["tokens_by_group"].get("learner", 0) / n,
            "tok_user": r["tokens_by_group"].get("user", 0) / n,
            "tok_total": r["tokens"] / n,
            "instr_total": r["instructions"] / n,
            "native_match": r["native_match"],
        })
    sm = [sum(curve[max(0, t - 19):t + 1]) / (t + 1 - max(0, t - 19)) for t in range(n)]
    t80_pop = next((t + 1 for t in range(n) if sm[t] >= BAR), None)
    get = lambda k: [x[k] for x in rows if x[k] is not None]  # noqa: E731
    s = {"config": name, "flags": data["meta"]["flags"], "seeds": data["meta"]["seeds"],
         "n_runs": len(rows), "all_native_match": all(x["native_match"] for x in rows),
         "t80_pop": t80_pop, "t80_censored": sum(x["t80"] is None for x in rows),
         "rec_censored": sum(x["rec_visits"] is None for x in rows)}
    for k in ["acc_all", "acc_pre", "acc_post", "exp_pre", "exp_post", "exp_last200", "t80",
              "rec_visits", "rec_inter", "drift_visits_post", "tok_learner", "tok_user",
              "tok_total", "instr_total"]:
        s[k] = q(get(k))
    return {"summary": s, "per_seed": rows}, curve


def fmt_med(d: dict, nd: int = 0, cens: int | None = None) -> str:
    if not d.get("n"):
        return "never" if cens else "–"
    f = f"{{:.{nd}f}}"
    txt = f"{f.format(d['median'])} [{f.format(d['p25'])}–{f.format(d['p75'])}]"
    return txt + (f" ({cens} cens.)" if cens else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    out, curves = {}, {}
    names = [x for x in ORDER if (RUNS / f"{x}{args.tag}.json").exists()]
    for name in names:
        data = json.loads((RUNS / f"{name}{args.tag}.json").read_text())
        out[name], curves[name] = summarize(name, data, args.n)
    dst = ROOT / "results" / "e4"
    (dst / f"summary{args.tag}.json").write_text(json.dumps(out, indent=1))
    with open(dst / f"curves{args.tag}.csv", "w") as f:  # mean expected acceptance, 25-blocks
        f.write("t_end," + ",".join(names) + "\n")
        for b in range(0, args.n, 25):
            f.write(f"{b + 25}," + ",".join(f"{statistics.fmean(curves[x][b:b + 25]):.4f}"
                                             for x in names) + "\n")
    hdr = ("| config | seeds | accept rate, all (mean) | exp. accept pre-drift | exp. accept "
           "post-drift | last 200 | t80 (interactions) | t80 pop. | recovery (drift-sit. visits) "
           "| recovery (interactions) | learner tok/decision | total tok/decision | native == ref |")
    lines = [hdr, "|" + "---|" * 13]
    for name in names:
        s = out[name]["summary"]
        lines.append(
            f"| {name} | {s['n_runs']} | {s['acc_all']['mean']:.3f} | {s['exp_pre']['mean']:.3f} "
            f"| {s['exp_post']['mean']:.3f} | {s['exp_last200']['mean']:.3f} "
            f"| {fmt_med(s['t80'], 0, s['t80_censored'])} | {s['t80_pop'] or 'never'} "
            f"| {fmt_med(s['rec_visits'], 0, s['rec_censored'])} "
            f"| {fmt_med(s['rec_inter'], 0, s['rec_censored'])} "
            f"| {s['tok_learner']['median']:.0f} | {s['tok_total']['median']:.0f} "
            f"| {'yes' if s['all_native_match'] else 'NO'} |")
    table = "\n".join(lines)
    (dst / f"table{args.tag}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
