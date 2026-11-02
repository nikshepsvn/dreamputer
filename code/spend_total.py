"""Project-wide GPU spend ledger: sums results/spend.csv across the experiment branches.

  python3 -I code/spend_total.py [--out results/SPEND_TOTAL.md]

Ledgers: master and every worktree-dp-* branch. Each branch's ledger is read from its commit (git show BRANCH:results/spend.csv). If the
worktree's working copy differs (rows not committed yet), the working copy wins, since it is the
newer record. Only dollars actually logged in the usd column count as "logged". Rows with no usd
that record a rental at a $/h rate, and that no later priced row closes (same pod/node name),
are "open": their cost so far is estimated as hours since the rental time x rate, and shown
separately. Subtotal rows (provider "total ...", or "total" in the job) are skipped and listed,
since they restate rows above them. A priced row naming the same pods with the same hours and USD
as one already counted (e.g. copied into another branch's ledger) is counted once.
"""
import argparse
import csv
import io
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CAP_USD = 50.0  # brief section 4: ask before > $50 total


def sources() -> list[tuple[str, str, Path | None]]:
    """master plus every worktree-dp-* branch (label, branch, worktree dir)."""
    out = subprocess.run(["git", "-C", str(REPO), "for-each-ref", "--format=%(refname:short)",
                          "refs/heads/worktree-dp-*"], capture_output=True, text=True).stdout
    found = [("master", "master", REPO)]
    for branch in sorted(out.split()):
        label = branch.removeprefix("worktree-")
        tree = REPO / ".claude/worktrees" / label
        found.append((label, branch, tree if tree.exists() else None))
    return found


POD_NAME = re.compile(r"\b[a-z]+-[a-z]+-[0-9a-f]{2}\b")  # lium names, e.g. zesty-raven-86
RATE = re.compile(r"\$(\d+(?:\.\d+)?)/h")


def committed(branch: str) -> str | None:
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{branch}:results/spend.csv"],
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def working(tree: Path | None) -> str | None:
    p = tree / "results/spend.csv" if tree else None
    return p.read_text() if p and p.exists() else None


def load(branch: str, tree: Path | None) -> tuple[list[dict], str]:
    git_text, wc_text = committed(branch), working(tree)
    if wc_text is not None and wc_text != git_text:
        text, origin = wc_text, "working copy (uncommitted rows)"
    elif git_text is not None:
        text, origin = git_text, f"git show {branch}"
    else:
        return [], "no ledger"
    return list(csv.DictReader(io.StringIO(text))), origin


def num(s: str | None) -> float | None:
    s = (s or "").strip()
    return float(s) if s else None


def experiment(job: str) -> str:
    ids = sorted(set(re.findall(r"\bE\d\b", job or "")))
    return "+".join(ids) if ids else "(unlabeled)"


def started(date: str) -> datetime | None:
    try:
        t = datetime.fromisoformat(date.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo and "T" in date else None


def open_rentals(rows: list[dict], now: datetime) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        text = " ".join(r.get(k) or "" for k in ("gpu", "job", "notes"))
        rate = RATE.search(text)
        if num(r.get("usd")) is not None or not rate:
            continue
        names = set(POD_NAME.findall(text))
        closed = any(num(later.get("usd")) is not None and names &
                     set(POD_NAME.findall((later.get("gpu") or "") + " " + (later.get("notes") or "")))
                     for later in rows[i + 1:])
        if closed:
            continue
        t0 = started(r["date"]) or rental_time_from_notes(r)
        hours = (now - t0).total_seconds() / 3600 if t0 else None
        out.append({"row": r, "rate": float(rate.group(1)), "start": t0, "hours": hours,
                    "est_usd": hours * float(rate.group(1)) if hours is not None else None})
    return out


def rental_time_from_notes(r: dict) -> datetime | None:
    m = re.search(r"(\d{2}):(\d{2}):?(\d{2})?Z", r.get("notes") or "")
    d = re.match(r"\d{4}-\d{2}-\d{2}", r.get("date") or "")
    if not (m and d):
        return None
    return datetime.fromisoformat(f"{d.group(0)}T{m.group(1)}:{m.group(2)}:{m.group(3) or '00'}+00:00")


def is_subtotal(r: dict) -> bool:
    return ((r.get("provider") or "").strip().lower().startswith("total")
            or re.search(r"\btotal\b", (r.get("job") or "").lower()) is not None)


JOB_ID = re.compile(r"\bjob-[0-9a-f]{8}\b")  # bounded `lium job run` pods


def rental_key(r: dict) -> tuple | None:
    """Identity of a priced rental, for dedupe across ledgers.

    Since branches are merged into master, the same row appears in several ledgers,
    so an exact all-column match counts once even when it names no pod.
    """
    names = POD_NAME.findall(r.get("gpu") or "") + JOB_ID.findall(r.get("gpu") or "")
    if names:
        return (tuple(sorted(set(names))), num(r.get("hours")), num(r.get("usd")))
    return ("row",) + tuple(sorted((k, (v or "").strip()) for k, v in r.items()))


def report(now: datetime) -> str:
    lines = [f"# Project GPU spend", "",
             f"Generated {now:%Y-%m-%d %H:%M}Z by `code/spend_total.py` (re-run to refresh). "
             f"Cap: ${CAP_USD:.0f} total (brief section 4).", ""]
    per_exp: dict[str, list[float]] = {}
    src_rows, opens, skipped, seen = [], [], [], set()
    for label, branch, tree in sources():
        rows, origin = load(branch, tree)
        skipped += [(label, r, "subtotal") for r in rows if is_subtotal(r)]
        rows = [r for r in rows if not is_subtotal(r)]
        logged = 0.0
        for r in rows:
            usd, hrs = num(r.get("usd")), num(r.get("hours"))
            if usd is None:
                continue
            key = rental_key(r)
            if key and key in seen:
                skipped.append((label, r, "duplicate of a row already counted"))
                continue
            if key:
                seen.add(key)
            logged += usd
            e = per_exp.setdefault(experiment(r.get("job", "")), [0.0, 0.0])
            e[0] += hrs or 0.0
            e[1] += usd
        o = open_rentals(rows, now)
        opens += [(label, x) for x in o]
        src_rows.append((label, origin, len(rows), logged))
    total = sum(s[3] for s in src_rows)
    est = sum(x["est_usd"] or 0.0 for _, x in opens)

    lines += ["## Overall", "", "| | USD | of $50 cap |", "|---|---:|---:|",
              f"| Logged (priced rows) | ${total:.2f} | {total / CAP_USD:.1%} |",
              f"| Open rentals, estimated so far | ${est:.2f} | {est / CAP_USD:.1%} |",
              f"| **Logged + estimated** | **${total + est:.2f}** | **{(total + est) / CAP_USD:.1%}** |",
              f"| Headroom left | ${CAP_USD - total - est:.2f} | |", ""]
    lines += ["## Per experiment (logged)", "", "| Experiment | GPU-h | USD |", "|---|---:|---:|"]
    lines += [f"| {k} | {v[0]:.2f} | ${v[1]:.2f} |" for k, v in sorted(per_exp.items())]
    lines += ["", "## Open rentals (no final cost logged yet)", ""]
    if opens:
        lines += ["| Ledger | Job | GPU | Rented (UTC) | Rate | Hours so far | Est. USD |",
                  "|---|---|---|---|---:|---:|---:|"]
        for label, x in opens:
            r, known = x["row"], x["hours"] is not None
            start = f"{x['start']:%m-%d %H:%M}" if x["start"] else "?"
            hours, usd = (f"{x['hours']:.2f}", f"${x['est_usd']:.2f}") if known else ("?", "?")
            lines.append(f"| {label} | {r.get('job', '')} | {r.get('gpu', '')} | {start} | "
                         f"${x['rate']:.2f}/h | {hours} | {usd} |")
        lines += ["", "Estimates assume each pod is still running now; a pod removed without a "
                  "priced row is over-counted. Check with `lium ps` before relying on them."]
    else:
        lines.append("None.")
    lines += ["", "## Rows not counted", ""]
    if skipped:
        lines += ["| Ledger | Job | GPU | USD | Why |", "|---|---|---|---:|---|"]
        lines += [f"| {l} | {r.get('job') or r.get('provider', '')} | {r.get('gpu', '')} | "
                  f"{r.get('usd', '')} | {why} |" for l, r, why in skipped]
    else:
        lines.append("None.")
    lines += ["", "## Sources", "", "| Ledger | Read from | Rows | Logged USD |", "|---|---|---:|---:|"]
    lines += [f"| {l} | {o} | {n} | ${u:.2f} |" for l, o, n, u in src_rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/SPEND_TOTAL.md"))
    args = ap.parse_args()
    text = report(datetime.now(timezone.utc))
    Path(args.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
