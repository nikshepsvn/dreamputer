"""Combined spend guard for E5's pods (the user's $20 cap for the 0.8B phase).

Every 5 minutes: read `lium spend --format json`, add the spend of E5's pods (by huid) to the
spend of E5 pods already removed (--prior), and if the total reaches --stop (default $19.50),
remove every E5 pod. Appends each reading to --log. Exits when no E5 pod is left.

  python3 -I code/e5/pod/spend_guard.py --pods calm-fox-13,brave-matrix-e8 --log results/e5/gpu/spend_guard.log
"""
import argparse
import json
import subprocess
import time


def spend() -> dict:
    out = subprocess.run(["lium", "spend", "--format", "json"], capture_output=True, text=True)
    return json.loads(out.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pods", required=True)
    ap.add_argument("--prior", type=float, default=0.0, help="spend of removed E5 pods")
    ap.add_argument("--stop", type=float, default=19.5)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    mine = set(a.pods.split(","))
    last: dict[str, float] = {}
    while True:
        try:
            d = spend()
        except (json.JSONDecodeError, OSError):
            time.sleep(a.every)
            continue
        live = {p["huid"]: p["spent_usd"] for p in d.get("pods", []) if p["huid"] in mine}
        gone = [h for h in last if h not in live]
        for h in gone:  # removed since the last reading: keep its final spend
            a.prior += last.pop(h)
            mine.discard(h)
        last.update(live)
        total = a.prior + sum(live.values())
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "live": live,
               "prior": round(a.prior, 3), "total": round(total, 3)}
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if total >= a.stop:
            for h in live:
                subprocess.run(["lium", "rm", h, "-y"], capture_output=True)
            with open(a.log, "a") as f:
                f.write(json.dumps({"stopped": list(live), "total": total}) + "\n")
            return
        if not live:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
