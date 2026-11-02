"""Combined spend guard for E5's pods (the user's $20 cap for the 0.8B phase).

Every --every seconds: read `lium spend --format json` (60 s timeout), find E5's pods (name
starts with "e5-"), add the spend of E5 pods already removed (--prior, plus any pod seen earlier
that has since gone), and if the total reaches --stop (default $19.50) remove every E5 pod.
Logs every loop, including failed readings. A Mac-side backstop only: pods also remove
themselves when their queue ends (pod/selfremove), and carry a TTL from `lium up --ttl`.

  nohup python3 -I code/e5/pod/spend_guard.py --prior 6.74 --log results/e5/gpu/spend_guard.log &
"""
import argparse
import json
import subprocess
import time


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(path: str, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps({"time": now(), **rec}) + "\n")


def spend() -> dict:
    out = subprocess.run(["lium", "spend", "--format", "json"], capture_output=True, text=True,
                         timeout=60)
    return json.loads(out.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=float, default=0.0, help="spend of removed E5 pods")
    ap.add_argument("--stop", type=float, default=19.5)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--prefix", default="e5-")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    last: dict[str, float] = {}
    while True:
        try:
            d = spend()
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as e:
            log(a.log, {"error": type(e).__name__, "prior": round(a.prior, 3),
                        "last_live": last})
            time.sleep(a.every)
            continue
        live = {p["huid"]: p["spent_usd"] for p in d.get("pods", [])
                if str(p.get("name", "")).startswith(a.prefix)}
        for h in [h for h in last if h not in live]:  # removed since the last reading
            a.prior += last.pop(h)
        last.update(live)
        total = a.prior + sum(live.values())
        log(a.log, {"live": live, "prior": round(a.prior, 3), "total": round(total, 3)})
        if total >= a.stop and live:
            for h in live:
                try:
                    subprocess.run(["lium", "rm", h, "-y"], capture_output=True, timeout=120)
                except subprocess.TimeoutExpired:
                    pass
            log(a.log, {"stopped": list(live), "total": round(total, 3)})
        time.sleep(a.every)


if __name__ == "__main__":
    main()
