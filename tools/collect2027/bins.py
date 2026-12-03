"""Counts a run's training episodes per London time window and outcome.

usage: bins.py <run id> [per-bin target, default 250] [day|night]
Reads the "[rlt|act rollout] {...}" lines of experiment-data/logs/<run>/actor*.log, once per
(session, rollout index). Day is 06:00-18:00 Europe/London, night the rest. Prints
"day_success day_failure night_success night_failure total" and exits 0 when every bin
(or both bins of the given window) holds at least the target.
"""
import glob, json, re, sys
from datetime import datetime
from zoneinfo import ZoneInfo

LOGS = "/scr/hyeonhoo/code/armnet-rlt/experiment-data/logs"
LONDON = ZoneInfo("Europe/London")


def window(iso):
    hour = datetime.fromisoformat(iso).astimezone(LONDON).hour
    return "day" if 6 <= hour < 18 else "night"


def count(run):
    seen, bins = set(), {(w, o): 0 for w in ("day", "night") for o in ("success", "failure")}
    for path in sorted(glob.glob(f"{LOGS}/{run}/actor*.log")):
        for line in open(path, errors="replace"):
            m = re.search(r"\[(?:rlt|act) rollout\] (\{.*\})", line)
            if not m:
                continue
            try:
                r = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            key = (r.get("session_id"), r.get("session_rollout_index"))
            if key in seen or not r.get("started_at"):
                continue
            seen.add(key)
            bins[(window(r["started_at"]), "success" if r.get("success") else "failure")] += 1
    return bins


if __name__ == "__main__":
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    b = count(sys.argv[1])
    vals = [b[("day", "success")], b[("day", "failure")], b[("night", "success")], b[("night", "failure")]]
    print(*vals, sum(vals))
    if len(sys.argv) > 3:
        vals = [b[(sys.argv[3], "success")], b[(sys.argv[3], "failure")]]
    sys.exit(0 if min(vals) >= target else 1)
