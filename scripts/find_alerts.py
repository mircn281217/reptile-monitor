#!/usr/bin/env python3
"""Rule-based "unusual activity" alerts from a finished run. No AI, no training.

Every alert is a simple rule on tracks.csv and states.csv, so you can say exactly why it fired.
These are NOT behaviour calls. "Close contact" means two measured animals are near each other,
not that they fought or mated. Mating, biting and fighting are not detected.

Rules (all thresholds are options):
  long_rest     an animal is measured as still for --rest-s seconds in a row (fires when it reaches that length)
  out_of_view   an animal is not seen for --hidden-s seconds in a row (fires when it reaches that length)
  close_contact two animals are both measured and their centres are within --contact-px
                (fires on the first second of each contact)

Example:
  python scripts/find_alerts.py --animal 3
Writes out/long/alerts.csv with columns: t_s, kind, animals, detail, rule
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-dir", default="out/long")
    ap.add_argument("--animal", type=int, default=3, help="animal for the long-rest and out-of-view rules")
    ap.add_argument("--rest-s", type=int, default=60)
    ap.add_argument("--hidden-s", type=int, default=60)
    ap.add_argument("--contact-px", type=float, default=200.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = Path(args.long_dir)
    tracks = defaultdict(dict)
    for r in csv.DictReader(open(d / "all_tracks.csv")):
        tracks[int(r["frame"])][int(r["animal_id"])] = r
    states = {}
    for r in csv.DictReader(open(d / "states.csv")):
        states[(int(r["frame"]), int(r["animal_id"]))] = r["state"]
    frames = sorted(tracks)
    A = args.animal
    alerts = []

    # long rest and out of view: run lengths on one animal
    def run_alerts(pred, need, kind, text):
        run = 0
        for f in frames:
            if pred(f):
                run += 1
                if run == need:
                    alerts.append((f - 1, kind, str(A), text.format(a=A, n=need),
                                   f"{kind}: {need} s in a row"))
            else:
                run = 0

    run_alerts(lambda f: states.get((f, A)) == "stationary" and tracks[f][A]["position_status"] == "measured",
               args.rest_s, "long_rest", "Animal {a} has been still for {n} s")
    run_alerts(lambda f: states.get((f, A), "not_visible") == "not_visible" and
               tracks[f][A]["position_status"] != "measured",
               args.hidden_s, "out_of_view", "Animal {a} not seen for {n} s")

    # close contact between any two animals, both measured
    ids = sorted({a for f in frames for a in tracks[f]})
    prev = set()
    for f in frames:
        now = set()
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                ta, tb = tracks[f].get(a), tracks[f].get(b)
                if not ta or not tb:
                    continue
                if ta["position_status"] == "measured" and tb["position_status"] == "measured" and ta["cx"] and tb["cx"]:
                    dist = math.dist((float(ta["cx"]), float(ta["cy"])), (float(tb["cx"]), float(tb["cy"])))
                    if dist < args.contact_px:
                        now.add((a, b))
                        if (a, b) not in prev:
                            alerts.append((f - 1, "close_contact", f"{a},{b}",
                                           f"Animals {a} and {b} within {args.contact_px:.0f} px ({dist:.0f} px)",
                                           f"close_contact: centres under {args.contact_px:.0f} px, both measured"))
        prev = now

    alerts.sort()
    out = Path(args.out) if args.out else d / "alerts.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "kind", "animals", "detail", "rule"])
        w.writerows(alerts)
    kinds = defaultdict(int)
    for a in alerts:
        kinds[a[1]] += 1
    print(f"wrote {out}: {len(alerts)} alerts {dict(kinds)}")


if __name__ == "__main__":
    main()
