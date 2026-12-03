"""Score the blind spot-check: your answers vs what the tool said.

  python scripts/score_spotcheck.py --answers ~/Downloads/spotcheck_answers.csv

Reports (strict: a frame you could not judge counts as a miss, not a skip):
  - box check: how often the orange box was really on the walker tortoise
  - zone: percent agreement and Cohen's kappa (seen frames only)
  - movement: percent agreement and Cohen's kappa, walking / still / not seen
  Each is shown for the 30 random frames (overall) and for the 10 long-distance matches.
With so few frames the 95% range is wide. It is printed so nobody over-reads it.
"""
import argparse
import csv
import math
import os
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--answers", required=True)
ap.add_argument("--key", default="out/spotcheck/key_hidden.csv")
ap.add_argument("--out", default="out/spotcheck/spotcheck_scores.csv")
a = ap.parse_args()

key = {int(r["sample"]): r for r in csv.DictReader(open(a.key))}
ans = {int(r["sample"]): r for r in csv.DictReader(open(a.answers))}
missing = [n for n in key if n not in ans or "" in (ans[n]["q1_box"], ans[n]["q2_zone"], ans[n]["q3_move"])]
if missing:
    print("Not answered:", missing, "- scoring only the answered ones.")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in pairs) / n
    cx, cy = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def move_you(v):
    return "not_visible" if v == "cannot see it" else {"walking": "walking", "still": "stationary"}[v]


rows_out = []


def report(name, pairs):
    n = len(pairs)
    k = sum(x == y for x, y in pairs)
    lo, hi = wilson(k, n)
    line = f"{name:34s} {k}/{n} agree = {100 * k / max(n, 1):.0f}%  (95% range {100 * lo:.0f}-{100 * hi:.0f}%)  kappa {kappa(pairs):.2f}"
    print(line)
    rows_out.append([name, k, n, round(100 * k / max(n, 1), 1), round(100 * lo, 1), round(100 * hi, 1), round(kappa(pairs), 3)])


for stratum, label in (("random", "RANDOM frames (overall)"), ("far", "LONG-DISTANCE matches")):
    ids = [n for n in key if key[n]["stratum"] == stratum and n not in missing]
    print(f"\n== {label}: {len(ids)} frames ==")
    # box check: only where the tool drew a box
    boxed = [n for n in ids if key[n]["has_box"] == "True"]
    on = sum(ans[n]["q1_box"] == "Box is on it" for n in boxed)
    lo, hi = wilson(on, len(boxed))
    print(f"{'box on the walker':34s} {on}/{len(boxed)} = {100 * on / max(len(boxed), 1):.0f}%  (95% range {100 * lo:.0f}-{100 * hi:.0f}%)")
    rows_out.append([f"{stratum}: box on walker", on, len(boxed), round(100 * on / max(len(boxed), 1), 1), round(100 * lo, 1), round(100 * hi, 1), ""])
    wrong = [n for n in boxed if ans[n]["q1_box"] in ("Box is on another tortoise", "Box is on something else")]
    missed = [n for n in ids if key[n]["has_box"] != "True" and ans[n]["q1_box"] == "No box, but I can see it"]
    print(f"  box on the wrong thing: {len(wrong)} (samples {wrong})   tool had no box but you could see it: {len(missed)} (samples {missed})")
    report(f"{stratum}: zone", [(key[n]["tool_zone"], ans[n]["q2_zone"]) for n in ids])
    report(f"{stratum}: movement", [(key[n]["tool_state"], move_you(ans[n]["q3_move"])) for n in ids])
    if stratum == "random":
        seen = [n for n in ids if key[n]["tool_seen"] == "True"]
        report("random: zone, tool-seen frames only", [(key[n]["tool_zone"], ans[n]["q2_zone"]) for n in seen])
        report("random: movement, tool-seen only", [(key[n]["tool_state"], move_you(ans[n]["q3_move"])) for n in seen])

with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["what", "agree", "n", "percent", "range_low", "range_high", "kappa"])
    w.writerows(rows_out)
print("\nwrote", a.out)
