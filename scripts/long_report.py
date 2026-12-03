"""Extra figures and tables for the long run (one animal, from states.csv + all_tracks.csv).

  python scripts/long_report.py --animal 3

Makes in out/long/report/:
  1_activity_strip.png     walking / still / hidden, second by second and per 5-minute block
  2_bouts.png + bouts.csv  separate walks and rests: how many, how long
  3_distance_speed.png     distance and speed (pixels, 1 frame per second)
  4_zone_visits.png + zone_visits.csv   visits to lamp_left / lamp_right / outside
  5_path.png               track line coloured by time, with a straightness score
  report_summary.json      every number printed on the figures

Only frames where the animal was SEEN (measured) are used for positions, steps, speed,
zone visits and the path. Hidden and inferred time is shown as hidden, never filled in.
Pixels are not cm, and 1 frame per second cuts corners, so distances are a lower bound.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WALK, STILL, HIDDEN, FAR = "#D55E00", "#0072B2", "#BBBBBB", "#F0E442"   # colour-blind safe
ZONE_COL = {"lamp_left": "#E69F00", "lamp_right": "#CC79A7", "outside": "#009E73"}

ap = argparse.ArgumentParser()
ap.add_argument("--states", default="out/long/states.csv")
ap.add_argument("--tracks", default="out/long/all_tracks.csv")
ap.add_argument("--frames", default="data/long/seg_001", help="folder with frame jpgs; the first one is the path background")
ap.add_argument("--out-dir", default="out/long/report")
ap.add_argument("--animal", type=int, default=3)
ap.add_argument("--fps", type=float, default=1.0)
ap.add_argument("--block-s", type=float, default=300.0, help="block length for the strip chart, seconds")
ap.add_argument("--min-step-px", type=float, default=3.0, help="steps smaller than this are tracking jitter (same as metrics.py)")
ap.add_argument("--gap-s", type=float, default=5.0, help="a hidden gap longer than this breaks a zone visit or a path line")
ap.add_argument("--min-path-bout-s", type=float, default=10.0, help="shortest walk used for the straightness score")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
dt = 1.0 / a.fps

# ---------- read ----------
rows = [r for r in csv.DictReader(open(a.states)) if int(r["animal_id"]) == a.animal]
rows.sort(key=lambda r: int(r["frame"]))
pos = {}
for r in csv.DictReader(open(a.tracks)):
    if int(r["animal_id"]) == a.animal:
        if r["cx"] == "" or r["cy"] == "":
            continue  # lost rows have no position
        pos[int(r["frame"])] = (float(r["cx"]), float(r["cy"]), int(r["visible"]), r["position_status"])

frames = np.array([int(r["frame"]) for r in rows])
t = np.array([float(r["t_seconds"]) for r in rows])
state = np.array([r["state"] for r in rows])
zone = np.array([r["zone"] for r in rows])
# "seen" = a measured position this frame (not hidden, not held, not reassigned)
seen = np.array([pos.get(f, (0, 0, 0, ""))[2] == 1 and pos[f][3] == "measured" and s != "not_visible"
                 for f, s in zip(frames, state)])
# rows matched at a long distance (reassigned_far) count as not seen in metrics.py. A spot-check showed the box
# was usually on the right animal, so they get their own colour: "probably there, not measured". Never added to walking.
status = np.array([pos.get(f, (0, 0, 0, "lost"))[3] for f in frames])
state_raw = state.copy()
state = np.where((state_raw == "not_visible") & (status == "reassigned_far"), "matched_far", state_raw)
n = len(rows)
total_s = n * dt
note = (f"Animal {a.animal}. Pixels, not cm. {a.fps:g} frame per second. Only frames where the animal was seen are used "
        "for distance, speed, zones and path.")
summary = {"animal": a.animal, "frames": int(n), "seconds": total_s, "seen_frames": int(seen.sum())}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def foot(fig, extra=None):
    txt = note + ("\n" + extra if extra else "")
    fig.text(0.01, -0.03, txt, fontsize=7.5, color="#444", va="top")


# ---------- 1. activity strip ----------
colmap = {"walking": WALK, "stationary": STILL, "matched_far": FAR, "not_visible": HIDDEN}
rgb = np.array([[int(colmap[s][i:i + 2], 16) for i in (1, 3, 5)] for s in state], dtype=np.uint8)[None]
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 5), dpi=160, gridspec_kw={"height_ratios": [1, 3.2], "hspace": 0.45})
ax0.imshow(rgb, aspect="auto", extent=[0, total_s / 60, 0, 1], interpolation="nearest")
ax0.set_yticks([])
ax0.set_xlabel("time (min). Orange walking, blue still, yellow matched at long distance, grey not seen", fontsize=9)
ax0.set_title("A  Second by second", loc="left", fontsize=11, fontweight="bold")
nb = int(np.ceil(total_s / a.block_s))
blocks = []
for b in range(nb):
    m = (t >= b * a.block_s) & (t < (b + 1) * a.block_s)
    blocks.append([(state[m] == k).sum() * dt / 60 for k in ("walking", "stationary", "matched_far", "not_visible")])
blocks = np.array(blocks)
x = np.arange(nb)
bottom = np.zeros(nb)
for j, (lab, c) in enumerate([("walking", WALK), ("still", STILL), ("matched at long distance (probably there, not measured)", FAR), ("hidden / not seen", HIDDEN)]):
    ax1.bar(x, blocks[:, j], bottom=bottom, color=c, label=lab, width=0.8)
    bottom += blocks[:, j]
ax1.set_xticks(x)
ax1.set_xticklabels([f"{int(b * a.block_s / 60)}-{int(min((b + 1) * a.block_s, total_s) / 60 + 0.5)}" for b in range(nb)], fontsize=8)
ax1.set_xlabel("minutes into the video", fontsize=9)
ax1.set_ylabel("minutes in block", fontsize=9)
ax1.set_title(f"B  Per {a.block_s / 60:g}-minute block", loc="left", fontsize=11, fontweight="bold")
ax1.set_ylim(0, 6.4)
ax1.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
style(ax1)
foot(fig, "Yellow = a long-distance match (spot-check: usually the right animal and walking). It is shown apart and never added to measured walking.")
fig.savefig(os.path.join(a.out_dir, "1_activity_strip.png"), bbox_inches="tight")
plt.close(fig)
summary["blocks_minutes_walk_still_matchedfar_hidden"] = np.round(blocks, 2).tolist()
summary["seconds_by_class"] = {k: float((state == k).sum() * dt) for k in ("walking", "stationary", "matched_far", "not_visible")}

# ---------- 2. bouts ----------
bouts = []
i = 0
while i < n:
    j = i
    while j + 1 < n and state[j + 1] == state[i]:
        j += 1
    bouts.append({"state": state[i], "start_s": float(t[i]), "seconds": (j - i + 1) * dt,
                  "after_hidden": bool(i > 0 and state[i - 1] in ("not_visible", "matched_far") and state[i] not in ("not_visible", "matched_far")),
                  "before_hidden": bool(j + 1 < n and state[j + 1] in ("not_visible", "matched_far") and state[i] not in ("not_visible", "matched_far"))})
    i = j + 1
with open(os.path.join(a.out_dir, "bouts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(bouts[0].keys()))
    w.writeheader()
    w.writerows(bouts)
bout_stats = {}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160, gridspec_kw={"wspace": 0.3})
for ax, k, c, lab in [(axs[0], "walking", WALK, "Walks"), (axs[1], "stationary", STILL, "Rests (still)")]:
    d = np.array([b["seconds"] for b in bouts if b["state"] == k])
    if len(d):
        bins = np.unique(np.round(np.geomspace(max(dt, d.min()), d.max() + 1, 14)))
        ax.hist(d, bins=bins, color=c)
        ax.set_xscale("log")
        bout_stats[k] = {"count": int(len(d)), "total_s": float(d.sum()), "median_s": float(np.median(d)),
                         "mean_s": float(d.mean()), "longest_s": float(d.max()),
                         "touching_hidden_gap": int(sum(b["after_hidden"] or b["before_hidden"] for b in bouts if b["state"] == k))}
        ax.set_title(f"{lab}: {len(d)} bouts, median {np.median(d):.0f} s, longest {d.max():.0f} s",
                     loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel("bout length (s, log scale)", fontsize=9)
    ax.set_ylabel("number of bouts", fontsize=9)
    style(ax)
foot(fig, "A bout ends when the state changes or the animal is hidden, so bouts next to a hidden gap may really be longer (flagged in bouts.csv).")
fig.savefig(os.path.join(a.out_dir, "2_bouts.png"), bbox_inches="tight")
plt.close(fig)
summary["bouts"] = bout_stats

# ---------- 3. distance and speed ----------
steps, step_t = [], []
for i in range(1, n):
    if seen[i] and seen[i - 1] and frames[i] - frames[i - 1] == 1:
        (x0, y0, _, _), (x1, y1, _, _) = pos[frames[i - 1]], pos[frames[i]]
        d = float(np.hypot(x1 - x0, y1 - y0))
        steps.append(d)
        step_t.append(t[i])
steps, step_t = np.array(steps), np.array(step_t)
kept = steps >= a.min_step_px
speed = steps[kept] / dt
dist_total = float(steps[kept].sum())
per_block = [float(steps[kept & (step_t >= b * a.block_s) & (step_t < (b + 1) * a.block_s)].sum()) for b in range(nb)]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160, gridspec_kw={"wspace": 0.3})
cap = float(np.percentile(speed, 99)) * 1.1
axs[0].hist(speed[speed <= cap], bins=30, color=WALK)
axs[0].set_xlim(0, cap)
n_beyond = int((speed > cap).sum())
axs[0].axvline(np.median(speed), color="k", lw=1, ls=":")
axs[0].set_xlabel("speed between frames (px per second)", fontsize=9)
axs[0].set_ylabel("number of steps", fontsize=9)
axs[0].set_title(f"A  Speed. Median {np.median(speed):.0f} px/s", loc="left", fontsize=10, fontweight="bold")
if n_beyond:
    axs[0].text(0.98, 0.95, f"{n_beyond} faster steps\nnot shown", transform=axs[0].transAxes, ha="right", va="top", fontsize=8, color="#444")
axs[1].bar(x, per_block, color=WALK, width=0.8)
axs[1].set_xticks(x)
axs[1].set_xticklabels([str(int(b * a.block_s / 60)) for b in range(nb)], fontsize=8)
axs[1].set_xlabel("block start (min)", fontsize=9)
axs[1].set_ylabel("distance (px)", fontsize=9)
axs[1].set_title(f"B  Distance per block. Total {dist_total:,.0f} px", loc="left", fontsize=10, fontweight="bold")
for ax in axs:
    style(ax)
foot(fig, f"Steps under {a.min_step_px:g} px are ignored as jitter. Only steps between two seen frames in a row. At 1 fps the real path is longer.")
fig.savefig(os.path.join(a.out_dir, "3_distance_speed.png"), bbox_inches="tight")
plt.close(fig)
summary["distance_px_lower_bound"] = dist_total
summary["speed_steps_beyond_axis"] = n_beyond
summary["speed_px_per_s"] = {"median": float(np.median(speed)), "p90": float(np.percentile(speed, 90)), "steps_used": int(kept.sum())}
summary["distance_px_per_block"] = [round(v, 1) for v in per_block]

# ---------- 4. zone visits ----------
visits = []
i = 0
while i < n:
    if not seen[i] or zone[i] == "":
        i += 1
        continue
    j = i
    while j + 1 < n and seen[j + 1] and zone[j + 1] == zone[i]:
        j += 1
    prev = np.nonzero(seen[:i])[0]          # last seen frame before this visit
    gap_before = float(t[i] - t[prev[-1]] - dt) if len(prev) else 0.0   # hidden time in between
    visits.append({"zone": zone[i], "start_s": float(t[i]), "seconds": (j - i + 1) * dt, "gap_before_s": gap_before})
    i = j + 1
with open(os.path.join(a.out_dir, "zone_visits.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["zone", "start_s", "seconds", "gap_before_s"])
    w.writeheader()
    w.writerows(visits)
zones = [z for z in ("lamp_left", "lamp_right", "outside") if any(v["zone"] == z for v in visits)] or sorted({v["zone"] for v in visits})
direct = {}
for p, q in zip(visits[:-1], visits[1:]):
    if q["gap_before_s"] <= a.gap_s:   # no long hidden gap in between
        key = f'{p["zone"]} -> {q["zone"]}'
        direct[key] = direct.get(key, 0) + 1
zstats = {}
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), dpi=160, gridspec_kw={"width_ratios": [2.2, 1, 1], "wspace": 0.4})
zrgb = np.full((1, n, 3), 255, dtype=np.uint8)
for k in range(n):
    if seen[k] and zone[k] in ZONE_COL:
        c = ZONE_COL[zone[k]]
        zrgb[0, k] = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
axs[0].imshow(zrgb, aspect="auto", extent=[0, total_s / 60, 0, 1], interpolation="nearest")
axs[0].set_yticks([])
axs[0].set_xlabel("time (min). White = not seen. Colours as in B and C", fontsize=9)
axs[0].set_title("A  Where it was, when seen", loc="left", fontsize=10, fontweight="bold")
cnt = [sum(v["zone"] == z for v in visits) for z in zones]
med = [float(np.median([v["seconds"] for v in visits if v["zone"] == z])) if c else 0 for z, c in zip(zones, cnt)]
for z, c, m in zip(zones, cnt, med):
    zstats[z] = {"visits": c, "median_visit_s": m, "seen_s": float(sum(v["seconds"] for v in visits if v["zone"] == z))}
cols = [ZONE_COL.get(z, "#888") for z in zones]
axs[1].bar(range(len(zones)), cnt, color=cols)
axs[1].set_xticks(range(len(zones)))
axs[1].set_xticklabels([z.replace("_", "\n") for z in zones], fontsize=8)
axs[1].set_ylabel("visits", fontsize=9)
axs[1].set_title("B  Number of visits", loc="left", fontsize=10, fontweight="bold")
axs[2].bar(range(len(zones)), med, color=cols)
axs[2].set_xticks(range(len(zones)))
axs[2].set_xticklabels([z.replace("_", "\n") for z in zones], fontsize=8)
axs[2].set_ylabel("median stay (s)", fontsize=9)
axs[2].set_title("C  Typical stay", loc="left", fontsize=10, fontweight="bold")
for ax in axs:
    style(ax)
foot(fig, "A visit = consecutive seen frames in one zone (zone = mask centre inside the zone polygon). The animal paces across the zone edges, so many visits are short crossings, not basking.")
fig.savefig(os.path.join(a.out_dir, "4_zone_visits.png"), bbox_inches="tight")
plt.close(fig)
summary["zones"] = zstats
summary["direct_zone_changes"] = direct

# ---------- 5. path ----------
idx = np.nonzero(seen)[0]
px = np.array([pos[frames[i]][0] for i in idx])
py = np.array([pos[frames[i]][1] for i in idx])
pt = t[idx]
bg_files = sorted(f for f in os.listdir(a.frames) if f.endswith(".jpg"))
bg = cv2.cvtColor(cv2.imread(os.path.join(a.frames, bg_files[0])), cv2.COLOR_BGR2RGB)
fig, ax = plt.subplots(figsize=(11, 6.3), dpi=160)
ax.imshow(bg)
ax.imshow(np.full(bg.shape[:2], 0.45), cmap="gray", vmin=0, vmax=1, alpha=0.35)   # dim the photo so the line stands out
cm = plt.get_cmap("viridis")
pts = np.column_stack([px, py])
for k in range(len(pts) - 1):
    gap = pt[k + 1] - pt[k]
    c = cm(pt[k] / total_s)
    ax.plot(pts[k:k + 2, 0], pts[k:k + 2, 1], color=c, lw=2.2 if gap <= a.gap_s else 1,
            ls="-" if gap <= a.gap_s else ":", alpha=0.95)
far_idx = [i for i in range(n) if status[i] == "reassigned_far" and frames[i] in pos]
if far_idx:
    ax.scatter([pos[frames[i]][0] for i in far_idx], [pos[frames[i]][1] for i in far_idx], s=14, facecolors="none",
               edgecolors="#F0E442", linewidths=0.8, zorder=4, label="matched at long distance")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
ax.scatter(px[0], py[0], s=70, c="white", edgecolors="k", zorder=5)
ax.scatter(px[-1], py[-1], s=70, marker="s", c="white", edgecolors="k", zorder=5)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, total_s / 60))
cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("minutes into the video", fontsize=8)
# straightness: straight-line distance / path length, for each walk of at least min_path_bout_s
sts = []
for b in bouts:
    if b["state"] == "walking" and b["seconds"] >= a.min_path_bout_s:
        m = (t >= b["start_s"]) & (t < b["start_s"] + b["seconds"]) & seen
        ii = np.nonzero(m)[0]
        if len(ii) >= 3:
            q = np.array([pos[frames[k]][:2] for k in ii])
            path = np.hypot(*np.diff(q, axis=0).T).sum()
            if path > 0:
                sts.append(float(np.hypot(*(q[-1] - q[0])) / path))
overall = float(np.hypot(px[-1] - px[0], py[-1] - py[0]) / max(dist_total, 1e-9))
med_st = float(np.median(sts)) if sts else float("nan")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(f"Path of animal {a.animal} (seen frames). Median walk straightness {med_st:.2f} "
             f"({len(sts)} walks of {a.min_path_bout_s:g} s or more)", loc="left", fontsize=11, fontweight="bold")
foot(fig, "Straightness = straight-line distance / path length for one walk: 1 = straight line, near 0 = back and forth. Dotted = hidden gap. Circle = start, square = end.")
fig.savefig(os.path.join(a.out_dir, "5_path.png"), bbox_inches="tight")
plt.close(fig)
summary["straightness"] = {"median_per_walk": med_st, "walks_used": len(sts), "min_walk_s": a.min_path_bout_s,
                           "start_to_end_over_total_path": overall}

json.dump(summary, open(os.path.join(a.out_dir, "report_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
print("wrote figures and tables to", a.out_dir)
