"""Snake space-use figure: body-occupancy map, head trace, height histogram.

Reads the SAM 2 masks written by track.py (one PNG per frame, pixel value =
animal_id). Only frames where the animal was seen are used. Heights are pixels
above a floor line, not centimetres.

  python src/snake_plots.py --masks out/snake1/masks --frames data/frames_snake1 \
      --out-dir out/snake_plots/snake1 --fps 2 --stabilize --head 1470 430

Camera shake: --stabilize measures the shift of each frame against frame 1
(phase correlation) and moves the mask back by that shift. This fixes a
shaking camera that stays pointed at the same place. It does NOT fix a camera
that pans or zooms, and it does not undo leaves hiding the animal.
The head trace is only drawn if you give the head position on frame 1 (--head X Y).
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#D55E00"

ap = argparse.ArgumentParser()
ap.add_argument("--masks", required=True)
ap.add_argument("--frames", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--id", type=int, default=1, help="animal id in the mask PNGs")
ap.add_argument("--fps", type=float, required=True)
ap.add_argument("--min-area", type=int, default=300)
ap.add_argument("--stabilize", action="store_true")
ap.add_argument("--head", type=float, nargs=2, metavar=("X", "Y"), help="head position on the first frame")
ap.add_argument("--floor-y", type=float, help="pixel row counted as height 0 (default: lowest mask pixel seen)")
ap.add_argument("--band-px", type=int, default=40, help="height band size in pixels")
ap.add_argument("--sigma", type=float, default=10.0, help="smoothing of the occupancy map, pixels")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

mask_files = sorted(glob.glob(os.path.join(a.masks, "*.png")))
first = cv2.imread(sorted(glob.glob(os.path.join(a.frames, "*.jpg")))[0])
H, W = first.shape[:2]


def gray_small(path):
    g = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
    return np.float32(cv2.resize(g, (W // 3, H // 3)))


shifts = {}
ref = gray_small(sorted(glob.glob(os.path.join(a.frames, "*.jpg")))[0]) if a.stabilize else None
window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F) if a.stabilize else None

frames = []  # (frame_number, binary mask after stabilising)
for mf in mask_files:
    num = int(os.path.splitext(os.path.basename(mf))[0])
    m = (cv2.imread(mf, cv2.IMREAD_UNCHANGED) == a.id).astype(np.uint8)
    if m.sum() < a.min_area:
        continue  # not seen
    dx = dy = 0.0
    if a.stabilize:
        jpg = os.path.join(a.frames, f"{num:05d}.jpg")
        (sx, sy), _ = cv2.phaseCorrelate(ref, gray_small(jpg), window)
        dx, dy = sx * 3, sy * 3
        move = np.float32([[1, 0, -dx], [0, 1, -dy]])
        m = cv2.warpAffine(m, move, (W, H), flags=cv2.INTER_NEAREST)
    shifts[num] = (round(float(dx), 1), round(float(dy), 1))
    frames.append((num, m))
if not frames:
    raise SystemExit("no frames where the animal was seen")

dt = 1.0 / a.fps
n_seen = len(frames)

# 1. body occupancy: share of seen frames in which each pixel is covered by the body
occ = np.mean([m for _, m in frames], axis=0).astype(np.float32)
occ_s = cv2.GaussianBlur(occ, (0, 0), a.sigma)
occ_s = occ_s / occ_s.max()

# 2. head trace: the two ends of the body along its long axis; follow the one nearest the last head
head_trace = []
if a.head:
    last = np.array(a.head, dtype=float)
    for num, m in frames:
        ys, xs = np.nonzero(m)
        pts = np.column_stack([xs, ys]).astype(float)
        centre = pts.mean(axis=0)
        u, s, vt = np.linalg.svd(pts - centre, full_matrices=False)
        axis = vt[0]
        proj = (pts - centre) @ axis
        cut = 0.03 * (proj.max() - proj.min())
        end_a = pts[proj >= proj.max() - cut].mean(axis=0)
        end_b = pts[proj <= proj.min() + cut].mean(axis=0)
        head = end_a if np.linalg.norm(end_a - last) <= np.linalg.norm(end_b - last) else end_b
        head_trace.append((num, float(head[0]), float(head[1])))
        last = head

# 3. height: pixels above the floor line, body-weighted, each seen frame worth 1/fps seconds
lowest = max(np.nonzero(m)[0].max() for _, m in frames)
floor_y = a.floor_y if a.floor_y is not None else float(lowest)
max_h = int(np.ceil(floor_y - min(np.nonzero(m)[0].min() for _, m in frames)))
edges = np.arange(0, max_h + a.band_px, a.band_px)
seconds = np.zeros(len(edges) - 1)
centroid_h = []
for num, m in frames:
    ys = np.nonzero(m)[0]
    h = floor_y - ys
    counts, _ = np.histogram(h, bins=edges)
    seconds += counts / counts.sum() * dt
    centroid_h.append((num, float(h.mean())))

with open(os.path.join(a.out_dir, "height_bands.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["height_from_px", "height_to_px", "body_weighted_seconds", "share"])
    for lo, hi, s in zip(edges[:-1], edges[1:], seconds):
        w.writerow([int(lo), int(hi), round(float(s), 3), round(float(s / seconds.sum()), 4)])

# figure
fig = plt.figure(figsize=(14, 5.4), dpi=170)
gs = fig.add_gridspec(1, 3, width_ratios=[3.6, 1.2, 1.5], wspace=0.38)
ax1 = fig.add_subplot(gs[0])
ax1.imshow(cv2.cvtColor(first, cv2.COLOR_BGR2RGB))
ov = np.ma.masked_less(occ_s, 0.04)
im = ax1.imshow(ov, cmap="magma", alpha=0.72, vmin=0, vmax=1)
if head_trace:
    hx = [p[1] for p in head_trace]
    hy = [p[2] for p in head_trace]
    ax1.plot(hx, hy, "-", color="white", lw=2.6, alpha=0.9)
    ax1.plot(hx, hy, "-", color=OKABE_ORANGE, lw=1.4)
    ax1.plot(hx[0], hy[0], "o", ms=7, mfc="white", mec=OKABE_ORANGE, mew=1.6)
    ax1.plot(hx[-1], hy[-1], "s", ms=7, mfc="white", mec=OKABE_ORANGE, mew=1.6)
ax1.axhline(floor_y, color="white", lw=1, ls=":")
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_title("A  Body occupancy" + (" and head trace" if head_trace else ""), loc="left", fontsize=11, fontweight="bold")
cb = fig.colorbar(im, ax=ax1, orientation="horizontal", fraction=0.045, pad=0.03)
cb.set_label("relative time covered by the body", fontsize=8)

ax2 = fig.add_subplot(gs[1])
mids = (edges[:-1] + edges[1:]) / 2
ax2.barh(mids, seconds, height=a.band_px * 0.9, color=OKABE_BLUE)
ax2.set_ylim(0, edges[-1])
ax2.set_xlabel("seconds (body-weighted)", fontsize=9)
ax2.set_ylabel("height above floor line (px)", fontsize=9)
ax2.set_title("B  Height use", loc="left", fontsize=11, fontweight="bold")
ax2.spines[["top", "right"]].set_visible(False)

ax3 = fig.add_subplot(gs[2])
tt = [(n - 1) / a.fps for n, _ in centroid_h]
ax3.plot(tt, [h for _, h in centroid_h], color=OKABE_BLUE, lw=1.6)
ax3.set_xlabel("time (s)", fontsize=9)
ax3.set_ylabel("mean body height (px)", fontsize=9)
ax3.set_ylim(0, edges[-1])
ax3.set_title("C  Height over time", loc="left", fontsize=11, fontweight="bold")
ax3.spines[["top", "right"]].set_visible(False)

shift_vals = np.array([np.hypot(*v) for v in shifts.values()])
note = (f"{n_seen} seen frames at {a.fps:g} fps. Heights are pixels above the dotted floor line, not cm. "
        + ("Camera shake corrected by translation (max shift %.0f px). " % shift_vals.max() if a.stabilize
           else "No camera correction. ")
        + ("Head = body end nearest the last head position, started from a hand-given point; check it by eye." if head_trace else ""))
fig.text(0.01, 0.01, note, fontsize=7.5, color="#444")
fig.savefig(os.path.join(a.out_dir, "snake_space_use.png"), bbox_inches="tight")

summary = {
    "seen_frames": n_seen, "fps": a.fps, "floor_y_px": floor_y, "band_px": a.band_px,
    "stabilize": a.stabilize, "max_shift_px": float(shift_vals.max()) if a.stabilize else None,
    "head_given": list(a.head) if a.head else None,
    "mean_height_px": float(np.mean([h for _, h in centroid_h])),
    "share_in_upper_half": float(seconds[len(seconds) // 2:].sum() / seconds.sum()),
}
json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
