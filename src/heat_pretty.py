"""Smooth space-use heat map for slides. Same data as metrics.py, just drawn softly.
Only seen points are used (inferred time is not painted)."""
import argparse, csv
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", required=True)
ap.add_argument("--frame", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ids", nargs="*", help="animal ids to include (default all)")
ap.add_argument("--sigma", type=float, default=38.0)
a = ap.parse_args()

img = cv2.imread(a.frame)
h, w = img.shape[:2]
grid = np.zeros((h, w), np.float32)
n = 0
with open(a.tracks, newline="") as f:
    for r in csv.DictReader(f):
        if r["visible"] != "1" or r["cx"] == "":
            continue
        if a.ids and r["animal_id"] not in a.ids:
            continue
        x, y = int(float(r["cx"])), int(float(r["cy"]))
        if 0 <= x < w and 0 <= y < h:
            grid[y, x] += 1
            n += 1
grid = cv2.GaussianBlur(grid, (0, 0), a.sigma)
grid /= grid.max()
colour = cv2.applyColorMap((grid * 255).astype(np.uint8), cv2.COLORMAP_JET)
alpha = np.clip((grid - 0.03) / 0.25, 0, 1) * 0.65        # faint tails fade out, no hard squares
alpha = alpha[..., None]
out = (img * (1 - alpha) + colour * alpha).astype(np.uint8)
cv2.imwrite(a.out, out)
print("points used:", n, "->", a.out)
