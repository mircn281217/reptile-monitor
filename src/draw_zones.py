"""Click the corners of each zone on one frame and save them as zones.json.

usage: python src/draw_zones.py --image data/frames_8854/00001.jpg --out data/zones.json lamp_left lamp_right

For each zone name you get the picture. Left-click the corners in order, then press
Enter (or close nothing) to finish that zone. Right-click removes the last corner.
Coordinates are pixels: x goes right, y goes down.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("names", nargs="+", help="zone names, e.g. lamp_left lamp_right")
    args = ap.parse_args()

    img = Image.open(args.image)
    zones = {}
    for name in args.names:
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.imshow(img)
        for done_name, done in zones.items():
            xs, ys = zip(*(done + [done[0]]))
            ax.plot(xs, ys, "m-")
        ax.set_title(f"Zone '{name}': click the corners, then press Enter")
        clicks = plt.ginput(n=-1, timeout=0, mouse_add=1, mouse_pop=3, mouse_stop=None)
        plt.close(fig)
        if len(clicks) < 3:
            raise SystemExit(f"zone '{name}' needs at least 3 corners, got {len(clicks)}")
        zones[name] = [[round(x), round(y)] for x, y in clicks]
        print(name, zones[name])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(zones, indent=2))
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
