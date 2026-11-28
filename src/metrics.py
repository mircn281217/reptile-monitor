"""Turn tracks.csv into states, zone time, heat maps and a summary.

Reads:  a tracks.csv (frame, t_seconds, animal_id, cx, cy, ..., visible, position_status) and data/zones.json
        Only rows with position_status "measured" count as positions.
Writes: states.csv, summary.json, heatmaps/animal_<id>.png, debug_tracks.jpg  (into --out-dir)

Seen time and inferred time are always counted separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

INFERRED = " (inferred)"
HIDDEN = "hidden"


def read_tracks(path: Path) -> dict[str, dict]:
    """animal_id -> {"frames": [...], "points": (N, 2) array, NaN where not visible}"""
    by_animal: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_animal[row["animal_id"]].append(row)
    out = {}
    for animal_id, rows in by_animal.items():
        rows.sort(key=lambda r: int(r["frame"]))
        pts = np.full((len(rows), 2), np.nan)
        for i, r in enumerate(rows):
            # Files written before position_status existed hold measured rows only.
            measured = r.get("position_status", "measured") == "measured"
            if measured and r["visible"] == "1" and r["cx"] != "":
                pts[i] = (float(r["cx"]), float(r["cy"]))
        out[animal_id] = {"frames": [int(r["frame"]) for r in rows], "points": pts}
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def count_seconds(labels: list[str], dt: float) -> dict[str, float]:
    seconds: dict[str, float] = defaultdict(float)
    for label in labels:
        seconds[label] += dt
    return dict(seconds)


def split_zone_seconds(zone_labels: list[str], dt: float) -> dict:
    """Seen and inferred are separate buckets. Never added together."""
    seen: dict[str, float] = defaultdict(float)
    inferred: dict[str, float] = defaultdict(float)
    hidden = 0.0
    for label in zone_labels:
        if label == HIDDEN:
            hidden += dt
        elif label.endswith(INFERRED):
            inferred[label[: -len(INFERRED)]] += dt
        else:
            seen[label] += dt
    return {"seen": dict(seen), "inferred": dict(inferred), "hidden": hidden}


def draw_debug(frame, zones, tracks, path: Path) -> None:
    img = frame.copy()
    for name, poly in zones.items():
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(img, [pts], True, (255, 0, 255), 3)
        cv2.putText(img, name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2)
    colours = [(0, 255, 0), (255, 255, 0), (0, 165, 255), (255, 0, 0)]
    for k, (animal_id, t) in enumerate(tracks.items()):
        pts = t["points"]
        seen = pts[~np.isnan(pts).any(axis=1)].astype(np.int32)
        if len(seen) > 1:
            cv2.polylines(img, [seen], False, colours[k % 4], 2)
        if len(seen):
            cv2.putText(img, f"id {animal_id}", tuple(seen[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colours[k % 4], 2)
    cv2.imwrite(str(path), img)


def draw_heatmap(grid: np.ndarray, frame, path: Path) -> None:
    h, w = frame.shape[:2]
    norm = (255 * grid / max(grid.max(), 1)).astype(np.uint8)
    big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_NEAREST)
    colour = cv2.applyColorMap(big, cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(path), cv2.addWeighted(frame, 0.5, colour, 0.5, 0))


def main() -> int:
    ap = argparse.ArgumentParser(description="Turn tracks.csv into states, zone time, heat maps and a summary.")
    ap.add_argument("--tracks", required=True, type=Path)
    ap.add_argument("--zones", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--my-cv-dir", type=Path, default=Path(__file__).resolve().parent.parent / "cvlib",
                    help="folder holding zones.py, kinematics.py, ... (default: cvlib/ in this repo)")
    ap.add_argument("--frames", type=Path, help="frames folder, used for the drift check and drawings")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--walk-thresh", type=float, default=10.0, help="px/s at or above this is walking")
    ap.add_argument("--still-thresh", type=float, default=4.0, help="px/s below this is stationary")
    ap.add_argument("--min-run", type=int, default=3, help="shortest state run, in samples")
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--max-hidden-s", type=float, default=60.0)
    ap.add_argument("--min-step-px", type=float, default=3.0, help="steps smaller than this add no distance")
    ap.add_argument("--drift-tol-px", type=float, default=3.0)
    ap.add_argument("--heat-bins", type=int, nargs=2, default=[9, 16], metavar=("ROWS", "COLS"))
    args = ap.parse_args()

    sys.path.insert(0, str(args.my_cv_dir.expanduser()))
    from drift import estimate_shift, is_drifted
    from heatmap import make_heatmap
    from kinematics import classify_states, speeds
    from zones import label_frames

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "heatmaps").mkdir(exist_ok=True)
    zones = {k: [tuple(p) for p in v] for k, v in json.loads(args.zones.read_text()).items()}
    tracks = read_tracks(args.tracks)
    dt = 1.0 / args.fps

    frame0 = None
    drift_info = {"checked": False}
    if args.frames:
        names = sorted(p for p in args.frames.glob("*.jpg"))
        if names:
            frame0 = cv2.imread(str(names[0]))
            ref = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
            shifts = []
            for p in names[1:]:
                g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
                shifts.append(estimate_shift(ref, g))
            worst = max((float(np.hypot(*s)) for s in shifts), default=0.0)
            drift_info = {"checked": True, "frames_compared": len(shifts), "worst_shift_px": round(worst, 2),
                          "drifted": any(is_drifted(s, args.drift_tol_px) for s in shifts)}
            if drift_info["drifted"]:
                print(f"WARNING: camera may have moved (worst shift {worst:.1f} px). Zones may not line up.")

    summary = {"animals": {}}
    rows = []
    for animal_id, t in sorted(tracks.items()):
        pts = t["points"]
        sp = speeds(pts, args.fps, smooth=args.smooth)
        states = classify_states(sp, args.walk_thresh, args.still_thresh, args.min_run)
        states = [states[0]] + states if states else ["not_visible"]      # first frame has no step before it
        zone_labels = label_frames(pts, zones, args.fps, args.max_hidden_s)
        raw = speeds(pts, args.fps, smooth=1) / args.fps                    # pixels per step
        steps = raw[~np.isnan(raw)]
        distance = float(steps[steps >= args.min_step_px].sum())
        for i, frame in enumerate(t["frames"]):
            rows.append({"frame": frame, "t_seconds": round(i * dt, 3), "animal_id": animal_id,
                         "state": states[i], "zone": zone_labels[i],
                         "measured": zone_labels[i] != HIDDEN and not zone_labels[i].endswith(INFERRED)})
        grid = make_heatmap(pts, (1080, 1920), tuple(args.heat_bins))
        if frame0 is not None:
            draw_heatmap(grid, frame0, args.out_dir / "heatmaps" / f"animal_{animal_id}.png")
        summary["animals"][animal_id] = {
            "seconds_by_state": count_seconds(states, dt),
            "seconds_by_zone": split_zone_seconds(zone_labels, dt),
            "distance_px_estimate": round(distance, 1),
            "frames_visible": int((~np.isnan(pts).any(axis=1)).sum()),
            "frames_total": len(pts),
        }

    with open(args.out_dir / "states.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if frame0 is not None:
        draw_debug(frame0, zones, tracks, args.out_dir / "debug_tracks.jpg")

    summary["notes"] = [
        "Seen and inferred zone time are separate and are never added together.",
        f"Distance is at {args.fps:g} fps: sparse frames cut corners, so real paths are longer, "
        f"and steps under {args.min_step_px:g} px are ignored as tracking jitter.",
        "Zone labels use the centre point of each animal's mask.",
    ]
    summary["settings"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    summary["inputs"] = {"tracks_sha256": sha256(args.tracks), "zones_sha256": sha256(args.zones)}
    summary["drift"] = drift_info
    summary["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"tracks file: {args.tracks}")
    print(f"{'id':>3} {'walking':>8} {'still':>8} {'not_vis':>8} | zone seconds (seen / inferred) | hidden")
    for aid, a in summary["animals"].items():
        s, z = a["seconds_by_state"], a["seconds_by_zone"]
        zs = ", ".join(f"{k} {z['seen'].get(k, 0):g}/{z['inferred'].get(k, 0):g}"
                       for k in sorted(set(z["seen"]) | set(z["inferred"])))
        print(f"{aid:>3} {s.get('walking', 0):8g} {s.get('stationary', 0):8g} {s.get('not_visible', 0):8g} | {zs} | {z['hidden']:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
