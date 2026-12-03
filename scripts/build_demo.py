"""Build demo/index.html from real run outputs. Positions and times only: no video, no photos.

    python scripts/build_demo.py

Each run needs out/.../tracks.csv and out/metrics/.../states.csv + summary.json.
The page is one self-contained file. Open demo/index.html in a browser.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZONES = json.loads((ROOT / "data" / "zones.json").read_text()) if (ROOT / "data" / "zones.json").exists() else {}

RUNS = [
    dict(label="Tortoises, clip 1 (re-clicked run)", tracks="out/runs/track_test_r115/tracks.csv", metrics="out/metrics/track_test_r115",
         zones=True, level="warn", title="Usable with care.",
         text="Three tortoises, one fixed camera. A person re-clicked one animal three times. The hand-coded key used default labels for many movement seconds, so movement agreement is generous."),
    dict(label="Tortoises, clip 2 (untouched baseline)", tracks="out/clip2/tracks.csv", metrics="out/metrics/clip2",
         zones=True, level="bad", title="Known failure shown on purpose.",
         text="Animal 2 was lost after about 30 s when its mask overlapped another animal's. Nothing was re-clicked. The tool marks that time as not visible instead of guessing."),
    dict(label="Snake IMG_8886 (handheld)", tracks="out/snake1/tracks.csv", metrics="out/metrics/snake1",
         zones=False, level="bad", title="Not valid: the camera moved.",
         text="The drift check flagged a 90 px shift. The 'walking' seconds are camera shake, not movement. Shown so you can see what a failed check looks like."),
    dict(label="Snake IMG_8888 (handheld)", tracks="out/snake2/tracks.csv", metrics="out/metrics/snake2",
         zones=False, level="bad", title="Not valid: the camera moved.",
         text="The drift check flagged a camera shift, so states and distance here are not trustworthy."),
    dict(label="Snake IMG_8855, 30 to 60 s (steadier)", tracks="out/snake3/tracks.csv", metrics="out/metrics/snake3",
         zones=False, level="warn", title="Steady camera, mostly hidden animal.",
         text="Camera shift was small, but plants and a log hide most of the snake. The mask follows one visible patch, so the result describes that patch, not the whole animal."),
]

VALIDATION = [
    dict(clip="Tortoises, clip 1", what="Zone (3 animals, per second)", agree="93%", kappa="0.87"),
    dict(clip="Tortoises, clip 1", what="Walking vs still", agree="73%", kappa="0.50"),
    dict(clip="Tortoises, clip 2", what="Zone (untouched baseline)", agree="70%", kappa="0.53"),
    dict(clip="Tortoises, clip 2", what="State (untouched baseline)", agree="59%", kappa="0.30"),
    dict(clip="Snakes", what="No hand-coded key yet", agree="n/a", kappa="n/a"),
]


def load_run(spec):
    metrics = ROOT / spec["metrics"]
    summary = json.loads((metrics / "summary.json").read_text())
    tracks = {}
    for r in csv.DictReader(open(ROOT / spec["tracks"])):
        tracks[(int(r["frame"]), r["animal_id"])] = r
    animals = {}
    fps = summary["settings"]["fps"]
    for r in csv.DictReader(open(metrics / "states.csv")):
        a = r["animal_id"]
        tr = tracks.get((int(r["frame"]), a))
        seen = tr is not None and tr["visible"] == "1" and tr["cx"] != ""
        animals.setdefault(a, []).append(dict(
            t=float(r["t_seconds"]),
            x=round(float(tr["cx"]), 1) if seen else None,
            y=round(float(tr["cy"]), 1) if seen else None,
            state=r["state"], zone=r["zone"] or None, measured=r["measured"] == "True"))
    out = {}
    for a, frames in animals.items():
        s = summary["animals"][a]
        out[a] = dict(frames=frames, seconds_by_state=s["seconds_by_state"], seconds_by_zone=s["seconds_by_zone"],
                      hidden_s=s["seconds_by_zone"].get("hidden", 0), distance_px_estimate=s.get("distance_px_estimate"),
                      frames_visible=s["frames_visible"], frames_total=s["frames_total"])
    st = summary["settings"]
    return dict(label=spec["label"], fps=fps, zones=ZONES if spec["zones"] else {}, animals=out, drift=summary["drift"],
                settings={k: st[k] for k in ("fps", "walk_thresh", "still_thresh", "min_run", "smooth", "max_hidden_s", "min_step_px", "drift_tol_px")},
                verdict=dict(level=spec["level"], title=spec["title"], text=spec["text"]))


runs = [load_run(s) for s in RUNS]
data = dict(runs=runs, validation=VALIDATION)
html = (ROOT / "demo" / "template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
(ROOT / "demo" / "index.html").write_text(html)
print("wrote demo/index.html", round(len(html) / 1024), "KB,", len(runs), "runs")
