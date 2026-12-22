#!/usr/bin/env python3
"""Recruiting demo for Reptile Monitor. Two modes, one script.

  python scripts/make_recruiting_video.py --mode public --out out/recruiting/reptile_monitor_recruiting_public.mp4
  python scripts/make_recruiting_video.py --mode private --out out/recruiting/reptile_monitor_recruiting_private_with_footage.mp4

Public frames are drawn graphics on a flat light background. They do not include
zoo frames, crops, masks or silhouettes. Private may show the live tracker
from scripts/make_live_video.py, and every frame is stamped
"PRIVATE - do not share".

Every number is read from out/long, out/spotcheck2 or out/progress
(plus the snake plot tables the snake scene is asked to redraw).
Nothing is trained and no measured file is edited.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_live_video as live

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1920, 1080, 30
BG = (244, 246, 249)
INK = (23, 32, 48)
MUTED = (84, 96, 114)
CARD = (255, 255, 255)
LINE = (206, 214, 224)
WHITE = (255, 255, 255)

# Scene lengths in seconds. 4+6+10+16+10+12+10+8+4 = 80.
SCENE_PLAN = (
    ("title", 4),
    ("problem", 6),
    ("pipeline", 10),
    ("tracker", 16),
    ("alerts", 10),
    ("snake", 12),
    ("check", 10),
    ("limits", 8),
    ("end", 4),
)

# The only sentence that uses these words. The limits scene says they are not detected.
NOT_DETECTED = "Mating, biting and fighting are not detected yet."

ALERT_LABEL = {
    "long_rest": "long rest",
    "out_of_view": "out of view",
    "close_contact": "close contact",
}


def fmt_num(v):
    """Show a value read from a file. Whole numbers stay whole; others keep one decimal."""
    v = float(v)
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v)):,}"
    return f"{v:,.1f}"


def fps_phrase(fps):
    fps = float(fps)
    n = int(fps) if fps == int(fps) else fps
    unit = "frame" if n == 1 else "frames"
    return f"{n} {unit} per second"


def repo_name():
    url = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=ROOT, text=True
    ).strip()
    name = url.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    if not name:
        sys.exit("Could not read the GitHub repo name from origin.")
    return name


def human_confirmed_still_s(text):
    """The figure in out/progress/PROGRESS_SUMMARY.md, not a typed constant."""
    m = re.search(r'human-confirmed still"\s*\(([\d,]+)\s*s', text)
    if not m:
        sys.exit(
            "Could not find the human-confirmed still time in out/progress/PROGRESS_SUMMARY.md. "
            "Stopping rather than typing a number."
        )
    return int(m.group(1).replace(",", ""))


def verify_confirmed(stated):
    """The progress note and the track rows have to agree. If they do not, stop."""
    path = ROOT / "out/id2_check/human_confirmed.json"
    if not path.exists():
        sys.exit(f"Missing {path}. The private tracker needs it, so I am stopping.")
    meta = json.loads(path.read_text())["2"]
    lo, hi = float(meta["from_s"]), float(meta["to_s"])
    n = 0
    with open(ROOT / "out/long/all_tracks.csv") as f:
        for r in csv.DictReader(f):
            if r["animal_id"] != "2":
                continue
            t = float(r["t_seconds"])
            measured = r["position_status"] == "measured" and r["visible"] == "1" and r["cx"]
            if lo <= t <= hi and not measured:
                n += 1
    if n != stated:
        sys.exit(
            f"out/progress/PROGRESS_SUMMARY.md says human-confirmed still {stated} s, "
            f"but the unmeasured frames in out/id2_check/human_confirmed.json count {n}. "
            "Stopping rather than showing one of them."
        )


def load_sources():
    def need(path):
        path = ROOT / path
        if not path.exists():
            sys.exit(f"Missing source file {path}. Stopping rather than guessing a number.")
        return path

    summary = json.loads(need("out/long/summary.json").read_text())
    report = json.loads(need("out/long/report/report_summary.json").read_text())
    zones_raw = json.loads(need("data/zones.json").read_text())
    zones = zones_raw.get("zones", zones_raw) if isinstance(zones_raw, dict) else {}
    alerts = list(csv.DictReader(need("out/long/alerts.csv").open()))
    scores = list(csv.DictReader(need("out/spotcheck2/spotcheck_scores.csv").open()))
    progress = need("out/progress/PROGRESS_SUMMARY.md").read_text()
    confirmed = human_confirmed_still_s(progress)
    verify_confirmed(confirmed)

    n = int(summary["animals"]["1"]["frames_total"])
    walk = {a: [0] * (n + 1) for a in summary["animals"]}
    still = {a: [0] * (n + 1) for a in summary["animals"]}
    zone_seen = {a: {z: [0] * (n + 1) for z in ("lamp_left", "lamp_right", "outside")} for a in summary["animals"]}
    state_at = {a: [""] * (n + 1) for a in summary["animals"]}
    zone_at = {a: [""] * (n + 1) for a in summary["animals"]}
    status_at = {a: [""] * (n + 1) for a in summary["animals"]}
    measured_pts = {a: [] for a in summary["animals"]}

    with need("out/long/states.csv").open() as f:
        for r in csv.DictReader(f):
            a = r["animal_id"]
            frame = int(r["frame"])
            if a not in state_at or frame > n:
                continue
            state_at[a][frame] = r["state"]
            zone_at[a][frame] = r["zone"]
            if r["state"] == "walking":
                walk[a][frame] = 1
            elif r["state"] == "stationary":
                still[a][frame] = 1
            if r["measured"] == "True" and r["zone"] in zone_seen[a]:
                zone_seen[a][r["zone"]][frame] = 1
    for a in walk:
        for i in range(1, n + 1):
            walk[a][i] += walk[a][i - 1]
            still[a][i] += still[a][i - 1]
            for z in zone_seen[a]:
                zone_seen[a][z][i] += zone_seen[a][z][i - 1]

    with need("out/long/all_tracks.csv").open() as f:
        for r in csv.DictReader(f):
            a = r["animal_id"]
            frame = int(r["frame"])
            if a not in status_at or frame > n:
                continue
            status_at[a][frame] = r["position_status"]
            if r["position_status"] == "measured" and r["visible"] == "1" and r["cx"]:
                measured_pts[a].append((frame, float(r["cx"]), float(r["cy"])))

    height_path = need("out/snake_plots/snake1/height_bands.csv")
    height = list(csv.DictReader(height_path.open()))
    snake_summary = json.loads(need("out/snake_plots/snake1/summary.json").read_text())
    occupancy = body_grid(need("out/snake1/masks"))

    box_row = next(r for r in scores if r["what"] == "random: box on walker")
    if box_row["agree"] != "21" or box_row["n"] != "23":
        sys.exit(
            "out/spotcheck2/spotcheck_scores.csv does not say 21 of 23 for "
            f"'random: box on walker' (it says {box_row['agree']} of {box_row['n']}). Stopping."
        )

    return {
        "summary": summary,
        "report": report,
        "zones": zones,
        "alerts": alerts,
        "scores": scores,
        "confirmed_s": confirmed,
        "n": n,
        "walk": walk,
        "still": still,
        "zone_seen": zone_seen,
        "state_at": state_at,
        "zone_at": zone_at,
        "status_at": status_at,
        "measured_pts": measured_pts,
        "height": height,
        "snake_summary": snake_summary,
        "occupancy": occupancy,
        "repo": repo_name(),
    }


def body_grid(mask_dir, gw=32, gh=20, animal_id=1, min_area=300):
    """Coarse colour-grid occupancy from mask ids. Does not read any footage frame."""
    files = sorted(mask_dir.glob("*.png"))
    if not files:
        sys.exit(f"No masks in {mask_dir}. Stopping rather than pasting a snake plot that contains footage.")
    acc = np.zeros((gh, gw), dtype=np.float64)
    used = 0
    for path in files:
        arr = np.asarray(Image.open(path))
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.shape != (1080, 1920):
            sys.exit(f"Unexpected mask size {arr.shape} in {path}.")
        sel = arr == animal_id
        if int(sel.sum()) < min_area:
            continue
        small = sel.reshape(gh, 1080 // gh, gw, 1920 // gw).mean(axis=(1, 3))
        acc += small
        used += 1
    if used == 0:
        sys.exit(f"No seen snake masks in {mask_dir}.")
    return acc / used


def fonts():
    return {
        "hero": live.find_font(78, True),
        "title": live.find_font(52, True),
        "h": live.find_font(36, True),
        "m": live.find_font(28),
        "b": live.find_font(28, True),
        "s": live.find_font(22),
        "xs": live.find_font(18),
        "big": live.find_font(64, True),
    }


def canvas():
    return Image.new("RGB", (W, H), BG)


def stamp(im, mode):
    if mode != "private":
        return im
    d = ImageDraw.Draw(im)
    label = "PRIVATE - do not share"
    font = live.find_font(26, True)
    # Fixed top-right chip so it covers the live-panel title instead of cutting through it.
    x0, y0, x1, y1 = 1452, 10, 1824, 58
    d.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(255, 226, 226))
    tw = d.textlength(label, font=font)
    d.text((x0 + (x1 - x0 - tw) / 2, y0 + 8), label, font=font, fill=(150, 28, 28))
    return im


def source_line(d, text, font):
    d.text((56, H - 42), text, font=font, fill=MUTED)


def center(d, text, y, font, fill):
    tw = d.textlength(text, font=font)
    d.text(((W - tw) / 2, y), text, font=font, fill=fill)


def paint_title(src, fnt):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 12], fill=live.ID_COLOR[1])
    center(d, "Reptile Monitor", 360, fnt["hero"], INK)
    center(
        d,
        "Measure how reptiles use their space, with pretrained AI and a human check.",
        480,
        fnt["h"],
        MUTED,
    )
    return im


def paint_problem(src, fnt):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((72, 180), "The problem", font=fnt["title"], fill=INK)
    d.text((72, 320), "Hand-scoring video is slow.", font=fnt["h"], fill=INK)
    d.text((72, 400), "It only samples part of the day.", font=fnt["h"], fill=INK)
    d.text(
        (72, 540),
        "This project measures a whole fixed-camera clip, then a person checks the result.",
        font=fnt["m"],
        fill=MUTED,
    )
    return im


def paint_pipeline_rows(fnt, t, dur):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((64, 80), "How it works", font=fnt["title"], fill=INK)
    d.rounded_rectangle([1500, 88, 1760, 146], radius=20, fill=(226, 244, 232))
    d.text((1530, 100), "no training", font=fnt["b"], fill=(20, 110, 70))
    steps = [
        "Fixed-camera video",
        "Grounding DINO finds the animals",
        "I confirm who is who",
        "SAM 2 follows them",
        "tracks.csv",
        "My Python measures, graphs and alerts",
    ]
    lit = min(1.0, max(0.0, t / dur)) * len(steps)
    y = 240
    for i, label in enumerate(steps):
        on = lit > i
        fill = WHITE if on else (232, 236, 242)
        outline = live.ID_COLOR[1] if on else LINE
        d.rounded_rectangle([200, y, 1680, y + 100], radius=16, fill=fill, outline=outline, width=4)
        d.ellipse([228, y + 30, 268, y + 70], fill=live.ID_COLOR[1] if on else LINE)
        d.text((236, y + 32), str(i + 1), font=fnt["b"], fill=WHITE if on else MUTED)
        d.text((300, y + 30), label, font=fnt["h"], fill=INK if on else MUTED)
        if i < len(steps) - 1 and on:
            d.polygon([(1640, y + 100), (1624, y + 112), (1656, y + 112)], fill=live.ID_COLOR[3])
        y += 118
    return im


def class_at(src, animal, frame):
    track = {"position_status": src["status_at"][animal][frame]} if src["status_at"][animal][frame] else None
    state = {"state": src["state_at"][animal][frame]}
    return live.classify_row(track, state)


def paint_tracker_layout(src, fnt, frame):
    im = canvas()
    d = ImageDraw.Draw(im)
    n = src["n"]
    animals = [a for a in ("1", "2", "3") if a in src["summary"]["animals"]]
    total_s = n / float(src["summary"]["settings"]["fps"])
    d.text((40, 24), "Three tortoises", font=fnt["title"], fill=INK)
    d.text((520, 44), f"{live.mmss(frame - 1)}  /  {live.mmss(total_s)}", font=fnt["h"], fill=MUTED)
    d.text((1080, 48), "measured counters fill in", font=fnt["s"], fill=MUTED)

    mx0, my0, mx1, my1 = 36, 120, 1088, 690
    d.rounded_rectangle([mx0, my0, mx1, my1], radius=12, fill=WHITE, outline=LINE, width=2)
    scale = (mx1 - mx0 - 28) / 1920
    ox, oy = mx0 + 14, my0 + 12

    def xy(x, y):
        return ox + x * scale, oy + y * scale

    heat = np.zeros((14, 24), dtype=np.float64)
    for a in animals:
        for fr, x, y in src["measured_pts"][a]:
            if fr > frame:
                break
            heat[min(13, int(y / 1080 * 14)), min(23, int(x / 1920 * 24))] += 1
    peak = float(heat.max()) or 1.0
    cw, ch = (1920 * scale) / 24, (1080 * scale) / 14
    for iy in range(14):
        for ix in range(24):
            if heat[iy, ix] <= 0:
                continue
            u = heat[iy, ix] / peak
            col = (int(226 * (1 - u) + 0 * u), int(238 * (1 - u) + 114 * u), int(246 * (1 - u) + 178 * u))
            d.rectangle([ox + ix * cw, oy + iy * ch, ox + (ix + 1) * cw, oy + (iy + 1) * ch], fill=col)
    for name, poly in src["zones"].items():
        pts = [xy(x, y) for x, y in poly]
        d.line(pts + [pts[0]], fill=live.ZONE_COLOR.get(name, INK), width=3)
        d.text((pts[0][0] + 4, pts[0][1] + 4), name.replace("_", " "), font=fnt["xs"], fill=INK)
    for a in animals:
        col = live.ID_COLOR[int(a)]
        recent = [xy(x, y) for fr, x, y in src["measured_pts"][a] if frame - 90 <= fr <= frame]
        if len(recent) >= 2:
            d.line(recent, fill=col, width=4)
        if recent:
            x, y = recent[-1]
            d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=col, outline=WHITE)

    # Right column: one card per animal, measured numbers only.
    y = 120
    for a in animals:
        d.rounded_rectangle([1112, y, 1880, y + 168], radius=12, fill=WHITE, outline=LINE, width=2)
        d.rectangle([1112, y + 14, 1122, y + 154], fill=live.ID_COLOR[int(a)])
        d.text((1140, y + 12), f"Animal {a}   measured", font=fnt["h"], fill=INK)
        d.text(
            (1140, y + 64),
            f"walking {src['walk'][a][frame]:,} s",
            font=fnt["m"],
            fill=INK,
        )
        d.text((1500, y + 64), f"still {src['still'][a][frame]:,} s", font=fnt["m"], fill=INK)
        zone = src["zone_at"][a][frame] if src["state_at"][a][frame] in ("walking", "stationary") else "—"
        d.text((1140, y + 112), f"zone  {zone.replace('_', ' ')}", font=fnt["s"], fill=MUTED)
        y += 180

    # Separate strip: human-confirmed is not part of the still counter above.
    d.rounded_rectangle([1112, 670, 1880, 748], radius=12, fill=(232, 246, 238), outline=(40, 150, 90), width=3)
    d.text((1132, 682), "Animal 2   human-confirmed still", font=fnt["s"], fill=(20, 110, 70))
    d.text((1132, 708), f"{src['confirmed_s']:,} s   full run, not measured", font=fnt["h"], fill=(20, 90, 60))

    # Timeline under the map.
    buckets = 220
    sx0, sx1 = 120, 1088
    bw = (sx1 - sx0) / buckets
    for row, a in enumerate(animals):
        ry = 710 + row * 28
        # 710 collides with the map bottom at 690. Use 768.
        ry = 768 + row * 30
        d.text((40, ry), f"A{a}", font=fnt["xs"], fill=live.ID_COLOR[int(a)])
        d.rectangle([sx0, ry, sx1, ry + 22], fill=(226, 231, 238))
        last_b = int((frame / n) * buckets)
        for b in range(min(buckets, last_b)):
            f = min(n, 1 + int((b + 0.5) / buckets * n))
            if f > frame:
                break
            c = class_at(src, a, f)
            d.rectangle([sx0 + b * bw, ry, sx0 + (b + 1) * bw + 0.5, ry + 22], fill=live.STATE_COLOR.get(c, LINE))
    d.text((40, 862), "walking", font=fnt["xs"], fill=live.STATE_COLOR["walking"])
    d.text((160, 862), "still", font=fnt["xs"], fill=live.STATE_COLOR["stationary"])
    d.text((250, 862), "matched far", font=fnt["xs"], fill=live.STATE_COLOR["matched_far"])
    d.text((420, 862), "inferred", font=fnt["xs"], fill=live.STATE_COLOR["inferred"])
    d.text((560, 862), "not seen", font=fnt["xs"], fill=MUTED)

    a3 = src["summary"]["animals"]["3"]
    dist = a3["distance_px_estimate"]
    speed = src["report"]["speed_px_per_s"]["median"]
    d.text(
        (40, 900),
        f"Animal 3 full run:  {fmt_num(dist)} px    median speed {speed:.2f} px/s",
        font=fnt["m"],
        fill=INK,
    )
    far = src["summary"]["reassigned_far"]["by_animal"].get("3", 0)
    d.text(
        (40, 944),
        f"Animal 3 matched far {fmt_num(far)} s  (not a measured sighting, not in the still or walking totals)",
        font=fnt["s"],
        fill=MUTED,
    )
    source_line(
        d,
        "sources: out/long/states.csv (walking, still, zone) · out/long/summary.json (distance, matched far) · "
        "out/long/report/report_summary.json (speed) · out/progress/PROGRESS_SUMMARY.md (human-confirmed)",
        fnt["xs"],
    )
    return im


def paint_alerts(src, fnt, t, dur):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((56, 36), "Alerts", font=fnt["title"], fill=INK)
    d.text((280, 56), "simple rules, not behaviour calls", font=fnt["h"], fill=(140, 90, 0))
    counts = Counter(r["kind"] for r in src["alerts"])
    x = 56
    for kind in ("long_rest", "out_of_view", "close_contact"):
        label = ALERT_LABEL.get(kind, kind)
        d.rounded_rectangle([x, 140, x + 560, 280], radius=14, fill=WHITE, outline=LINE, width=2)
        d.text((x + 24, 160), label, font=fnt["h"], fill=INK)
        d.text((x + 24, 210), f"{counts[kind]}", font=fnt["big"], fill=live.ID_COLOR[3])
        x += 600
    rows = src["alerts"]
    shown = max(1, int(len(rows) * min(1.0, (t + 0.05) / dur)))
    y = 320
    d.text((56, y), "From the alert table, in order", font=fnt["s"], fill=MUTED)
    y += 40
    start = max(0, shown - 6)
    for r in rows[start:shown]:
        kind = ALERT_LABEL.get(r["kind"], r["kind"])
        d.text((56, y), f"{r['t_s']} s", font=fnt["b"], fill=live.ID_COLOR[1])
        d.text((220, y), kind, font=fnt["b"], fill=INK)
        d.text((520, y), r["detail"], font=fnt["s"], fill=MUTED)
        y += 44
    source_line(d, "source: out/long/alerts.csv", fnt["xs"])
    return im


def paint_snake(src, fnt):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((48, 28), "Snake clips", font=fnt["title"], fill=INK)
    d.rounded_rectangle([520, 40, 1040, 96], radius=16, fill=(255, 236, 214))
    d.text((544, 52), "early test, not validated", font=fnt["h"], fill=(140, 70, 0))
    grid = src["occupancy"]
    gh, gw = grid.shape
    x0, y0, x1, y1 = 48, 160, 1000, 860
    d.rounded_rectangle([x0 - 8, y0 - 8, x1 + 8, y1 + 8], radius=12, fill=WHITE, outline=LINE)
    peak = float(grid.max()) or 1
    cw = (x1 - x0) / gw
    ch = (y1 - y0) / gh
    for j in range(gh):
        for i in range(gw):
            u = float(grid[j, i]) / peak
            if u < 0.04:
                col = (236, 240, 244)
            else:
                col = (int(255 * (1 - u) + 180 * u), int(244 * (1 - u) + 60 * u), int(230 * (1 - u)))
            d.rectangle([x0 + i * cw, y0 + j * ch, x0 + (i + 1) * cw - 1, y0 + (j + 1) * ch - 1], fill=col)
    d.text((48, 880), "Body occupancy, redrawn as a colour grid. No footage underneath.", font=fnt["s"], fill=MUTED)

    # Height histogram from the csv. Bar length is body_weighted_seconds.
    bars = src["height"]
    seconds = [float(r["body_weighted_seconds"]) for r in bars]
    hi = max(seconds) or 1
    bx0, by0 = 1080, 180
    d.text((bx0, 130), "Height above the floor line", font=fnt["h"], fill=INK)
    max_bar = 480
    for i, r in enumerate(bars):
        sec = float(r["body_weighted_seconds"])
        y = by0 + i * 48
        d.text((bx0, y), f"{r['height_from_px']}–{r['height_to_px']} px", font=fnt["xs"], fill=MUTED)
        d.rectangle([bx0 + 160, y, bx0 + 160 + max_bar * sec / hi, y + 28], fill=live.ID_COLOR[1])
        d.text((bx0 + 170 + max_bar * sec / hi, y), f"{r['body_weighted_seconds']} s", font=fnt["xs"], fill=INK)
    seen = src["snake_summary"]["seen_frames"]
    fps = src["snake_summary"]["fps"]
    d.text(
        (48, 930),
        f"Snake 1: {seen} seen frames at {fmt_num(fps)} fps. "
        "No hand-coded key. Handheld camera. Shake correction is only in the saved plots, not in this grid.",
        font=fnt["s"],
        fill=INK,
    )
    source_line(
        d,
        "sources: out/snake_plots/snake1/height_bands.csv · out/snake_plots/snake1/summary.json · "
        "occupancy grid from out/snake1/masks (no footage)",
        fnt["xs"],
    )
    return im


def score_row(src, what):
    for r in src["scores"]:
        if r["what"] == what:
            return r
    sys.exit(f"spotcheck_scores.csv has no row {what!r}. Stopping.")


def paint_check(src, fnt):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((56, 36), "Checked against a person", font=fnt["title"], fill=INK)
    box = score_row(src, "random: box on walker")
    zone = score_row(src, "random: zone, tool-seen frames only")
    move = score_row(src, "random: movement, tool-seen only")
    d.text((56, 140), "Box on the walker", font=fnt["h"], fill=MUTED)
    d.text((56, 190), f"{box['agree']}  /  {box['n']}", font=fnt["hero"], fill=INK)
    d.text(
        (56, 300),
        f"{box['percent']}%     95% range {box['range_low']}–{box['range_high']}",
        font=fnt["h"],
        fill=INK,
    )
    y = 390
    for title, row in (("Zone, when the tool had a measured position", zone), ("Movement, when the tool had a measured position", move)):
        d.rounded_rectangle([56, y, 1860, y + 150], radius=14, fill=WHITE, outline=LINE, width=2)
        d.text((80, y + 16), title, font=fnt["m"], fill=MUTED)
        d.text((80, y + 64), f"{row['agree']} / {row['n']}", font=fnt["title"], fill=INK)
        d.text(
            (520, y + 78),
            f"{row['percent']}%     95% range {row['range_low']}–{row['range_high']}",
            font=fnt["h"],
            fill=INK,
        )
        y += 170
    d.text((56, 760), "The sample is small. This says the boxes look right, not a tight accuracy number.", font=fnt["h"], fill=INK)
    far = score_row(src, "far: zone")
    d.text(
        (56, 830),
        f"Matched-far zone agreement is {far['agree']} / {far['n']} because those rows are never given a zone. That is by design.",
        font=fnt["s"],
        fill=MUTED,
    )
    source_line(d, "source: out/spotcheck2/spotcheck_scores.csv", fnt["xs"])
    return im


def paint_limits(src, fnt):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((64, 80), "Limits, and what is next", font=fnt["title"], fill=INK)
    fps = fps_phrase(src["summary"]["settings"]["fps"])
    n_animals = len(src["summary"]["animals"])
    lines = [
        "Distance is in pixels, not cm.",
        f"The long run is sampled at {fps}.",
        f"{n_animals} animals on one camera.",
        NOT_DETECTED,
        "Next: more clips, and a toad respiration rate test.",
    ]
    y = 220
    for line in lines:
        d.text((64, y), line, font=fnt["h"], fill=INK)
        y += 90
    source_line(d, "sources: out/long/summary.json (frame rate, animal count, pixel distances)", fnt["xs"])
    return im


def paint_end(src, fnt):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 12], fill=live.ID_COLOR[1])
    center(d, "Zoë Yu", 300, fnt["hero"], INK)
    center(d, "University of Michigan", 430, fnt["h"], INK)
    center(d, "V1 Michigan project studio", 500, fnt["h"], MUTED)
    center(d, src["repo"], 640, fnt["title"], live.ID_COLOR[1])
    return im


def static_copy():
    """Words baked into the scenes, for the test that keeps mating/biting/fighting on the limits slide."""
    return {
        "title": "Reptile Monitor. Measure how reptiles use their space, with pretrained AI and a human check.",
        "problem": "Hand-scoring video is slow. It only samples part of the day.",
        "pipeline": "Fixed-camera video. Grounding DINO finds the animals. I confirm who is who. "
                    "SAM 2 follows them. tracks.csv. My Python measures, graphs and alerts. no training.",
        "alerts": "simple rules, not behaviour calls",
        "snake": "early test, not validated. No hand-coded key. Handheld camera. "
                 "Shake correction is only in the saved plots.",
        "check": "The sample is small. Checked against a person. Box on the walker.",
        "limits": NOT_DETECTED + " Distance is in pixels, not cm. Next: more clips, and a toad respiration rate test.",
        "end": "Zoë Yu. University of Michigan. V1 Michigan project studio.",
    }


def prepare_private_live(src):
    """Render the full run with the existing live-tracker script, then keep 480 frames of it."""
    out_dir = ROOT / "out/recruiting"
    out_dir.mkdir(parents=True, exist_ok=True)
    live_path = out_dir / "_private_live_full.mp4"
    n = src["n"]
    cmd = [
        sys.executable, str(ROOT / "scripts/make_live_video.py"),
        "--long-dir", str(ROOT / "out/long"),
        "--frames-root", str(ROOT / "data/long"),
        "--animal", "3",
        "--seconds", str(n),
        "--fps", "30",
        "--theme", "light",
        "--hold-ids", "2",
        "--confirmed", str(ROOT / "out/id2_check/human_confirmed.json"),
        "--zones", str(ROOT / "data/zones.json"),
        "--out", str(live_path),
    ]
    frames_dir = out_dir / "_private_live_frames"
    want = SCENE_PLAN[3][1] * FPS
    ready = sorted(frames_dir.glob("*.jpg")) if frames_dir.exists() else []
    if len(ready) >= want:
        print(f"reusing {len(ready)} frames from {frames_dir}", flush=True)
        return ready[:want]
    print("rendering private live tracker with scripts/make_live_video.py", flush=True)
    subprocess.check_call(cmd, cwd=ROOT)
    import cv2
    cap = cv2.VideoCapture(str(live_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < n - 2:
        sys.exit(f"Live tracker wrote {total} frames, expected about {n}. Stopping.")
    want = SCENE_PLAN[3][1] * FPS  # 16 s at 30 fps
    idxs = {int(round(i * (total - 1) / (want - 1))) for i in range(want)}
    frames_dir = out_dir / "_private_live_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    kept = {}
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in idxs:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            Image.fromarray(rgb).save(frames_dir / f"{i:05d}.jpg", quality=90)
            kept[i] = True
        i += 1
    cap.release()
    ordered = sorted(idxs)
    if len(kept) < want * 0.98:
        sys.exit(f"Only kept {len(kept)} live frames of {want}. Stopping.")
    return [frames_dir / f"{i:05d}.jpg" for i in ordered if (frames_dir / f"{i:05d}.jpg").exists()]


def render(mode, out_path):
    src = load_sources()
    fnt = fonts()
    # Light-theme "not seen" so the public timeline is not a dark photo-like block.
    live.STATE_COLOR["not_visible"] = (186, 194, 204)
    private_frames = prepare_private_live(src) if mode == "private" else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = sum(s for _, s in SCENE_PLAN) * FPS
    written = 0
    for name, seconds in SCENE_PLAN:
        nframes = seconds * FPS
        for i in range(nframes):
            t = i / FPS
            if name == "title":
                im = paint_title(src, fnt)
            elif name == "problem":
                im = paint_problem(src, fnt)
            elif name == "pipeline":
                im = paint_pipeline_rows(fnt, t, seconds)
            elif name == "tracker":
                if mode == "private":
                    path = private_frames[min(i, len(private_frames) - 1)]
                    im = Image.open(path).convert("RGB").resize((W, H))
                    d = ImageDraw.Draw(im)
                    dist = src["summary"]["animals"]["3"]["distance_px_estimate"]
                    d.rectangle([0, H - 92, W, H], fill=(244, 246, 249))
                    d.text(
                        (24, H - 84),
                        f"Final panel distance rounds out/long/summary.json distance_px_estimate ({fmt_num(dist)} px).",
                        font=fnt["s"],
                        fill=INK,
                    )
                    d.text(
                        (24, H - 48),
                        "Human-confirmed still is the green line in the panel, not measured walking or still. "
                        "source: out/progress/PROGRESS_SUMMARY.md",
                        font=fnt["s"],
                        fill=INK,
                    )
                else:
                    frame = 1 + int(round((i / max(1, nframes - 1)) * (src["n"] - 1)))
                    im = paint_tracker_layout(src, fnt, frame)
            elif name == "alerts":
                im = paint_alerts(src, fnt, t, seconds)
            elif name == "snake":
                im = paint_snake(src, fnt)
            elif name == "check":
                im = paint_check(src, fnt)
            elif name == "limits":
                im = paint_limits(src, fnt)
            elif name == "end":
                im = paint_end(src, fnt)
            else:
                sys.exit(f"unknown scene {name}")
            im = stamp(im, mode)
            proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
            written += 1
    proc.stdin.close()
    code = proc.wait()
    if code != 0:
        sys.exit(f"ffmpeg failed with {code}")
    print(f"wrote {out_path}  ({written} frames, {written / FPS:.1f} s, {mode})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["public", "private"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
    elif args.mode == "public":
        out = ROOT / "out/recruiting/reptile_monitor_recruiting_public.mp4"
    else:
        out = ROOT / "out/recruiting/reptile_monitor_recruiting_private_with_footage.mp4"
    seconds = sum(s for _, s in SCENE_PLAN)
    if not (75 <= seconds <= 90):
        sys.exit(f"Scene plan is {seconds} s, outside 75–90.")
    render(args.mode, out)


if __name__ == "__main__":
    main()
