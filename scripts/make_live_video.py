#!/usr/bin/env python3
"""Make a short "live tracker" video from a finished long run.

Local only: it reads frames from data/long and results from out/long, and writes one mp4.
Each video frame is one tracked frame (1 s of real time), so the video is a time-lapse.
Everything on screen comes from tracks.csv and states.csv. Nothing is predicted.
Measured, inferred and matched-far positions are drawn differently and never mixed.
Pixels, not cm.

Example:
  python scripts/make_live_video.py --animal 3 --start-index 1020 --seconds 300 --fps 10
"""
import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
VID_W, VID_H = 1440, 810            # video area, top left
PANEL_X = VID_W                     # right panel
STRIP_Y = VID_H                     # bottom strip

BG = (20, 24, 31)
PANEL = (30, 36, 46)
INK = (232, 235, 240)
MUTED = (150, 160, 175)
LINE = (60, 68, 82)
CARD = (40, 47, 59)       # animal cards
CELL = (30, 36, 46)       # empty timeline cells
NOTSEEN = (70, 76, 88)    # "not seen" colour
ID_COLOR = {1: (0, 114, 178), 2: (0, 158, 115), 3: (213, 94, 0)}   # colour-blind safe
STATE_COLOR = {
    "walking": (213, 94, 0),
    "stationary": (86, 180, 233),
    "not_visible": (70, 76, 88),
    "matched_far": (230, 159, 0),
    "inferred": (160, 120, 200),
    "held": (120, 175, 170),
    "confirmed": (40, 190, 120),
}
ZONE_COLOR = {"lamp_left": (230, 159, 0), "lamp_right": (204, 121, 167), "outside": (110, 120, 135)}


def find_font(size, bold=False):
    names = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/lato/Lato-Bold.ttf" if bold else "/usr/share/fonts/truetype/lato/Lato-Medium.ttf",
    ]
    for n in names:
        if Path(n).exists():
            try:
                return ImageFont.truetype(n, size)
            except Exception:
                pass
    return ImageFont.load_default()


def mmss(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def classify_row(track, state, held=False, confirmed=False):
    """One animal at one frame. Held and human-confirmed are never measured.

    Shared with scripts/make_recruiting_video.py so both videos use the same classes.
    """
    if held:
        return "confirmed" if confirmed else "held"
    if track is None:
        return "not_visible"
    ps = track["position_status"]
    if ps == "reassigned_far":
        return "matched_far"
    if ps == "inferred_overlap":
        return "inferred"
    s = (state or {}).get("state", "not_visible")
    return s if s in ("walking", "stationary") else "not_visible"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-dir", default="out/long")
    ap.add_argument("--frames-root", default="data/long")
    ap.add_argument("--animal", type=int, default=3, help="animal shown in the live trail and timeline")
    ap.add_argument("--start-index", type=int, default=0, help="first frame index (0 = first second of the video)")
    ap.add_argument("--seconds", type=int, default=300, help="seconds of real video to cover")
    ap.add_argument("--fps", type=int, default=10, help="output frames per second (10 = 10x time-lapse)")
    ap.add_argument("--min-step-px", type=float, default=3.0)
    ap.add_argument("--trail", type=int, default=45, help="seconds of path trail")
    ap.add_argument("--hold-ids", default="",
                    help="comma list of animal ids to draw as HELD at their last measured box while they are not seen "
                         "(assumed still, dashed, never counted). Example: --hold-ids 2")
    ap.add_argument("--confirmed", default="",
                    help="json of human-confirmed still periods (see out/id2_check/human_confirmed.json). "
                         "Held frames inside a period are drawn as CONFIRMED. Never counted as measured.")
    ap.add_argument("--out", default="out/progress/15_live_tracker_30s.mp4")
    ap.add_argument("--zones", default="data/zones.json")
    ap.add_argument("--full-labels", action="store_true",
                    help="write the full words on held / human-confirmed boxes (default: just 'ID n'; "
                         "the dashed outline, the panel chip and the legend still say it is not measured)")
    ap.add_argument("--alerts", default="",
                    help="alerts.csv from scripts/find_alerts.py. Draws a banner for 2 s of video after each alert, "
                         "a counter and markers on the timeline. Rule-based only, not behaviour calls.")
    ap.add_argument("--alert-hold", type=int, default=20, help="frames (data seconds) a banner stays on screen")
    ap.add_argument("--theme", choices=["light", "dark"], default="light", help="colour of the side panel and timeline")
    args = ap.parse_args()
    global BG, PANEL, INK, MUTED, LINE, CARD, CELL, NOTSEEN
    if args.theme == "light":
        BG, PANEL, INK, MUTED, LINE = (246, 247, 250), (238, 241, 246), (22, 28, 38), (92, 102, 118), (205, 211, 221)
        CARD, CELL, NOTSEEN = (255, 255, 255), (226, 231, 238), (178, 186, 198)
        STATE_COLOR["not_visible"] = NOTSEEN

    long_dir = Path(args.long_dir)
    tracks = {}
    for r in csv.DictReader(open(long_dir / "all_tracks.csv")):
        tracks[(int(r["frame"]), int(r["animal_id"]))] = r
    states = {}
    for r in csv.DictReader(open(long_dir / "states.csv")):
        states[(int(r["frame"]), int(r["animal_id"]))] = r
    ids = sorted({a for (_, a) in tracks})
    all_frames = sorted({f for (f, _) in tracks})
    window = all_frames[args.start_index:args.start_index + args.seconds]
    if not window:
        sys.exit("empty window")
    n = len(window)

    zones = {}
    try:
        import json
        zd = json.load(open(args.zones))
        zones = zd.get("zones", zd) if isinstance(zd, dict) else {}
    except Exception:
        pass

    hold_ids = {int(x) for x in args.hold_ids.split(",") if x.strip()}
    held = {}   # (frame, id) -> (x0, y0, x1, y1) in full-frame pixels, last measured box of that animal
    for a in hold_ids:
        last = None
        for f in all_frames:
            if f > window[-1]:
                break
            t = tracks.get((f, a))
            if t and t["position_status"] == "measured" and t["x0"] and t["visible"] == "1":
                last = tuple(float(t[k]) for k in ("x0", "y0", "x1", "y1"))
            elif f >= window[0] and last is not None:
                held[(f, a)] = last

    confirmed = {}
    if args.confirmed:
        import json as _json
        confirmed = {int(k): v for k, v in _json.load(open(args.confirmed)).items()}

    def cls(f, a):
        """tool class for one animal at one frame"""
        if (f, a) in held:
            t0_ = tracks.get((f, a))
            if t0_ is None or t0_["position_status"] in ("lost",) or not t0_["x0"]:
                c_ = confirmed.get(a)
                inside = bool(c_ and c_["from_s"] <= f - 1 <= c_["to_s"])
                return classify_row(t0_, states.get((f, a)), held=True, confirmed=inside)
        return classify_row(tracks.get((f, a)), states.get((f, a)))

    # precompute classes and running totals
    run = {a: {"walking": 0, "stationary": 0, "dist": 0.0, "prev": None, "confirmed": 0} for a in ids}
    totals = []   # per window index: dict a -> (walk, still, dist)
    for f in window:
        row = {}
        for a in ids:
            c = cls(f, a)
            t = tracks.get((f, a))
            if c == "walking":
                run[a]["walking"] += 1
            elif c == "stationary":
                run[a]["stationary"] += 1
            elif c == "confirmed":
                run[a]["confirmed"] += 1
            if t and t["position_status"] == "measured" and t["cx"]:
                p = (float(t["cx"]), float(t["cy"]))
                if run[a]["prev"] is not None:
                    d = math.dist(p, run[a]["prev"])
                    if d >= args.min_step_px:
                        run[a]["dist"] += d
                run[a]["prev"] = p
            else:
                run[a]["prev"] = None
            row[a] = (run[a]["walking"], run[a]["stationary"], run[a]["dist"], run[a]["confirmed"])
        totals.append(row)

    alert_rows = []
    if args.alerts:
        for r_ in csv.DictReader(open(args.alerts)):
            fr_ = int(float(r_["t_s"])) + 1
            if window[0] <= fr_ <= window[-1]:
                alert_rows.append((fr_, r_["kind"], r_["detail"]))
        alert_rows.sort()
    ALERT_TITLE = {"long_rest": "LONG REST", "out_of_view": "OUT OF VIEW", "close_contact": "CLOSE CONTACT"}
    ALERT_COL = (230, 159, 0)

    f_title = find_font(34, True)
    f_big = find_font(46, True)
    f_h = find_font(26, True)
    f_m = find_font(22)
    f_s = find_font(18)

    scale = VID_W / 1920.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # strip geometry
    sx0, sx1 = 210, W - 40
    rows_a = [a for a in ids]
    row_h = 44
    strip_top = STRIP_Y + 52

    for i, f in enumerate(window):
        t0 = tracks[(f, ids[0])]
        seg, sf = t0["segment"], int(t0["segment_frame"])
        img = cv2.imread(str(Path(args.frames_root) / seg / f"{sf:05d}.jpg"))
        if img is None:
            sys.exit(f"missing frame {seg} {sf}")
        img = cv2.resize(img, (VID_W, VID_H), interpolation=cv2.INTER_AREA)

        # mask tint for measured animals
        mp = long_dir / seg / "masks" / f"{sf:05d}.png"
        if mp.exists():
            m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            if m is not None:
                if m.ndim == 3:
                    m = m[:, :, 0]
                m = cv2.resize(m, (VID_W, VID_H), interpolation=cv2.INTER_NEAREST)
                for a in ids:
                    t = tracks.get((f, a))
                    if t and t["position_status"] == "measured" and t["visible"] == "1":
                        sel = m == a
                        if sel.any():
                            col = np.array(ID_COLOR[a][::-1], dtype=np.float32)
                            img[sel] = (img[sel] * 0.62 + col * 0.38).astype(np.uint8)

        pil = Image.new("RGB", (W, H), BG)
        pil.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(pil, "RGBA")

        # zones (thin dotted look)
        for zname, poly in zones.items():
            try:
                pts = [(x * scale, y * scale) for x, y in poly]
                d.polygon(pts, outline=ZONE_COLOR.get(zname, (200, 200, 200)) + (110,))
                d.text((pts[3][0] + 6, pts[3][1] - 26), zname, font=f_s, fill=ZONE_COLOR.get(zname, (200, 200, 200)))
            except Exception:
                pass

        # trail of the chosen animal (measured points only)
        pts = []
        for k in range(max(0, i - args.trail), i + 1):
            tt = tracks.get((window[k], args.animal))
            if tt and tt["position_status"] == "measured" and tt["cx"]:
                pts.append((float(tt["cx"]) * scale, float(tt["cy"]) * scale, k))
            else:
                pts.append(None)
        seg_pts = []
        for p in pts + [None]:
            if p is None:
                for a_, b_ in zip(seg_pts, seg_pts[1:]):
                    age = (i - b_[2]) / max(1, args.trail)
                    alpha = int(235 * (1 - age))
                    d.line([a_[:2], b_[:2]], fill=ID_COLOR[args.animal] + (max(40, alpha),), width=5)
                seg_pts = []
            else:
                seg_pts.append(p)

        # boxes
        for a in ids:
            t = tracks.get((f, a))
            c = cls(f, a)
            if c in ("held", "confirmed"):
                x0, y0, x1, y1 = [v * scale for v in held[(f, a)]]
            else:
                if not t or not t["x0"] or c == "not_visible":
                    continue
                x0, y0, x1, y1 = [float(t[k]) * scale for k in ("x0", "y0", "x1", "y1")]
            if c in ("matched_far", "inferred", "held", "confirmed"):
                col = STATE_COLOR[c]
                # dashed box so it never looks like a measurement
                for (ax, ay, bx, by) in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
                    L = math.hypot(bx - ax, by - ay)
                    steps = int(L // 8)
                    for s_ in range(0, steps, 2):
                        u0, u1 = s_ / max(steps, 1), min((s_ + 1) / max(steps, 1), 1)
                        d.line([(ax + (bx - ax) * u0, ay + (by - ay) * u0), (ax + (bx - ax) * u1, ay + (by - ay) * u1)],
                               fill=col, width=3)
                label = f"ID {a}  " + {"matched_far": "matched far (not counted)", "inferred": "inferred (not counted)",
                                       "held": "held, assumed still (not counted)",
                                       "confirmed": "human-confirmed still (not measured)"}[c]
                if c in ("held", "confirmed") and not args.full_labels:
                    label = f"ID {a}"
            else:
                col = ID_COLOR[a]
                d.rectangle([x0, y0, x1, y1], outline=col, width=4)
                label = f"ID {a}"
            tw = d.textlength(label, font=f_m)
            lx = max(0, min(x0, VID_W - tw - 14))
            d.rectangle([lx, y0 - 30, lx + tw + 12, y0], fill=col)
            d.text((lx + 6, y0 - 28), label, font=f_m, fill=(255, 255, 255))

        # video overlays: clock + mode
        d.rectangle([0, 0, 520, 52], fill=(0, 0, 0, 150))
        d.text((14, 8), f"video time  {mmss(f - 1)}", font=f_h, fill=(255, 255, 255))
        d.rectangle([VID_W - 360, 0, VID_W, 52], fill=(0, 0, 0, 150))
        d.text((VID_W - 346, 10), f"LIVE  {args.fps}x time-lapse", font=f_h, fill=(255, 200, 80))

        # alert banner (rule-based) + counter
        n_alerts = sum(1 for a_ in alert_rows if a_[0] <= f)
        active = [a_ for a_ in alert_rows if a_[0] <= f < a_[0] + args.alert_hold]
        if active:
            t_alert_, kind_, detail_ = active[-1]
            detail_ = f"{detail_}  (at {mmss(t_alert_ - 1)})"
            title_ = "ALERT  " + ALERT_TITLE.get(kind_, kind_.upper())
            wt = max(d.textlength(title_, font=f_big), d.textlength(detail_, font=f_m)) + 56
            bx0 = 40
            d.rounded_rectangle([bx0, 76, bx0 + wt, 76 + 96], radius=14, fill=ALERT_COL + (240,))
            d.ellipse([bx0 + 14, 92, bx0 + 14 + 30, 92 + 30], outline=(40, 30, 0), width=4)
            d.text((bx0 + 24, 90), "!", font=f_h, fill=(40, 30, 0))
            d.text((bx0 + 54, 80), title_, font=f_big, fill=(40, 30, 0))
            d.text((bx0 + 54, 134), detail_, font=f_m, fill=(40, 30, 0))
            d.text((bx0 + 54 + 0, 176), "simple rule, not a behaviour call", font=f_s, fill=(255, 235, 190))

        # right panel
        d.rectangle([PANEL_X, 0, W, VID_H], fill=PANEL)
        d.text((PANEL_X + 24, 18), "REPTILE MONITOR", font=f_title, fill=INK)
        d.text((PANEL_X + 24, 62), "live measurements", font=f_m, fill=MUTED)
        d.text((PANEL_X + 24, 100), f"window {mmss(i)} / {mmss(n)}", font=f_m, fill=MUTED)
        if args.alerts:
            lab_ = f"alerts {n_alerts}"
            lw_ = d.textlength(lab_, font=f_m) + 28
            d.rounded_rectangle([W - 24 - lw_, 94, W - 24, 128], radius=17, fill=ALERT_COL if n_alerts else CELL)
            d.text((W - 24 - lw_ + 14, 98), lab_, font=f_m, fill=(40, 30, 0) if n_alerts else MUTED)
        y = 150
        for a in ids:
            c = cls(f, a)
            zone = states.get((f, a), {}).get("zone", "")
            tw_, ts_, dist, conf_ = totals[i][a]
            d.rounded_rectangle([PANEL_X + 18, y, W - 18, y + 190], radius=12, fill=CARD, outline=LINE)
            d.rectangle([PANEL_X + 18, y + 6, PANEL_X + 26, y + 184], fill=ID_COLOR[a])
            d.text((PANEL_X + 44, y + 12), f"Animal {a}", font=f_h, fill=INK)
            names = {"walking": "WALKING", "stationary": "STILL", "not_visible": "NOT SEEN",
                     "matched_far": "MATCHED FAR", "inferred": "INFERRED", "held": "HELD", "confirmed": "CONFIRMED"}
            chip = names[c]
            cw = d.textlength(chip, font=f_m) + 24
            d.rounded_rectangle([W - 36 - cw, y + 12, W - 36, y + 46], radius=17, fill=STATE_COLOR[c])
            d.text((W - 24 - cw, y + 16), chip, font=f_m, fill=(255, 255, 255))
            shown_zone = zone if c in ("walking", "stationary") and zone else "-"
            d.text((PANEL_X + 44, y + 60), f"zone: {shown_zone}", font=f_m, fill=INK)
            d.text((PANEL_X + 44, y + 94), f"walking {tw_} s    still {ts_} s", font=f_m, fill=INK)
            d.text((PANEL_X + 44, y + 128), f"distance {dist:,.0f} px", font=f_m, fill=INK)
            if conf_ > 0:
                d.text((PANEL_X + 44, y + 158), f"human-confirmed still {conf_} s (not measured)", font=f_s, fill=STATE_COLOR["confirmed"])
            else:
                d.text((PANEL_X + 44, y + 158), "measured frames only, since start", font=f_s, fill=MUTED)
            y += 205

        # bottom strip: timeline filled up to now
        d.rectangle([0, STRIP_Y, W, H], fill=BG)
        d.line([(0, STRIP_Y), (W, STRIP_Y)], fill=LINE, width=2)
        d.text((24, STRIP_Y + 12), "Timeline (fills in live)", font=f_h, fill=INK)
        legend_x = 520
        for key, label in (("walking", "walking"), ("stationary", "still"), ("matched_far", "matched far"),
                           ("inferred", "inferred"), ("held", "held (assumed)"), ("confirmed", "human-confirmed"), ("not_visible", "not seen")):
            d.rectangle([legend_x, STRIP_Y + 16, legend_x + 20, STRIP_Y + 36], fill=STATE_COLOR[key])
            d.text((legend_x + 28, STRIP_Y + 12), label, font=f_m, fill=MUTED)
            legend_x += 38 + int(d.textlength(label, font=f_m)) + 22
        cell = (sx1 - sx0) / n
        for r_i, a in enumerate(rows_a):
            ry = strip_top + r_i * row_h
            d.text((24, ry + 10), f"Animal {a}", font=f_m, fill=ID_COLOR[a])
            d.rectangle([sx0, ry, sx1, ry + row_h - 10], fill=CELL)
            for k in range(i + 1):
                c = cls(window[k], a)
                x_a = sx0 + k * cell
                d.rectangle([x_a, ry, x_a + max(cell, 1.5), ry + row_h - 10], fill=STATE_COLOR[c])
        # zone row for the chosen animal
        ry = strip_top + len(rows_a) * row_h
        d.text((24, ry + 10), f"Zone (A{args.animal})", font=f_m, fill=MUTED)
        d.rectangle([sx0, ry, sx1, ry + row_h - 10], fill=CELL)
        for k in range(i + 1):
            c = cls(window[k], args.animal)
            z = states.get((window[k], args.animal), {}).get("zone", "")
            col = ZONE_COLOR.get(z, NOTSEEN) if c in ("walking", "stationary") else NOTSEEN
            x_a = sx0 + k * cell
            d.rectangle([x_a, ry, x_a + max(cell, 1.5), ry + row_h - 10], fill=col)
        # alert markers on the timeline
        for a_ in alert_rows:
            if a_[0] <= f:
                ax_ = sx0 + (window.index(a_[0]) + 0.5) * cell
                d.polygon([(ax_ - 9, H - 38), (ax_ + 9, H - 38), (ax_, H - 52)], fill=ALERT_COL)
        # playhead
        px = sx0 + (i + 1) * cell
        d.line([(px, strip_top - 6), (px, ry + row_h - 4)], fill=(255, 255, 255), width=3)
        d.text((24, H - 30), ("Alerts are simple rules, not behaviour calls. " if args.alerts else "") + "Pixels, not cm. 1 video frame = 1 s of real time. Dashed boxes are never counted as measured time. Pretrained models, no training; I confirm the animals.",
               font=f_s, fill=MUTED)

        proc.stdin.write(np.asarray(pil).tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"wrote {out}  ({n} frames, {n / args.fps:.1f} s)  window t={window[0]-1}-{window[-1]-1} s")


if __name__ == "__main__":
    main()
